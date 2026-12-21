"""Choose image queries for poster retrieval and download their backdrops.

Each image query is a TMDB backdrop (a film still) of one movie. The system
must find that movie's poster, so every query has exactly one correct answer
and can be scored with MRR@10 without new relevance labels.

Query movies:

- The 10 known-item targets of the text evaluation set, so image and text
  results can be compared on the same movies.
- Random movies from the rest of the collection (30 by default), drawn with
  a fixed seed so the set is reproducible.

For each movie the script picks one text-free backdrop: an image TMDB lists
with no language, which normally means no title or other text is printed on
it. A query showing the title would let CLIP read the answer instead of
recognising the film. Among text-free backdrops the most-voted one is used.
The tag is not always right, so every chosen backdrop was also checked by eye;
movies whose backdrop still shows text are listed in EXCLUDED_MOVIES. An
excluded random movie is replaced by the next qualifying movie in the shuffled
order, in the same slot, so the other query IDs do not change.

The query list is written to data/evaluation/image/image_queries.csv. It also
records, for each movie, other movies whose posters look very similar (such as
sequels in one series), so near misses can be told apart from real failures.

Backdrops are saved to data/images/queries/<query_id>.jpg. Like
download_posters.py, the script skips files already on disk and can be
re-run safely; a query whose image URL changed since the last run is
downloaded again. Use --no_download to write the query list only.
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import requests

from baseline_retrieval import load_documents
from download_posters import download

IMAGE_BASE_URL = "https://image.tmdb.org/t/p"
QUERY_SIZE = "w780"  # About 80 KB per backdrop; CLIP resizes to 224 px anyway.
SIMILAR_POSTER_THRESHOLD = 0.85

# Movies not to use as queries, with the reason (found by checking each image).
EXCLUDED_MOVIES = {
    "movie:1290703": "Oru Durooha Saahacharyathil: its only text-free backdrop "
                     "shows the title in Malayalam script",
}


def read_csv(file_path: str) -> list[dict]:
    with open(file_path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def text_free_backdrop(document: dict, raw_dir: Path) -> dict | None:
    """Return the most-voted backdrop with no language tag, or None."""
    detail_path = raw_dir / document["raw_detail_file"]
    if not detail_path.is_file():
        return None
    detail = json.loads(detail_path.read_text(encoding="utf-8"))
    backdrops = [
        backdrop for backdrop in detail.get("images", {}).get("backdrops", [])
        if backdrop.get("iso_639_1") is None and backdrop.get("file_path")
    ]
    if not backdrops:
        return None
    # Most votes first, then highest rating; file_path breaks ties reproducibly.
    backdrops.sort(key=lambda b: (
        -b.get("vote_count", 0),
        -b.get("vote_average", 0.0),
        b["file_path"],
    ))
    return backdrops[0]


def similar_posters(
    doc_id: str,
    index_ids: list[str],
    index_vectors: np.ndarray,
    position: dict[str, int],
) -> list[str]:
    """Return other movies whose poster has CLIP similarity >= the threshold."""
    if doc_id not in position:
        return []
    scores = index_vectors @ index_vectors[position[doc_id]]
    order = np.argsort(-scores)
    return [
        index_ids[i] for i in order
        if index_ids[i] != doc_id and scores[i] >= SIMILAR_POSTER_THRESHOLD
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/documents.jsonl")
    parser.add_argument("--raw_dir", default="data/bilingual_movies")
    parser.add_argument("--text_queries", default="data/evaluation/checkpoint/queries_40_bilingual.csv")
    parser.add_argument("--index_vectors", default="data/indexes/image_clip-ViT-B-32_posters.npy")
    parser.add_argument("--index_ids", default="data/indexes/image_clip-ViT-B-32_posters_ids.json")
    parser.add_argument("--out", default="data/evaluation/image/image_queries.csv")
    parser.add_argument("--image_dir", default="data/images/queries")
    parser.add_argument("--random_count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=650)
    parser.add_argument("--delay", type=float, default=0.05)
    parser.add_argument("--no_download", action="store_true", help="Write the query list only")
    args = parser.parse_args()

    documents = load_documents(args.data)
    raw_dir = Path(args.raw_dir)

    # Only movies in the poster index can be found, so only they can be queries.
    index_ids = json.loads(Path(args.index_ids).read_text(encoding="utf-8"))
    index_vectors = np.load(args.index_vectors)
    position = {doc_id: i for i, doc_id in enumerate(index_ids)}

    targets = sorted({
        row["target_doc_id"] for row in read_csv(args.text_queries)
        if row["type"] == "known-item" and row["target_doc_id"].strip()
    })

    selected = []  # (doc_id, source, backdrop)
    for doc_id in targets:
        if doc_id in EXCLUDED_MOVIES:
            print(f"Skipping known-item target {doc_id}: {EXCLUDED_MOVIES[doc_id]}")
            continue
        backdrop = text_free_backdrop(documents[doc_id], raw_dir)
        if doc_id not in position or backdrop is None:
            print(f"Skipping known-item target {doc_id}: no poster or no text-free backdrop.")
            continue
        selected.append((doc_id, "known-item target", backdrop))

    # Draw random movies in a fixed shuffled order until enough qualify.
    pool = sorted(set(index_ids) - set(targets))
    random.Random(args.seed).shuffle(pool)
    # An excluded movie keeps its slot (None) and is filled from later in the order.
    slots: list[tuple[str, dict] | None] = []
    draws = iter(pool)
    for doc_id in draws:
        if len(slots) == args.random_count:
            break
        backdrop = text_free_backdrop(documents[doc_id], raw_dir)
        if backdrop is None:
            continue
        slots.append(None if doc_id in EXCLUDED_MOVIES else (doc_id, backdrop))
        if doc_id in EXCLUDED_MOVIES:
            print(f"Replacing random movie {doc_id}: {EXCLUDED_MOVIES[doc_id]}")
    for number, slot in enumerate(slots):
        if slot is not None:
            continue
        for doc_id in draws:
            backdrop = text_free_backdrop(documents[doc_id], raw_dir)
            if backdrop is not None and doc_id not in EXCLUDED_MOVIES:
                slots[number] = (doc_id, backdrop)
                break
    for slot in slots:
        if slot is not None:
            selected.append((slot[0], "random", slot[1]))

    image_dir = Path(args.image_dir)
    rows = []
    for number, (doc_id, source, backdrop) in enumerate(selected, start=1):
        query_id = f"IQ{number:02d}"
        document = documents[doc_id]
        similar = similar_posters(doc_id, index_ids, index_vectors, position)
        rows.append({
            "query_id": query_id,
            "doc_id": doc_id,
            "title_en": document.get("title_en", ""),
            "release_year": document.get("release_year", ""),
            "original_language": document.get("original_language", ""),
            "source": source,
            "image_file": (image_dir / f"{query_id}.jpg").as_posix(),
            "image_url": f"{IMAGE_BASE_URL}/{QUERY_SIZE}{backdrop['file_path']}",
            "backdrop_votes": backdrop.get("vote_count", 0),
            "similar_posters": " ".join(similar),
        })

    output = Path(args.out)
    # Remember the previous image URL of each query, to re-download changed ones.
    previous_urls = (
        {row["query_id"]: row["image_url"] for row in read_csv(args.out)}
        if output.is_file() else {}
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    known = sum(row["source"] == "known-item target" for row in rows)
    flagged = sum(bool(row["similar_posters"]) for row in rows)
    print(f"Image queries: {len(rows)} ({known} known-item targets, {len(rows) - known} random)")
    print(f"Queries with a look-alike poster (similarity >= {SIMILAR_POSTER_THRESHOLD}): {flagged}")
    print(f"Query list: {output}")

    if args.no_download:
        return

    image_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "UMich-SI650-poster-downloader/1.0"})
    errors = 0
    for row in rows:
        target = Path(row["image_file"])
        changed = previous_urls.get(row["query_id"], row["image_url"]) != row["image_url"]
        if target.is_file() and target.stat().st_size > 0 and not changed:
            continue
        if changed:
            print(f"  {row['query_id']}: query movie changed, downloading its new image")
        status = download(session, row["image_url"], target, retries=3)
        if status != "downloaded":
            errors += 1
            print(f"  {row['query_id']} {row['title_en']}: {status}")
        time.sleep(args.delay)
    print(f"Backdrops in {image_dir}: {len(rows) - errors} ready, {errors} failed")
    if errors:
        print("Re-run the script to retry failed downloads.")


if __name__ == "__main__":
    main()
