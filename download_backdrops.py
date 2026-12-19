"""Download one backdrop per movie to add to the image index.

The poster index matches a query scene against a poster, which often shares
nothing visible with the scene. Adding a backdrop (usually a scene or still)
for every movie lets a query scene also match another scene from the same
film. The index still covers the same movies; each just gains a second image.

Each movie's main TMDB backdrop is used, except for the image query movies
(data/evaluation/image/image_queries.csv). A query movie must not index a copy
of its own query image, and TMDB often stores one picture under several file
names (plain, with the title added, or cropped differently). So for each query
movie the script tries its backdrops in order (main first, then by votes),
skipping the query image's own file and any backdrop that image_duplicates.py
judges to be the same picture, and indexes the first one that passes. Query
movies with no different backdrop are indexed by their poster only.

Backdrops are saved as data/images/backdrops/<tmdb_id>.jpg at width 300,
about 14 KB each (roughly 70 MB in total). CLIP resizes images to 224 px, so
a larger size would not help retrieval. A file already on disk is kept when
the previous manifest shows it came from the same URL, and downloaded again
when the chosen backdrop has changed, so the script can be stopped and re-run.
Every choice and outcome is recorded in data/images/backdrops_manifest.csv.
After changing any backdrop, rebuild the index with image_retrieval.py --build;
it re-encodes only the files whose contents changed.
"""
import argparse
import csv
import json
import shutil
import tempfile
import time
from pathlib import Path

import requests

from download_posters import IMAGE_BASE_URL, TMDB_SIZES, download
from image_duplicates import SAME_PICTURE_THRESHOLD, same_picture_score

DEFAULT_SIZE = "w300"
FIELDS = ["doc_id", "file", "url", "choice", "status", "same_picture_score"]


def read_query_images(queries_path: str) -> dict[str, tuple[str, Path]]:
    """Map each query movie's doc_id to (TMDB file path, local file) of its query image."""
    path = Path(queries_path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run prepare_image_queries.py first.")
    with path.open(encoding="utf-8-sig", newline="") as file:
        queries = {
            row["doc_id"]: ("/" + row["image_url"].rsplit("/", 1)[1], Path(row["image_file"]))
            for row in csv.DictReader(file)
        }
    missing = [str(local) for _, local in queries.values() if not local.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} query images are missing (first: {missing[0]}). "
            "Run prepare_image_queries.py to download them."
        )
    return queries


def read_previous_urls(manifest_path: str) -> dict[str, str]:
    """Map each file to the URL it was downloaded from, per the last manifest."""
    path = Path(manifest_path)
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as file:
        return {
            row["file"]: row["url"] for row in csv.DictReader(file)
            if row["file"] and row["status"] in ("downloaded", "skipped")
        }


def candidate_backdrops(document: dict, raw_dir: Path, exclude: str) -> list[str]:
    """Return the movie's backdrops other than exclude: main first, then by votes."""
    detail_path = raw_dir / document["raw_detail_file"]
    others = []
    if detail_path.is_file():
        detail = json.loads(detail_path.read_text(encoding="utf-8"))
        others = [
            backdrop for backdrop in detail.get("images", {}).get("backdrops", [])
            if backdrop.get("file_path")
        ]
    others.sort(key=lambda b: (
        -b.get("vote_count", 0),
        -b.get("vote_average", 0.0),
        b["file_path"],
    ))
    ordered = [document.get("backdrop_path")] + [b["file_path"] for b in others]
    candidates = []
    for file_path in ordered:
        if file_path and file_path != exclude and file_path not in candidates:
            candidates.append(file_path)
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/documents.jsonl")
    parser.add_argument("--raw_dir", default="data/bilingual_movies")
    parser.add_argument("--queries", default="data/evaluation/image/image_queries.csv")
    parser.add_argument("--out_dir", default="data/images/backdrops")
    parser.add_argument("--manifest", default="data/images/backdrops_manifest.csv")
    parser.add_argument("--size", default=DEFAULT_SIZE, choices=TMDB_SIZES)
    parser.add_argument("--delay", type=float, default=0.05)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N movies")
    parser.add_argument(
        "--max_tries",
        type=int,
        default=10,
        help="Backdrops to try per query movie before indexing it by poster only",
    )
    args = parser.parse_args()

    query_images = read_query_images(args.queries)
    previous_urls = read_previous_urls(args.manifest)
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.data, encoding="utf-8") as file:
        documents = [json.loads(line) for line in file]
    if args.limit is not None:
        documents = documents[: args.limit]

    session = requests.Session()
    session.headers.update({"User-Agent": "UMich-SI650-poster-downloader/1.0"})
    scratch = Path(tempfile.mkdtemp(prefix="backdrop_check_"))

    def url_for(file_path: str) -> str:
        return f"{IMAGE_BASE_URL}/{args.size}{file_path}"

    def is_current(target: Path, url: str) -> bool:
        """True if target exists and was downloaded from url."""
        return (
            target.is_file() and target.stat().st_size > 0
            and previous_urls.get(target.as_posix()) == url
        )

    def fetch(url: str, target: Path) -> str:
        status = download(session, url, target, args.retries)
        time.sleep(args.delay)
        return status

    rows = []
    counts = {"downloaded": 0, "skipped": 0, "error": 0, "none": 0}
    print(f"Movies: {len(documents)} -> {out_dir} (size {args.size})")

    for number, document in enumerate(documents, start=1):
        doc_id = document["doc_id"]
        target = out_dir / (doc_id.split(":", 1)[1] + ".jpg")
        row = {"doc_id": doc_id, "file": "", "url": "", "choice": "", "status": "", "same_picture_score": ""}

        if doc_id not in query_images:
            main_backdrop = document.get("backdrop_path")
            if not main_backdrop:
                row.update(choice="no backdrop", status="none")
            else:
                url = url_for(main_backdrop)
                status = "skipped" if is_current(target, url) else fetch(url, target)
                row.update(file=target.as_posix(), url=url, choice="main", status=status)
        else:
            # Query movie: index the first backdrop that is not the query picture.
            query_path, query_file = query_images[doc_id]
            candidates = candidate_backdrops(document, raw_dir, exclude=query_path)
            rejected, status, chosen, score = 0, "none", None, None
            for file_path in candidates[: args.max_tries]:
                url = url_for(file_path)
                if is_current(target, url):
                    check_file, status = target, "skipped"
                else:
                    check_file = scratch / target.name
                    status = fetch(url, check_file)
                    if status != "downloaded":
                        break  # Network error: stop here so a re-run retries this movie.
                score = same_picture_score(query_file, check_file)
                if score >= SAME_PICTURE_THRESHOLD:
                    rejected += 1
                    status = "none"
                    check_file.unlink()  # Never leave a copy of the query on disk.
                    continue
                if check_file != target:
                    shutil.move(check_file, target)
                chosen = url
                break

            main_url = url_for(document["backdrop_path"]) if document.get("backdrop_path") else ""
            if status.startswith("error"):
                choice = "query movie: download failed"
            elif chosen is None:
                choice = f"query movie: no different backdrop ({rejected} same picture)"
                target.unlink(missing_ok=True)  # Never leave a copy of the query indexed.
            elif chosen == main_url:
                choice = "query movie: main"
            else:
                choice = f"query movie: other backdrop ({rejected} same picture skipped)"
            row.update(
                file=target.as_posix() if chosen else "",
                url=chosen or "",
                choice=choice,
                status=status,
                same_picture_score=f"{score:.3f}" if chosen and score is not None else "",
            )

        counts["error" if row["status"].startswith("error") else row["status"]] += 1
        rows.append(row)
        if number % 250 == 0 or number == len(documents):
            print(
                f"  {number}/{len(documents)}  downloaded={counts['downloaded']}"
                f"  skipped={counts['skipped']}  errors={counts['error']}"
            )

    shutil.rmtree(scratch, ignore_errors=True)

    manifest = Path(args.manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    query_rows = [row for row in rows if row["doc_id"] in query_images]
    print(f"\nQuery movies: {len(query_rows)}")
    for choice in sorted({row["choice"] for row in query_rows}):
        print(f"  {sum(row['choice'] == choice for row in query_rows):>3}  {choice}")
    scores = [float(row["same_picture_score"]) for row in query_rows if row["same_picture_score"]]
    if scores:
        print(
            f"Highest same-picture score among indexed query backdrops: {max(scores):.3f}"
            f" (rejected at >= {SAME_PICTURE_THRESHOLD})"
        )
    print(f"Movies with no backdrop (indexed by poster only): {counts['none']}")
    print(f"Manifest: {manifest}")
    if counts["error"]:
        print(f"{counts['error']} backdrops failed; re-run the script to retry them.")


if __name__ == "__main__":
    main()
