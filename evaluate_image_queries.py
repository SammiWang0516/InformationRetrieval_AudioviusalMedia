"""Evaluate image retrieval: find each query backdrop's movie among all posters.

Each query in data/evaluation/image/image_queries.csv (from
prepare_image_queries.py) is a backdrop of one movie, and the correct result
is that movie's poster. Every query therefore has exactly one relevant
document, so the metrics need no relevance labels:

- MRR@10: 1 / rank of the correct movie, or 0 if it is outside the top 10.
- Hit@1 and Hit@10: share of queries whose movie is ranked first, or within
  the top 10.
- Median rank: where the correct movie lands among all posters, which also
  shows how far away the misses are.

Results are reported overall and separately for the known-item targets
(popular films, whose most-voted backdrop is often promotional art) and the
random movies.
"""
import argparse
import csv
import statistics
from pathlib import Path

import numpy as np

from baseline_retrieval import load_documents
from image_retrieval import ImageRetriever, parse_sources


def read_csv(file_path: str) -> list[dict]:
    with open(file_path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def summarize(rows: list[dict], label: str) -> None:
    """Print MRR@10, Hit@1, Hit@10, and median rank for a group of queries."""
    if not rows:
        return
    ranks = [row["rank"] for row in rows]
    mrr = sum(1 / r if r <= 10 else 0.0 for r in ranks) / len(ranks)
    hit1 = sum(r == 1 for r in ranks) / len(ranks)
    hit10 = sum(r <= 10 for r in ranks) / len(ranks)
    print(
        f"  {label:<20} n={len(rows):<3} MRR@10={mrr:.3f}  Hit@1={hit1:.3f}"
        f"  Hit@10={hit10:.3f}  median rank={statistics.median(ranks):g}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/documents.jsonl")
    parser.add_argument("--queries", default="data/evaluation/image/image_queries.csv")
    parser.add_argument("--model", default="clip-ViT-B-32")
    parser.add_argument(
        "--sources",
        default="posters",
        help="Comma-separated image sources to search: posters, backdrops",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Defaults to image_results.csv for posters only, "
        "otherwise image_results_<sources>.csv",
    )
    args = parser.parse_args()

    documents = load_documents(args.data)
    queries = read_csv(args.queries)

    missing = [row["image_file"] for row in queries if not Path(row["image_file"]).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} query images are missing (first: {missing[0]}). "
            "Run prepare_image_queries.py to download them."
        )

    sources = parse_sources(args.sources)
    if args.out is None:
        suffix = "" if sources == ("posters",) else "_" + "_".join(sources)
        args.out = f"data/evaluation/results/image_results{suffix}.csv"

    retriever = ImageRetriever(documents, args.model, sources)
    results = []

    for query in queries:
        target = query["doc_id"]
        scores = retriever.score_all(retriever.encode_image(query["image_file"]))
        order = np.argsort(-scores, kind="stable")
        ranked_ids = [retriever.doc_ids[i] for i in order]
        rank = ranked_ids.index(target) + 1  # Rank among all posters.
        top1 = ranked_ids[0]

        results.append({
            "query_id": query["query_id"],
            "doc_id": target,
            "title_en": query["title_en"],
            "source": query["source"],
            "rank": rank,
            "RR_at_10": f"{1 / rank if rank <= 10 else 0.0:.6f}",
            "target_score": f"{scores[order[rank - 1]]:.4f}",
            "top1_doc_id": top1,
            "top1_title": documents[top1].get("title_en", ""),
            "top1_score": f"{scores[order[0]]:.4f}",
        })

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    counts = ", ".join(f"{len(ids)} {s}" for s, ids in retriever.source_ids.items())
    print(f"\nImage retrieval ({args.model}, {len(retriever.doc_ids)} movies: {counts}):")
    summarize(results, "all queries")
    for source in sorted({row["source"] for row in results}):
        summarize([row for row in results if row["source"] == source], source)

    print("\nPer query (rank of the correct poster):")
    for row in results:
        mark = "ok " if row["rank"] == 1 else ("top10" if row["rank"] <= 10 else "miss ")
        note = "" if row["rank"] == 1 else f"  top 1: {row['top1_title']}"
        print(f"  {row['query_id']} {mark} rank {row['rank']:>4}  {row['title_en']}{note}")

    print(f"\nResults saved: {output}")


if __name__ == "__main__":
    main()
