"""Sweep the hybrid BM25/dense weight (alpha) and score every setting.

alpha is the BM25 weight: alpha = 0 is pure Dense-plot, alpha = 1 is pure
translated-query BM25 (BM25+MT). Candidates are retrieved once per query and
re-fused for each alpha with HybridRetriever.fuse, so every setting uses
exactly the same scoring logic as the hybrid method in evaluate_checkpoint.py.

Unjudged documents count as non-relevant, as in evaluate_checkpoint.py. The
judged_at_10 column shows how far each setting's scores can be trusted, and
any unjudged pairs are written out so they can be labelled.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from baseline_retrieval import BM25, Ranker, build_index, load_documents
from dense_retrieval import DenseRetriever
from evaluate_checkpoint import evaluate_ranking, read_csv, reciprocal_rank_at_10
from hybrid_retrieval import HybridRetriever

ALPHAS = [round(step / 10, 1) for step in range(11)]


def load_labels(path: str) -> dict[str, dict[str, int]]:
    """Read 1-5 labels per query; blank labels are left out (unjudged)."""
    labels = defaultdict(dict)
    for row in read_csv(path):
        raw = row.get("human_relevance_1to5", "").strip()
        if raw in {"1", "2", "3", "4", "5"}:
            labels[row["query_id"]][row["doc_id"]] = int(raw)
    return labels


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/documents.jsonl")
    parser.add_argument("--queries", default="data/evaluation/checkpoint/queries_40_bilingual.csv")
    parser.add_argument("--translated", default="data/evaluation/checkpoint/queries_translated.csv")
    parser.add_argument(
        "--annotations",
        default="data/evaluation/additional/combined_human_relevance_judgments.csv",
    )
    parser.add_argument("--dense_model", default="intfloat/multilingual-e5-base")
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--out", default="data/evaluation/results/alpha_sweep.csv")
    parser.add_argument(
        "--unjudged_out",
        default="data/evaluation/results/alpha_sweep_unjudged.csv",
    )
    args = parser.parse_args()

    documents = load_documents(args.data)
    queries = read_csv(args.queries)
    translated = {row["query_id"]: row["query_en"] for row in read_csv(args.translated)}
    labels = load_labels(args.annotations)

    index = build_index(documents)
    bm25 = Ranker(index, BM25(index))
    dense = DenseRetriever(documents, args.dense_model, "plot")
    hybrid = HybridRetriever(bm25, dense, candidate_k=args.candidate_k)

    results = []
    unjudged = {}

    for query in queries:
        query_id = query["query_id"]
        query_labels = labels[query_id]
        target_doc_id = query.get("target_doc_id", "").strip()

        # Retrieve candidates once; only the fusion weight changes below.
        bm25_results = bm25.query(translated[query_id], args.candidate_k)
        dense_results = dense.query(query["query"], args.candidate_k)

        for alpha in ALPHAS:
            ranking = [
                doc_id
                for doc_id, _ in hybrid.fuse(bm25_results, dense_results, alpha, 10)
            ]
            metric = evaluate_ranking(ranking, query_labels)
            is_known_item = query["type"] == "known-item" and target_doc_id
            results.append({
                "alpha": f"{alpha:.1f}",
                "query_id": query_id,
                "language": query["language"],
                "type": query["type"],
                "pooled_AP_at_10": f'{metric["pooled_AP_at_10"]:.6f}',
                "pooled_nDCG_at_10": f'{metric["pooled_nDCG_at_10"]:.6f}',
                "RR_at_10": (
                    f"{reciprocal_rank_at_10(ranking, target_doc_id):.6f}"
                    if is_known_item else ""
                ),
                "judged_at_10": sum(doc_id in query_labels for doc_id in ranking),
            })
            for doc_id in ranking:
                if doc_id not in query_labels:
                    unjudged.setdefault((query_id, doc_id), set()).add(f"{alpha:.1f}")

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    with Path(args.unjudged_out).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["query_id", "doc_id", "title_en", "alphas"])
        for (query_id, doc_id), alphas in sorted(unjudged.items()):
            writer.writerow([
                query_id,
                doc_id,
                documents[doc_id].get("title_en", ""),
                " ".join(sorted(alphas)),
            ])

    # Summary: one row per alpha, split by the two query types and languages.
    print(
        "\nalpha | nDCG all | known-item MRR en  zh | exploratory nDCG en    zh"
        " | judged@10 mean (min)"
    )
    for alpha in ALPHAS:
        rows = [row for row in results if row["alpha"] == f"{alpha:.1f}"]

        def pick(field, query_type=None, language=None):
            return mean([
                float(row[field]) for row in rows
                if row[field] != ""
                and (query_type is None or row["type"] == query_type)
                and (language is None or row["language"] == language)
            ])

        judged = [row["judged_at_10"] for row in rows]
        print(
            f" {alpha:.1f}  |  {pick('pooled_nDCG_at_10'):.3f}   |"
            f"     {pick('RR_at_10', 'known-item', 'en'):.2f}"
            f"  {pick('RR_at_10', 'known-item', 'zh'):.2f} |"
            f"      {pick('pooled_nDCG_at_10', 'exploratory', 'en'):.3f}"
            f"  {pick('pooled_nDCG_at_10', 'exploratory', 'zh'):.3f} |"
            f"   {mean(judged):.2f} ({min(judged)})"
        )

    print("\nalpha 0.0 = Dense-plot, 1.0 = BM25+MT, 0.5 = current Hybrid.")
    print(f"Unjudged query-document pairs across all alphas: {len(unjudged)}")
    print(f"Per-query results: {output}")
    print(f"Unjudged pairs: {args.unjudged_out}")


if __name__ == "__main__":
    main()
