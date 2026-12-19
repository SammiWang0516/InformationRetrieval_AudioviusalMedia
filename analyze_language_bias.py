import csv
import gc
from collections import Counter
from pathlib import Path

from baseline_retrieval import BM25, Ranker, build_index, load_documents
from dense_retrieval import DenseRetriever
from hybrid_retrieval import HybridRetriever

def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

docs = load_documents("data/processed/documents.jsonl")
queries = read_csv("data/evaluation/checkpoint/queries_40_bilingual.csv")
translations = {
    r["query_id"]: r["query_en"]
    for r in read_csv("data/evaluation/checkpoint/queries_translated.csv")
}

counts = Counter(d.get("original_language") or "unknown"
                 for d in docs.values())

print("Language codes:", {
    k: counts[k] for k in ["zh", "cn", "yue", "cmn"]
})
print("Corpus zh share:", counts["zh"] / len(docs))

bm25_index = build_index(docs)
bm25 = Ranker(bm25_index, BM25(bm25_index))

results = []

def record(query, method, ranking):
    for rank, (doc_id, score) in enumerate(ranking, start=1):
        results.append({
            "query_id": query["query_id"],
            "query_language": query["language"],
            "query_type": query["type"],
            "method": method,
            "rank": rank,
            "doc_id": doc_id,
            "title": docs[doc_id]["title_en"],
            "movie_language": docs[doc_id].get("original_language") or "unknown"
        })

print("\nRunning BM25...")
for q in queries:
    record(q, "BM25", bm25.query(q["query"], 10))
    record(q, "BM25+MT", bm25.query(translations[q["query_id"]], 10))

print("\nRunning Dense-full...")
dense_full = DenseRetriever(docs, text_mode="full")

for q in queries:
    record(q, "Dense-full", dense_full.query(q["query"], 10))

del dense_full
gc.collect()

print("\nRunning Dense-plot and Hybrid...")
dense_plot = DenseRetriever(docs, text_mode="plot")
hybrid = HybridRetriever(bm25, dense_plot, alpha=0.4, candidate_k=100)

for q in queries:
    record(q, "Dense-plot", dense_plot.query(q["query"], 10))
    record(q, "Hybrid", hybrid.query(
        q["query"], translations[q["query_id"]], 10
    ))

out = Path("data/evaluation/results")

with open(out / "language_bias_rankings.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)

methods = ["BM25", "BM25+MT", "Dense-full", "Dense-plot", "Hybrid"]
summary = []

print("\n=== LANGUAGE EXPOSURE ANALYSIS ===")

for lang in ["en", "zh"]:
    print(f"\nQuery language: {lang}")

    for method in methods:
        group = [
            r for r in results
            if r["method"] == method and r["query_language"] == lang
        ]

        if not group:
            print(f"{method:12} No results")
            continue

        chinese = sum(r["movie_language"] == "zh" for r in group)
        english = sum(r["movie_language"] == "en" for r in group)
        total = len(group)

        summary.append({
            "query_language": lang,
            "method": method,
            "returned_movies": total,
            "zh_share": chinese / total,
            "en_share": english / total
        })

        print(f"{method:12} Chinese={chinese/total:.2%} "
              f"English={english/total:.2%} "
              f"Results={total}")

    print()

with open(out / "language_bias_summary.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)

print("Language bias analysis completed.")
