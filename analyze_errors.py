import csv
from pathlib import Path

base = Path("data/evaluation")

def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

queries = {
    r["query_id"]: r
    for r in read(base / "checkpoint/queries_40_bilingual.csv")
}

rankings = read(base / "results/language_bias_rankings.csv")

scores = {
    (r["query_id"], r["method"]): r
    for r in read(base / "results/tuned_comparison.csv")
}

labels = {
    (r["query_id"], r["doc_id"]): r["human_relevance_1to5"]
    for r in read(base / "additional/combined_human_relevance_judgments.csv")
}

print("=== HYBRID VS DENSE-PLOT ===")

for intent, metric in [
    ("known-item", "RR_at_10"),
    ("exploratory", "pooled_nDCG_at_10")
]:
    wins = ties = losses = 0

    for qid, q in queries.items():
        if q["type"] != intent:
            continue

        diff = (
            float(scores[qid, "Hybrid"][metric])
            - float(scores[qid, "Dense-plot"][metric])
        )

        if diff > 0.000001:
            wins += 1
        elif diff < -0.000001:
            losses += 1
        else:
            ties += 1

    print(intent, "Wins:", wins, "Ties:", ties, "Losses:", losses)

print("\n=== SELECTED ERROR CASES ===")

case_rows = []

for qid in ["Q018", "Q014", "Q027"]:
    q = queries[qid]

    print(f"\n{qid}: {q['query']}")

    for method in ["BM25+MT", "Dense-plot", "Hybrid"]:
        print(f"\n  {method}")

        group = [
            r for r in rankings
            if r["query_id"] == qid and r["method"] == method
        ]

        target = q["target_doc_id"]

        if target:
            target_rank = next(
                (r["rank"] for r in group if r["doc_id"] == target),
                "Outside top 10"
            )
            print("  Target rank:", target_rank)

        metric = "RR_at_10" if target else "pooled_nDCG_at_10"
        print(f"  {metric}: {scores[qid, method][metric]}")

        for r in group:
            label = labels.get((qid, r["doc_id"]), "Unjudged")

            case_rows.append({
                **r,
                "query": q["query"],
                "relevance": label
            })

            if int(r["rank"]) <= 5:
                print(f"  {r['rank']}. {r['title']} | Relevance: {label}")

with open(base / "results/error_analysis_cases.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=list(case_rows[0]))
    writer.writeheader()
    writer.writerows(case_rows)

print("\nError analysis completed.")
