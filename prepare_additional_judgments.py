
"""Prepare additional query-document pairs for human relevance judgments."""

import csv
import random
from pathlib import Path
from types import SimpleNamespace

from baseline_retrieval import load_documents
from evaluate_checkpoint import read_csv, build_rankers


#==========================================================================================
# Define the existing dataset and output paths.

DOCUMENTS_PATH = "data/processed/documents.jsonl"
QUERIES_PATH = "data/evaluation/checkpoint/queries_40_bilingual.csv"
JUDGMENTS_PATH = "data/evaluation/checkpoint/human_relevance_judgments.csv"
TRANSLATED_PATH = "data/evaluation/checkpoint/queries_translated.csv"

OUTPUT_PATH = "data/evaluation/additional/additional_judgments.csv"

METHODS = [
    "bm25_translated",
    "dense_full",
    "dense_plot",
    "hybrid",
]


#==========================================================================================
# Prepare additional relevance judgments.

def main():

    documents = load_documents(DOCUMENTS_PATH)  # Load movie documents.

    queries = read_csv(QUERIES_PATH)  # Load the original 40 queries.

    annotations = read_csv(JUDGMENTS_PATH)  # Load existing judgments.

    judged_pairs = {
        (row["query_id"], row["doc_id"])
        for row in annotations
        if row["human_relevance_1to5"].strip() in {"1", "2", "3", "4", "5"}
    }  # Identify previously judged query-document pairs.

    args = SimpleNamespace(
        translated=TRANSLATED_PATH,
        dense_model="intfloat/multilingual-e5-base",
        hybrid_alpha=0.5,  # The weight this judgment pool was built with.
    )  # Reuse the existing retrieval configuration.

    rankers = build_rankers(
        METHODS,
        documents,
        args,
    )  # Initialize the existing retrieval methods.

    additional_pairs = {}  # Store unique unjudged pairs.


    #======================================================================================
    # Collect unjudged top-10 results.

    for position, query in enumerate(queries):

        query["position"] = position  # Preserve the query position.

        query_id = query["query_id"]  # Get the query identifier.

        for method in METHODS:

            ranking = rankers[method](query)[:10]  # Retrieve the top 10 movies.

            for doc_id in ranking:

                pair = (query_id, doc_id)  # Create a unique pair.

                if pair in judged_pairs:  # Check existing judgments.
                    continue  # Skip previously judged movies.

                if pair in additional_pairs:  # Check for duplicates.
                    continue  # Avoid repeated annotation.

                movie = documents[doc_id]  # Retrieve movie metadata.

                additional_pairs[pair] = {
                    "query_id": query_id,
                    "group_id": query.get("group_id", ""),
                    "language": query["language"],
                    "type": query["type"],
                    "query": query["query"],
                    "doc_id": doc_id,
                    "title_en": movie.get("title_en", ""),
                    "overview_en": movie.get("overview_en", ""),
                    "genres": ", ".join(movie.get("genres") or []),
                    "release_year": movie.get("release_year", ""),
                    "retrieval_text": movie.get("retrieval_text", ""),
                    "human_relevance_1to5": "",
                    "reviewer": "",
                    "review_notes": "",
                }  # Prepare metadata and empty human annotation fields.


    #======================================================================================
    # Randomize annotation order to reduce ranking bias.

    rows = list(additional_pairs.values())  # Convert the pairs into rows.

    random.Random(42).shuffle(rows)  # Shuffle with a reproducible seed.

    if not rows:  # Check whether new judgments are needed.
        print("No additional judgments required.")
        return


    #======================================================================================
    # Export the annotation CSV.

    output = Path(OUTPUT_PATH)  # Define the output file.

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )  # Create the output directory.

    if output.exists():  # Protect existing annotation work.
        raise FileExistsError(
            f"{output} already exists. Do not overwrite existing judgments."
        )

    with output.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )  # Define CSV columns.

        writer.writeheader()  # Write column names.

        writer.writerows(rows)  # Write all unjudged pairs.


    #======================================================================================
    # Display the summary.

    print("\n=== Additional Judgments Summary ===")
    print("Existing judgments:", len(judged_pairs))
    print("Additional judgments:", len(rows))
    print("Combined judgment count:", len(judged_pairs) + len(rows))
    print("Saved:", output)


if __name__ == "__main__":
    main()

#==========================================================================================
