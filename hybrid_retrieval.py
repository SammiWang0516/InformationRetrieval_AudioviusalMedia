
"""Hybrid retrieval combining translated BM25 and multilingual dense retrieval."""


#==========================================================================================
# Normalize retrieval scores to the same range.

def normalize_scores(
    results: list[tuple[str, float]],
) -> dict[str, float]:

    if not results:  # Check whether the ranking is empty.
        return {}  # Return an empty score dictionary.

    scores = [score for _, score in results]  # Extract all retrieval scores.
    min_score = min(scores)  # Find the minimum score.
    max_score = max(scores)  # Find the maximum score.

    if max_score == min_score:  # Avoid division by zero.
        return {doc_id: 1.0 for doc_id, _ in results}  # Assign equal scores.

    return {
        doc_id: (score - min_score) / (max_score - min_score)
        for doc_id, score in results
    }  # Convert scores to the range from 0 to 1.


#==========================================================================================
# Combine BM25 and dense retrieval scores.

class HybridRetriever:

    def __init__(
        self,
        bm25_ranker,
        dense_ranker,
        alpha: float = 0.4,
        candidate_k: int = 100,
    ):

        if not 0.0 <= alpha <= 1.0:  # Validate the weight.
            raise ValueError("alpha must be between 0 and 1.")

        self.bm25_ranker = bm25_ranker  # Store the existing BM25 ranker.
        self.dense_ranker = dense_ranker  # Store the existing dense ranker.
        self.alpha = alpha  # Set the weight of BM25.
        self.candidate_k = candidate_k  # Set the candidate retrieval depth.

    def query(
        self,
        original_query: str,
        translated_query: str,
        top_k: int = 10,
    ) -> list[tuple[str, float]]:

        if not original_query or not original_query.strip():  # Check empty queries.
            return []  # Return no results.

        candidate_k = max(self.candidate_k, top_k)  # Retrieve enough candidates.

        bm25_results = self.bm25_ranker.query(
            translated_query,
            candidate_k,
        )  # Retrieve movies using the English query.

        dense_results = self.dense_ranker.query(
            original_query,
            candidate_k,
        )  # Retrieve movies using the original query.

        return self.fuse(bm25_results, dense_results, self.alpha, top_k)


    def fuse(
        self,
        bm25_results: list[tuple[str, float]],
        dense_results: list[tuple[str, float]],
        alpha: float,
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        """Combine already-retrieved BM25 and dense candidates with weight alpha.

        Kept separate from query() so a weight sweep can retrieve candidates
        once per query and re-fuse them for every alpha.
        """

        bm25_scores = normalize_scores(bm25_results)  # Normalize lexical scores.
        dense_scores = normalize_scores(dense_results)  # Normalize semantic scores.

        candidate_ids = set(bm25_scores) | set(dense_scores)  # Combine candidate IDs.

        hybrid_scores = []  # Store the combined scores.

        for doc_id in candidate_ids:  # Process each candidate movie.

            bm25_score = bm25_scores.get(doc_id, 0.0)  # Get its lexical score.
            dense_score = dense_scores.get(doc_id, 0.0)  # Get its semantic score.

            score = (
                alpha * bm25_score
                + (1.0 - alpha) * dense_score
            )  # Calculate the weighted hybrid score.

            hybrid_scores.append((doc_id, score))  # Save the movie and score.

        hybrid_scores.sort(
            key=lambda item: (-item[1], item[0])
        )  # Sort by descending score, then document ID.

        return hybrid_scores[:top_k]  # Return the final top-k movies.

#==========================================================================================
