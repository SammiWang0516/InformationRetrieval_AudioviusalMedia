"""Image retrieval over movie posters with CLIP.

Each poster in data/images/posters/ (from download_posters.py) is encoded once
with a CLIP image encoder and the vectors are cached under data/indexes/. A
query image, such as a film still, is encoded the same way, and movies are
ranked by cosine similarity between the query and their poster.

The poster index is one vector per movie, so its results use the same doc_id
values as the text methods and can be scored with the same evaluation code.

Build the index (encodes every poster, cached after the first run):

    python image_retrieval.py --build

Search with an image:

    python image_retrieval.py --image path/to/still.jpg
"""
import argparse
import json
from pathlib import Path

import numpy as np

from baseline_retrieval import load_documents

DEFAULT_MODEL = "clip-ViT-B-32"
DEFAULT_POSTER_DIR = "data/images/posters"


def poster_path(poster_dir: Path, doc_id: str) -> Path:
    """Map 'movie:687163' to <poster_dir>/687163.jpg (download_posters.py naming)."""
    return poster_dir / (doc_id.split(":", 1)[1] + ".jpg")


def load_image(path: Path):
    """Open an image as RGB.

    Pillow detects the real format from the file contents, so the few TMDB
    posters that are WebP files saved with a .jpg name load correctly.
    """
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


class ImageRetriever:
    """Rank movies by CLIP similarity between a query image and their poster."""

    def __init__(
        self,
        documents: dict,
        model_name: str = DEFAULT_MODEL,
        poster_dir: str = DEFAULT_POSTER_DIR,
        cache_dir: str = "data/indexes",
        batch_size: int = 32,
        limit: int | None = None,
    ):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        folder = Path(poster_dir)

        # Index only movies whose poster is on disk; report any that are missing.
        doc_ids = sorted(documents)
        self.doc_ids = [d for d in doc_ids if poster_path(folder, d).is_file()]
        missing = len(doc_ids) - len(self.doc_ids)
        if missing:
            print(f"{missing} movies have no poster file and are not indexed.")
        if limit is not None:
            self.doc_ids = self.doc_ids[:limit]

        self.doc_vectors = self._load_or_encode(folder, cache_dir, batch_size)

    def _cache_paths(self, cache_dir: str) -> tuple[Path, Path]:
        """Return the vector and ID file paths for this model."""
        safe_name = self.model_name.replace("/", "__")
        folder = Path(cache_dir)
        return (
            folder / f"image_{safe_name}_posters.npy",
            folder / f"image_{safe_name}_posters_ids.json",
        )

    def _load_or_encode(self, poster_dir: Path, cache_dir: str, batch_size: int):
        """Load cached poster vectors, or encode every poster and cache them."""
        vector_path, ids_path = self._cache_paths(cache_dir)

        if vector_path.is_file() and ids_path.is_file():
            cached_ids = json.loads(ids_path.read_text(encoding="utf-8"))
            if cached_ids == self.doc_ids:
                print(f"Loaded cached poster vectors: {vector_path}")
                return np.load(vector_path)
            print("Cached poster vectors do not match the posters on disk; re-encoding.")

        print(f"Encoding {len(self.doc_ids)} posters with {self.model_name} ...")
        chunks = []
        # Open images one batch at a time so all 5,000 are never in memory at once.
        for start in range(0, len(self.doc_ids), batch_size):
            batch_ids = self.doc_ids[start:start + batch_size]
            images = [load_image(poster_path(poster_dir, d)) for d in batch_ids]
            chunks.append(self.model.encode(
                images,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32))
            done = start + len(batch_ids)
            if done % (batch_size * 20) < batch_size or done == len(self.doc_ids):
                print(f"  {done}/{len(self.doc_ids)} posters encoded")
        vectors = np.vstack(chunks)

        vector_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(vector_path, vectors)
        ids_path.write_text(json.dumps(self.doc_ids), encoding="utf-8")
        print(f"Saved poster vectors: {vector_path}")
        return vectors

    def encode_image(self, path: str) -> np.ndarray:
        """Embed one query image into the CLIP space."""
        return self.model.encode(
            [load_image(Path(path))],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0].astype(np.float32)

    def query_vector(self, vector: np.ndarray, top_k: int = 10) -> list[tuple[str, float]]:
        """Return the top-k (doc_id, cosine similarity) pairs for a query vector."""
        scores = self.doc_vectors @ vector
        top = np.argsort(-scores, kind="stable")[:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in top]

    def query(self, image_path: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return the top-k (doc_id, cosine similarity) pairs for a query image."""
        return self.query_vector(self.encode_image(image_path), top_k)


def main() -> None:
    """Build the poster index, or search it with an image."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/documents.jsonl")
    parser.add_argument("--poster_dir", default=DEFAULT_POSTER_DIR)
    parser.add_argument("--cache_dir", default="data/indexes")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Index only the first N posters (for a quick test; use a separate --cache_dir)",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true", help="Encode and cache all posters")
    group.add_argument("--image", help="Path to a query image")
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()

    documents = load_documents(args.data)
    retriever = ImageRetriever(
        documents,
        args.model,
        args.poster_dir,
        args.cache_dir,
        args.batch_size,
        args.limit,
    )

    if args.build:
        print(f"Poster index ready: {len(retriever.doc_ids)} movies.")
        return

    print(f"\nModel: {args.model}\nQuery image: {args.image}\n")
    for rank, (doc_id, score) in enumerate(retriever.query(args.image, args.top_k), start=1):
        title = documents[doc_id].get("title_en", "Unknown")
        print(f"{rank}. {title} [{doc_id}] | Cosine: {score:.4f}")


if __name__ == "__main__":
    main()
