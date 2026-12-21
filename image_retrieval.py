"""Image retrieval over movie posters and backdrops with CLIP.

Each image source is a folder of one image per movie, named <tmdb_id>.jpg:

- posters:   data/images/posters/   (download_posters.py)
- backdrops: data/images/backdrops/ (download_backdrops.py)

Every image is encoded once with a CLIP image encoder, and the vectors are
cached per source under data/indexes/. A query image, such as a film still, is
encoded the same way. When several sources are used, each movie is scored by
its best-matching image, so the ranking still has one entry per movie and uses
the same doc_id values as the text methods.

Build the index (encodes every image, cached after the first run):

    python image_retrieval.py --build --sources posters,backdrops

Search with an image:

    python image_retrieval.py --image path/to/still.jpg --sources posters,backdrops
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from baseline_retrieval import load_documents

DEFAULT_MODEL = "clip-ViT-B-32"
DEFAULT_IMAGE_ROOT = "data/images"
SOURCES = ("posters", "backdrops")


def image_path(folder: Path, doc_id: str) -> Path:
    """Map 'movie:687163' to <folder>/687163.jpg (the downloaders' naming)."""
    return folder / (doc_id.split(":", 1)[1] + ".jpg")


def file_hash(path: Path) -> str:
    """Fingerprint a file's contents, so a replaced image is re-encoded."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def load_image(path: Path):
    """Open an image as RGB.

    Pillow detects the real format from the file contents, so the few TMDB
    images that are WebP files saved with a .jpg name load correctly.
    """
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def parse_sources(text: str) -> tuple[str, ...]:
    """Turn 'posters,backdrops' into a validated tuple of source names."""
    sources = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = [source for source in sources if source not in SOURCES]
    if not sources or unknown:
        raise ValueError(f"Unknown image sources {unknown}. Choose from {SOURCES}.")
    return sources


class ImageRetriever:
    """Rank movies by CLIP similarity between a query image and their images."""

    def __init__(
        self,
        documents: dict,
        model_name: str = DEFAULT_MODEL,
        sources: tuple[str, ...] = ("posters",),
        image_root: str = DEFAULT_IMAGE_ROOT,
        cache_dir: str = "data/indexes",
        batch_size: int = 32,
        limit: int | None = None,
    ):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.sources = sources
        self.model = SentenceTransformer(model_name)

        # One cached vector matrix per source, each with its own doc_id list.
        self.source_ids: dict[str, list[str]] = {}
        self.source_vectors: dict[str, np.ndarray] = {}
        all_ids = sorted(documents)
        for source in sources:
            folder = Path(image_root) / source
            ids = [d for d in all_ids if image_path(folder, d).is_file()]
            missing = len(all_ids) - len(ids)
            if missing:
                print(f"{missing} movies have no {source} file and are not indexed by it.")
            if limit is not None:
                ids = ids[:limit]
            self.source_ids[source] = ids
            self.source_vectors[source] = self._load_or_encode(
                source, folder, ids, cache_dir, batch_size
            )

        # The ranking covers every movie with at least one indexed image.
        self.doc_ids = sorted(set().union(*self.source_ids.values()))
        position = {doc_id: i for i, doc_id in enumerate(self.doc_ids)}
        self.source_positions = {
            source: np.array([position[d] for d in ids], dtype=np.int64)
            for source, ids in self.source_ids.items()
        }

    def _cache_paths(self, source: str, cache_dir: str) -> tuple[Path, Path, Path]:
        """Return the vector, ID, and file-hash paths for this model and source."""
        safe_name = self.model_name.replace("/", "__")
        folder = Path(cache_dir)
        stem = f"image_{safe_name}_{source}"
        return (
            folder / f"{stem}.npy",
            folder / f"{stem}_ids.json",
            folder / f"{stem}_hashes.json",
        )

    def _load_or_encode(
        self,
        source: str,
        folder: Path,
        ids: list[str],
        cache_dir: str,
        batch_size: int,
    ) -> np.ndarray:
        """Load cached vectors for one source, encoding only images that are new or changed.

        Each cached vector is stored with a hash of its image file's contents,
        so replacing an image (such as a backdrop swapped by download_backdrops.py)
        re-encodes that image even though its movie ID is unchanged. A cache
        without hashes is not trusted and is rebuilt in full.
        """
        vector_path, ids_path, hashes_path = self._cache_paths(source, cache_dir)
        hashes = [file_hash(image_path(folder, d)) for d in ids]

        cached: dict[str, tuple[str, np.ndarray]] = {}
        if vector_path.is_file() and ids_path.is_file() and hashes_path.is_file():
            cached_ids = json.loads(ids_path.read_text(encoding="utf-8"))
            cached_hashes = json.loads(hashes_path.read_text(encoding="utf-8"))
            cached_vectors = np.load(vector_path)
            if cached_ids == ids and cached_hashes == hashes:
                print(f"Loaded cached {source} vectors: {vector_path}")
                return cached_vectors
            cached = {
                d: (h, cached_vectors[i])
                for i, (d, h) in enumerate(zip(cached_ids, cached_hashes))
            }
        elif vector_path.is_file():
            print(f"Cached {source} vectors have no file hashes; re-encoding all.")

        to_encode = [
            i for i, (d, h) in enumerate(zip(ids, hashes))
            if d not in cached or cached[d][0] != h
        ]
        vectors = np.zeros((len(ids), 0), dtype=np.float32)
        if cached:
            dim = next(iter(cached.values()))[1].shape[0]
            vectors = np.zeros((len(ids), dim), dtype=np.float32)
            for i, d in enumerate(ids):
                if d in cached and cached[d][0] == hashes[i]:
                    vectors[i] = cached[d][1]
            print(
                f"Reusing {len(ids) - len(to_encode)} cached {source} vectors; "
                f"encoding {len(to_encode)} new or changed images."
            )

        if to_encode:
            new_vectors = self._encode_files(
                source, [image_path(folder, ids[i]) for i in to_encode], batch_size
            )
            if vectors.shape[1] == 0:
                vectors = np.zeros((len(ids), new_vectors.shape[1]), dtype=np.float32)
            vectors[to_encode] = new_vectors

        vector_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(vector_path, vectors)
        ids_path.write_text(json.dumps(ids), encoding="utf-8")
        hashes_path.write_text(json.dumps(hashes), encoding="utf-8")
        print(f"Saved {source} vectors: {vector_path}")
        return vectors

    def _encode_files(self, source: str, paths: list[Path], batch_size: int) -> np.ndarray:
        """Encode image files with CLIP, one batch at a time to limit memory."""
        print(f"Encoding {len(paths)} {source} with {self.model_name} ...")
        chunks = []
        for start in range(0, len(paths), batch_size):
            batch = paths[start:start + batch_size]
            images = [load_image(path) for path in batch]
            chunks.append(self.model.encode(
                images,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32))
            done = start + len(batch)
            if done % (batch_size * 20) < batch_size or done == len(paths):
                print(f"  {done}/{len(paths)} {source} encoded")
        return np.vstack(chunks)

    def encode_image(self, path: str) -> np.ndarray:
        """Embed one query image into the CLIP space."""
        return self.model.encode(
            [load_image(Path(path))],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0].astype(np.float32)

    def score_all(self, vector: np.ndarray) -> np.ndarray:
        """Return one score per movie in self.doc_ids: its best image's similarity."""
        scores = np.full(len(self.doc_ids), -np.inf, dtype=np.float32)
        for source in self.sources:
            similarities = self.source_vectors[source] @ vector
            np.maximum.at(scores, self.source_positions[source], similarities)
        return scores

    def query_vector(self, vector: np.ndarray, top_k: int = 10) -> list[tuple[str, float]]:
        """Return the top-k (doc_id, score) pairs for a query vector."""
        scores = self.score_all(vector)
        top = np.argsort(-scores, kind="stable")[:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in top]

    def query(self, image_path_text: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return the top-k (doc_id, score) pairs for a query image."""
        return self.query_vector(self.encode_image(image_path_text), top_k)


def main() -> None:
    """Build the image index, or search it with an image."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/documents.jsonl")
    parser.add_argument("--image_root", default=DEFAULT_IMAGE_ROOT)
    parser.add_argument(
        "--sources",
        default="posters",
        help=f"Comma-separated image sources to index: {', '.join(SOURCES)}",
    )
    parser.add_argument("--cache_dir", default="data/indexes")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Index only the first N images per source (for a quick test; use a separate --cache_dir)",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true", help="Encode and cache all images")
    group.add_argument("--image", help="Path to a query image")
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()

    documents = load_documents(args.data)
    retriever = ImageRetriever(
        documents,
        args.model,
        parse_sources(args.sources),
        args.image_root,
        args.cache_dir,
        args.batch_size,
        args.limit,
    )

    if args.build:
        counts = ", ".join(f"{len(ids)} {s}" for s, ids in retriever.source_ids.items())
        print(f"Image index ready: {len(retriever.doc_ids)} movies ({counts}).")
        return

    print(f"\nModel: {args.model} ({args.sources})\nQuery image: {args.image}\n")
    for rank, (doc_id, score) in enumerate(retriever.query(args.image, args.top_k), start=1):
        title = documents[doc_id].get("title_en", "Unknown")
        print(f"{rank}. {title} [{doc_id}] | Cosine: {score:.4f}")


if __name__ == "__main__":
    main()
