"""Download one poster per movie for image retrieval.

The posters form the image index: an image query (a film still) is matched
against them to find its movie. TMDB serves images from a public CDN, so no
API key is needed.

Posters are saved as data/images/posters/<tmdb_id>.jpg at width 342, about
50 KB each (roughly 250 MB for the collection). CLIP-style models resize
images to 224 px, so larger sizes add download time without helping retrieval.

The script is safe to stop and re-run: posters already on disk are skipped,
and each file is written to a temporary name first, so an interrupted
download never leaves a broken image behind. Every outcome is recorded in
data/images/posters_manifest.csv.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import requests

IMAGE_BASE_URL = "https://image.tmdb.org/t/p"
DEFAULT_SIZE = "w342"
TMDB_SIZES = ("w92", "w154", "w185", "w342", "w500", "w780", "original")


def load_poster_paths(documents_path: str) -> list[tuple[str, str]]:
    """Return (doc_id, poster_path) for every movie that has a poster."""
    posters = []
    with open(documents_path, encoding="utf-8") as file:
        for line in file:
            document = json.loads(line)
            if document.get("poster_path"):
                posters.append((document["doc_id"], document["poster_path"]))
    return posters


def poster_file_name(doc_id: str) -> str:
    """Map 'movie:687163' to '687163.jpg'."""
    return doc_id.split(":", 1)[1] + ".jpg"


def looks_like_image(content: bytes) -> bool:
    """Return True if the bytes start with a JPEG, PNG, or WebP signature."""
    return (
        content[:3] == b"\xff\xd8\xff"
        or content[:8] == b"\x89PNG\r\n\x1a\n"
        or (content[:4] == b"RIFF" and content[8:12] == b"WEBP")
    )


def download(session: requests.Session, url: str, target: Path, retries: int) -> str:
    """Download one image to target; return 'downloaded' or an error message."""
    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, timeout=30)
            if response.status_code == 404:
                return "error: 404 not found"
            if response.status_code == 429 or response.status_code >= 500:
                raise requests.HTTPError(f"HTTP {response.status_code}")
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "")
            # The CDN occasionally omits Content-Type; then check the file signature.
            if not (content_type.startswith("image/") or looks_like_image(response.content)):
                return f"error: not an image ({content_type or 'no Content-Type'})"

            partial = target.with_suffix(".part")
            partial.write_bytes(response.content)
            partial.replace(target)  # Only complete files get the .jpg name.
            return "downloaded"
        except requests.RequestException as error:
            if attempt == retries:
                return f"error: {error}"
            time.sleep(2 ** attempt)  # Back off: 2 s, 4 s, ...
    return "error: no attempts made"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/documents.jsonl")
    parser.add_argument("--out_dir", default="data/images/posters")
    parser.add_argument("--manifest", default="data/images/posters_manifest.csv")
    parser.add_argument("--size", default=DEFAULT_SIZE, choices=TMDB_SIZES)
    parser.add_argument(
        "--delay",
        type=float,
        default=0.05,
        help="Seconds to wait between downloads, to stay polite to the CDN",
    )
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N movies (for a quick test run)",
    )
    args = parser.parse_args()

    posters = load_poster_paths(args.data)
    if args.limit is not None:
        posters = posters[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "UMich-SI650-poster-downloader/1.0"})

    rows = []
    counts = {"downloaded": 0, "skipped": 0, "error": 0}
    print(f"Posters to process: {len(posters)} -> {out_dir} (size {args.size})")

    for number, (doc_id, poster_path) in enumerate(posters, start=1):
        target = out_dir / poster_file_name(doc_id)
        url = f"{IMAGE_BASE_URL}/{args.size}{poster_path}"

        if target.is_file() and target.stat().st_size > 0:
            status = "skipped"
        else:
            status = download(session, url, target, args.retries)
            time.sleep(args.delay)

        counts["error" if status.startswith("error") else status] += 1
        rows.append({
            "doc_id": doc_id,
            "file": target.as_posix(),
            "url": url,
            "status": status,
        })

        if number % 250 == 0 or number == len(posters):
            print(
                f"  {number}/{len(posters)}  downloaded={counts['downloaded']}"
                f"  skipped={counts['skipped']}  errors={counts['error']}"
            )

    manifest = Path(args.manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["doc_id", "file", "url", "status"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nManifest: {manifest}")
    if counts["error"]:
        print(f"{counts['error']} posters failed; re-run the script to retry them.")


if __name__ == "__main__":
    main()
