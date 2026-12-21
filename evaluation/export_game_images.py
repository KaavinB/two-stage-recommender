"""Fetch and optimize H&M product photos for the articles used in ``docs/game_data.json``.

Downloads only the distinct articles referenced by the game deck's rounds and extra articles
(about 350 photos instead of the full 31 GB catalogue archive), resizes each to a lightweight
WebP thumbnail in ``docs/images/<article_id>.webp``, and writes ``docs/images/manifest.json``
listing the article ids that have a photo so the browser never issues a 404 for missing
catalogue photos.

Run: ``python -m evaluation.export_game_images --game-json docs/game_data.json
--output-dir docs/images``.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

COMPETITION = "h-and-m-personalized-fashion-recommendations"
MANIFEST_FILE = "manifest.json"
HD_SUBDIR = "hd"
DEFAULT_MAX_HEIGHT = 480
DEFAULT_QUALITY = 82
DEFAULT_HD_MAX_HEIGHT = 960
DEFAULT_HD_QUALITY = 86
DEFAULT_WORKERS = 6
MAX_RETRIES = 3

logger = logging.getLogger(__name__)


def collect_article_ids(game_json: Path) -> list[str]:
    """Sorted distinct article ids appearing in any round's history or candidates, or among
    the ``extra_articles`` the site shows outside the rounds."""
    payload = json.loads(game_json.read_text(encoding="utf-8"))
    articles = [
        *payload.get("extra_articles", []),
        *(
            item
            for round_data in payload.get("rounds", [])
            for item in (*round_data.get("history", []), *round_data.get("candidates", []))
        ),
    ]
    return sorted({str(item["article_id"]) for item in articles if item.get("article_id")})


def convert_image_to_webp(
    source: Path,
    destination: Path,
    *,
    max_height: int = DEFAULT_MAX_HEIGHT,
    quality: int = DEFAULT_QUALITY,
) -> Path:
    """Resize ``source`` to at most ``max_height`` pixels tall and save as WebP."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as raw:
        image = ImageOps.exif_transpose(raw)
        if image.mode != "RGB":
            image = image.convert("RGB")
        width, height = image.size
        if height > max_height:
            new_width = max(1, round(width * (max_height / height)))
            image = image.resize((new_width, max_height), Image.Resampling.LANCZOS)
        tmp = destination.with_suffix(".webp.tmp")
        image.save(tmp, format="WEBP", quality=quality, method=4)
        tmp.replace(destination)
    return destination


def write_manifest(output_dir: Path, article_ids: list[str]) -> Path:
    """Write sorted article ids whose ``<article_id>.webp`` exists in ``output_dir``."""
    available = sorted(
        article_id for article_id in article_ids if (output_dir / f"{article_id}.webp").is_file()
    )
    manifest_path = output_dir / MANIFEST_FILE
    manifest_path.write_text(json.dumps(available, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def _find_local_image(images_dir: Path, article_id: str) -> Path | None:
    for candidate in (
        images_dir / article_id[:3] / f"{article_id}.jpg",
        images_dir / f"{article_id}.jpg",
    ):
        if candidate.is_file():
            return candidate
    return None


def _download_from_kaggle(api: Any, article_id: str, scratch_dir: Path) -> Path | None:
    remote_name = f"images/{article_id[:3]}/{article_id}.jpg"
    target_dir = scratch_dir / article_id
    target_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(MAX_RETRIES):
        try:
            api.competition_download_file(
                COMPETITION, remote_name, path=str(target_dir), force=True, quiet=True
            )
            break
        except Exception as exc:
            status = getattr(exc, "status", None)
            if status == 404 or "404" in str(exc) or "Not Found" in str(exc):
                return None
            if attempt + 1 == MAX_RETRIES:
                logger.warning(
                    "Failed to download %s after %d tries: %s", article_id, MAX_RETRIES, exc
                )
                return None
            time.sleep(0.5 * (2**attempt))

    for jpg in target_dir.rglob(f"{article_id}.jpg"):
        return jpg
    for archive in target_dir.rglob("*.zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target_dir)
        for jpg in target_dir.rglob(f"{article_id}.jpg"):
            return jpg
    return None


def _build_kaggle_api() -> Any:
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def export_game_images(
    game_json: Path,
    output_dir: Path,
    *,
    images_dir: Path | None = None,
    max_height: int = DEFAULT_MAX_HEIGHT,
    quality: int = DEFAULT_QUALITY,
    hd_max_height: int | None = None,
    hd_quality: int = DEFAULT_HD_QUALITY,
    workers: int = DEFAULT_WORKERS,
    force: bool = False,
) -> dict[str, int]:
    """Ensure WebP photos exist in ``output_dir`` for every article in ``game_json``.

    When ``hd_max_height`` is set, also writes a higher-resolution tier in
    ``output_dir / "hd"`` (with its own ``manifest.json``) from the same download so the UI
    can serve crisp Retina photos on fast connections and fall back to ``output_dir`` on slow
    connections.
    """
    article_ids = collect_article_ids(game_json)
    output_dir.mkdir(parents=True, exist_ok=True)
    hd_dir = output_dir / HD_SUBDIR if hd_max_height is not None else None
    if hd_dir is not None:
        hd_dir.mkdir(parents=True, exist_ok=True)

    def needs_work(article_id: str) -> bool:
        if force:
            return True
        if not (output_dir / f"{article_id}.webp").is_file():
            return True
        return hd_dir is not None and not (hd_dir / f"{article_id}.webp").is_file()

    def write_tiers(src: Path, article_id: str) -> None:
        std_path = output_dir / f"{article_id}.webp"
        if force or not std_path.is_file():
            convert_image_to_webp(src, std_path, max_height=max_height, quality=quality)
        if hd_dir is not None and hd_max_height is not None:
            hd_path = hd_dir / f"{article_id}.webp"
            if force or not hd_path.is_file():
                convert_image_to_webp(src, hd_path, max_height=hd_max_height, quality=hd_quality)

    todo = [article_id for article_id in article_ids if needs_work(article_id)]
    skipped = len(article_ids) - len(todo)
    converted = 0
    missing: list[str] = []

    if todo:
        if images_dir is not None:
            for article_id in todo:
                src = _find_local_image(images_dir, article_id)
                if src is None:
                    missing.append(article_id)
                    continue
                write_tiers(src, article_id)
                converted += 1
        else:
            api = _build_kaggle_api()
            scratch = Path(tempfile.mkdtemp(prefix="hm-game-images-"))
            try:

                def fetch_one(article_id: str) -> tuple[str, bool]:
                    src = _download_from_kaggle(api, article_id, scratch)
                    if src is None:
                        return article_id, False
                    write_tiers(src, article_id)
                    return article_id, True

                with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                    futures = {pool.submit(fetch_one, aid): aid for aid in todo}
                    for done_idx, future in enumerate(as_completed(futures), start=1):
                        aid, ok = future.result()
                        if ok:
                            converted += 1
                        else:
                            missing.append(aid)
                        if done_idx % 50 == 0 or done_idx == len(todo):
                            logger.info(
                                "Processed %d/%d photos (%d converted, %d missing)",
                                done_idx,
                                len(todo),
                                converted,
                                len(missing),
                            )
            finally:
                shutil.rmtree(scratch, ignore_errors=True)

    write_manifest(output_dir, article_ids)
    if hd_dir is not None:
        write_manifest(hd_dir, article_ids)
    return {
        "total": len(article_ids),
        "converted": converted,
        "skipped": skipped,
        "missing": len(missing),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-json", type=Path, default=Path("docs/game_data.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/images"))
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Optional local H&M images directory (default: download per-article from Kaggle).",
    )
    parser.add_argument("--max-height", type=int, default=DEFAULT_MAX_HEIGHT)
    parser.add_argument("--quality", type=int, default=DEFAULT_QUALITY)
    parser.add_argument(
        "--hd-max-height",
        type=int,
        default=DEFAULT_HD_MAX_HEIGHT,
        help="Height of the high-resolution tier in <output-dir>/hd (0 disables HD tier).",
    )
    parser.add_argument("--hd-quality", type=int, default=DEFAULT_HD_QUALITY)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--force", action="store_true", help="Re-download and overwrite WebPs.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = export_game_images(
        args.game_json,
        args.output_dir,
        images_dir=args.images_dir,
        max_height=args.max_height,
        quality=args.quality,
        hd_max_height=args.hd_max_height if args.hd_max_height > 0 else None,
        hd_quality=args.hd_quality,
        workers=args.workers,
        force=args.force,
    )
    logger.info("Done: %s", summary)


if __name__ == "__main__":
    main()
