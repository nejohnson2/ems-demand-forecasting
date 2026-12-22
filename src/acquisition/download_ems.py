"""
Download EMS Incident Dispatch Data for any configured city.

Streams bulk CSV files to disk with progress tracking and
integrity verification. Supports NYC, SF, and LA datasets.
"""
import argparse
import hashlib
import time

import requests
from tqdm import tqdm

from config.logging_config import setup_logging
from config.settings import CITY, CITY_CONFIGS, get_city_config, city_paths

logger = setup_logging("acquisition.ems")

CHUNK_SIZE = 1024 * 1024  # 1 MB


def download_ems_data(city: str | None = None) -> None:
    """Download the EMS dataset for the given city via bulk CSV export."""
    city = city or CITY
    cfg = get_city_config(city)
    paths = city_paths(city)
    raw_csv = paths["ems_raw_csv"]
    url = cfg["ems_url"]

    raw_csv.parent.mkdir(parents=True, exist_ok=True)

    if raw_csv.exists():
        size_gb = raw_csv.stat().st_size / (1024**3)
        logger.info(
            f"[{city}] EMS CSV already exists ({size_gb:.2f} GB). Skipping download."
        )
        logger.info("Delete the file and re-run to force a fresh download.")
        return

    logger.info(f"[{city}] Starting EMS bulk CSV download...")
    logger.info(f"City: {cfg['name']}")
    logger.info(f"URL: {url}")
    logger.info(f"Destination: {raw_csv}")

    start_time = time.time()
    sha256 = hashlib.sha256()

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    if total_size:
        logger.info(f"Content-Length: {total_size / (1024**3):.2f} GB")

    with (
        open(raw_csv, "wb") as f,
        tqdm(
            total=total_size or None,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=f"Downloading {cfg['name']} EMS data",
        ) as pbar,
    ):
        for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
            f.write(chunk)
            sha256.update(chunk)
            pbar.update(len(chunk))

    elapsed = time.time() - start_time
    file_size = raw_csv.stat().st_size
    logger.info(f"[{city}] Download complete in {elapsed:.0f}s")
    logger.info(f"File size: {file_size / (1024**3):.2f} GB")
    logger.info(f"SHA256: {sha256.hexdigest()}")
    logger.info(f"Speed: {file_size / elapsed / (1024**2):.1f} MB/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download EMS data")
    parser.add_argument(
        "--city", default=CITY, choices=list(CITY_CONFIGS),
        help="City to download data for (default: CITY env var or nyc)",
    )
    args = parser.parse_args()
    download_ems_data(args.city)
