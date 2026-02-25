"""
Download NYC EMS Incident Dispatch Data (bulk CSV export).

Streams the ~8.4GB CSV file to disk with progress tracking and
integrity verification.
"""
import hashlib
import time

import requests
from tqdm import tqdm

from config.logging_config import setup_logging
from config.settings import EMS_BULK_URL, EMS_RAW_CSV

logger = setup_logging("acquisition.ems")

CHUNK_SIZE = 1024 * 1024  # 1 MB


def download_ems_data() -> None:
    """Download the full EMS dataset via bulk CSV export."""
    EMS_RAW_CSV.parent.mkdir(parents=True, exist_ok=True)

    if EMS_RAW_CSV.exists():
        size_gb = EMS_RAW_CSV.stat().st_size / (1024**3)
        logger.info(f"EMS CSV already exists ({size_gb:.2f} GB). Skipping download.")
        logger.info("Delete the file and re-run to force a fresh download.")
        return

    logger.info("Starting EMS bulk CSV download...")
    logger.info(f"URL: {EMS_BULK_URL}")
    logger.info(f"Destination: {EMS_RAW_CSV}")

    start_time = time.time()
    sha256 = hashlib.sha256()

    response = requests.get(EMS_BULK_URL, stream=True, timeout=60)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    logger.info(f"Content-Length: {total_size / (1024**3):.2f} GB")

    with (
        open(EMS_RAW_CSV, "wb") as f,
        tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc="Downloading EMS data",
        ) as pbar,
    ):
        for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
            f.write(chunk)
            sha256.update(chunk)
            pbar.update(len(chunk))

    elapsed = time.time() - start_time
    file_size = EMS_RAW_CSV.stat().st_size
    logger.info(f"Download complete in {elapsed:.0f}s")
    logger.info(f"File size: {file_size / (1024**3):.2f} GB")
    logger.info(f"SHA256: {sha256.hexdigest()}")
    logger.info(f"Speed: {file_size / elapsed / (1024**2):.1f} MB/s")


def verify_row_count() -> None:
    """Quick row count verification using line counting."""
    if not EMS_RAW_CSV.exists():
        logger.warning("EMS CSV not found, cannot verify.")
        return

    logger.info("Counting rows (this may take a moment)...")
    count = 0
    with open(EMS_RAW_CSV, "rb") as f:
        for _ in f:
            count += 1
    # Subtract 1 for header
    row_count = count - 1
    logger.info(f"Row count: {row_count:,} (expected ~28,697,378)")

    if row_count < 25_000_000:
        logger.warning(
            f"Row count ({row_count:,}) is lower than expected. "
            "The download may be incomplete."
        )


if __name__ == "__main__":
    download_ems_data()
    verify_row_count()
