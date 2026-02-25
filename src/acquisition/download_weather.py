"""
Download weather data from NOAA for NYC Central Park.

Sources:
1. ISD-Lite (hourly): station 725053-94728, yearly gzipped files
2. GHCN-Daily: station USW00094728, single gzipped CSV
"""
import gzip
import shutil
from pathlib import Path

import requests
from tqdm import tqdm

from config.logging_config import setup_logging
from config.settings import (
    GHCN_STATION,
    GHCN_URL,
    ISD_LITE_URL_TEMPLATE,
    ISD_STATION,
    RAW_DIR,
)

logger = setup_logging("acquisition.weather")

ISD_LITE_DIR = RAW_DIR / "weather" / "isd_lite"
GHCN_DIR = RAW_DIR / "weather" / "ghcn_daily"


def download_file(url: str, dest: Path, desc: str = "") -> bool:
    """Download a single file with progress tracking."""
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
    except requests.RequestException as e:
        logger.warning(f"Failed to download {url}: {e}")
        return False

    total = int(response.headers.get("content-length", 0))
    with (
        open(dest, "wb") as f,
        tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=desc,
            leave=False,
        ) as pbar,
    ):
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))
    return True


def download_isd_lite(start_year: int = 2005, end_year: int = 2025) -> None:
    """Download ISD-Lite hourly weather files for each year."""
    ISD_LITE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Downloading ISD-Lite hourly data ({start_year}-{end_year})...")

    downloaded = 0
    for year in tqdm(range(start_year, end_year + 1), desc="ISD-Lite years"):
        url = ISD_LITE_URL_TEMPLATE.format(year=year, station=ISD_STATION)
        gz_path = ISD_LITE_DIR / f"{ISD_STATION}-{year}.gz"
        txt_path = ISD_LITE_DIR / f"{ISD_STATION}-{year}.txt"

        if txt_path.exists():
            continue

        if download_file(url, gz_path, desc=str(year)):
            # Decompress
            with gzip.open(gz_path, "rb") as f_in, open(txt_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            gz_path.unlink()
            downloaded += 1

    logger.info(f"ISD-Lite: {downloaded} new files downloaded to {ISD_LITE_DIR}")


def download_ghcn_daily() -> None:
    """Download GHCN-Daily data for Central Park."""
    GHCN_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = GHCN_DIR / f"{GHCN_STATION}.csv"

    if csv_path.exists():
        logger.info(f"GHCN-Daily already exists: {csv_path}")
        return

    logger.info(f"Downloading GHCN-Daily data for station {GHCN_STATION}...")
    gz_path = GHCN_DIR / f"{GHCN_STATION}.csv.gz"

    if download_file(GHCN_URL, gz_path, desc="GHCN-Daily"):
        with gzip.open(gz_path, "rb") as f_in, open(csv_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        gz_path.unlink()
        size_mb = csv_path.stat().st_size / (1024**2)
        logger.info(f"GHCN-Daily downloaded: {size_mb:.1f} MB")
    else:
        logger.error("Failed to download GHCN-Daily data.")


if __name__ == "__main__":
    download_isd_lite()
    download_ghcn_daily()
