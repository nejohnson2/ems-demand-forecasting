"""
Download weather data from NOAA for any configured city.

Sources:
1. ISD-Lite (hourly): yearly gzipped files per station
2. GHCN-Daily: single gzipped CSV per station
"""
import argparse
import gzip
import shutil
from pathlib import Path

import requests
from tqdm import tqdm

from config.logging_config import setup_logging
from config.settings import CITY, CITY_CONFIGS, ISD_LITE_URL_TEMPLATE, get_city_config, city_paths

logger = setup_logging("acquisition.weather")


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


def download_isd_lite(city: str | None = None) -> None:
    """Download ISD-Lite hourly weather files for each year."""
    city = city or CITY
    cfg = get_city_config(city)
    paths = city_paths(city)
    isd_station = cfg["isd_station"]
    data_start_year = int(cfg["data_start"][:4])
    data_end_year = int(cfg["data_end"][:4])

    isd_dir = paths["raw_dir"] / "weather" / "isd_lite"
    isd_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        f"[{city}] Downloading ISD-Lite hourly data for station {isd_station} "
        f"({data_start_year}-{data_end_year})..."
    )

    downloaded = 0
    for year in tqdm(
        range(data_start_year, data_end_year + 1), desc="ISD-Lite years"
    ):
        url = ISD_LITE_URL_TEMPLATE.format(year=year, station=isd_station)
        gz_path = isd_dir / f"{isd_station}-{year}.gz"
        txt_path = isd_dir / f"{isd_station}-{year}.txt"

        if txt_path.exists():
            continue

        if download_file(url, gz_path, desc=str(year)):
            with gzip.open(gz_path, "rb") as f_in, open(txt_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            gz_path.unlink()
            downloaded += 1

    logger.info(f"[{city}] ISD-Lite: {downloaded} new files downloaded to {isd_dir}")


def download_ghcn_daily(city: str | None = None) -> None:
    """Download GHCN-Daily data for the city's weather station."""
    city = city or CITY
    cfg = get_city_config(city)
    paths = city_paths(city)
    ghcn_station = cfg["ghcn_station"]

    ghcn_dir = paths["raw_dir"] / "weather" / "ghcn_daily"
    ghcn_dir.mkdir(parents=True, exist_ok=True)
    csv_path = ghcn_dir / f"{ghcn_station}.csv"

    if csv_path.exists():
        logger.info(f"[{city}] GHCN-Daily already exists: {csv_path}")
        return

    ghcn_url = (
        f"https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station/{ghcn_station}.csv.gz"
    )

    logger.info(f"[{city}] Downloading GHCN-Daily data for station {ghcn_station}...")
    gz_path = ghcn_dir / f"{ghcn_station}.csv.gz"

    if download_file(ghcn_url, gz_path, desc="GHCN-Daily"):
        with gzip.open(gz_path, "rb") as f_in, open(csv_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        gz_path.unlink()
        size_mb = csv_path.stat().st_size / (1024**2)
        logger.info(f"[{city}] GHCN-Daily downloaded: {size_mb:.1f} MB")
    else:
        logger.error(f"[{city}] Failed to download GHCN-Daily data.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download weather data")
    parser.add_argument(
        "--city", default=CITY, choices=list(CITY_CONFIGS),
        help="City to download data for",
    )
    args = parser.parse_args()
    download_isd_lite(args.city)
    download_ghcn_daily(args.city)
