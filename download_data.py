"""Download the public UCI AI4I 2020 predictive-maintenance CSV."""

from __future__ import annotations

import io
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)
OUTPUT = Path("data") / "ai4i2020.csv"
MANUAL_INSTRUCTIONS = (
    "Automatic dataset download failed. Download the AI4I 2020 Predictive Maintenance "
    "Dataset from https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset, "
    "extract ai4i2020.csv, and place it at data/ai4i2020.csv."
)


def download_dataset(destination: Path = OUTPUT) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size:
        return destination
    try:
        request = urllib.request.Request(
            DATASET_URL, headers={"User-Agent": "PredictiveGuard/1.0"}
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            csv_names = [name for name in archive.namelist() if name.lower().endswith("ai4i2020.csv")]
            if not csv_names:
                csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError("The UCI download contained no CSV file.")
            destination.write_bytes(archive.read(csv_names[0]))
        return destination
    except (OSError, urllib.error.URLError, zipfile.BadZipFile, ValueError) as exc:
        raise RuntimeError(f"{MANUAL_INSTRUCTIONS}\nDownload error: {exc}") from exc


def main() -> None:
    try:
        path = download_dataset()
        print(f"Dataset ready: {path} ({path.stat().st_size:,} bytes)")
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
