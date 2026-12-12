"""Start the app locally, training the reference model if needed."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "ai4i2020.csv"
DEFAULT_MODEL = ROOT / "models" / "model.joblib"
def ensure_default_model() -> None:
    if DEFAULT_MODEL.exists():
        return
    if not DEFAULT_DATA.exists():
        try:
            from scripts.download_data import download_dataset
        except ImportError as exc:
            print(
                f"Warning: could not import the dataset downloader ({exc}); "
                "continuing without training the default model.",
                flush=True,
            )
            return

        download_dataset(DEFAULT_DATA)
    subprocess.run(
        [sys.executable, "-m", "ml.train", "--data", str(DEFAULT_DATA), "--output", str(DEFAULT_MODEL.parent)],
        cwd=ROOT,
        check=True,
    )


def main() -> None:
    os.chdir(ROOT)
    ensure_default_model()
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    local_url = (
        f"http://localhost:{port}"
        if host in {"0.0.0.0", "127.0.0.1", "localhost"}
        else f"http://{host}:{port}"
    )
    print(f"PredictiveGuard is starting at {local_url}", flush=True)
    if host in {"0.0.0.0", "127.0.0.1", "localhost"}:
        try:
            with urllib.request.urlopen(f"{local_url}/health", timeout=1) as response:
                if response.status == 200:
                    print(f"PredictiveGuard is already running at {local_url}", flush=True)
                    webbrowser.open(local_url)
                    return
        except OSError:
            pass

        def open_when_ready() -> None:
            for _ in range(60):
                try:
                    with urllib.request.urlopen(f"{local_url}/health", timeout=1):
                        webbrowser.open(local_url)
                        return
                except OSError:
                    time.sleep(0.5)

        import threading

        threading.Thread(target=open_when_ready, daemon=True).start()
    uvicorn.run("backend.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
