"""Download the trained weights (seed 0) from the GitHub release into weights/."""

import urllib.request
from pathlib import Path

URL = "https://github.com/ahmednaoui23/abstain-router/releases/download/v0.1.0/"
TARGET = Path(__file__).resolve().parents[1] / "weights"

if __name__ == "__main__":
    TARGET.mkdir(exist_ok=True)
    for name in ("router.json", "model.safetensors"):
        if not (TARGET / name).exists():
            urllib.request.urlretrieve(URL + name, TARGET / name)
        print(TARGET / name)
