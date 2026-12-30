"""Download CLINC150 (Larson et al., 2019, CC BY 3.0) into data/."""

import json
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
TARGET = Path(__file__).resolve().parents[1] / "data" / "clinc_full.json"

if __name__ == "__main__":
    TARGET.parent.mkdir(exist_ok=True)
    if not TARGET.exists():
        urllib.request.urlretrieve(URL, TARGET)
    data = json.loads(TARGET.read_text(encoding="utf-8"))
    print({split: len(rows) for split, rows in data.items()})
