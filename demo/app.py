"""Local demo. Run: python demo/app.py, then open http://127.0.0.1:8000"""

import sys
from pathlib import Path
from threading import Lock

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from abstain_router import Router  # noqa: E402
from abstain_router.data import load_tools, split_tools  # noqa: E402

WEIGHTS = next((p for p in (ROOT / "weights", ROOT / "checkpoints" / "full_seed0")
                if (p / "model.safetensors").exists()), None)
if WEIGHTS is None:
    sys.exit("No weights found. Run: python scripts/download_weights.py")

app = FastAPI(title="abstain-router")
router = Router.load(WEIGHTS)
lock = Lock()  # the tool list is shared, so requests are answered one at a time
catalogue = load_tools()
unseen = set(split_tools(catalogue)["test"])


class Tool(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    description: str = Field(min_length=1, max_length=300)


class Request(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    tools: list[Tool] = Field(min_length=1, max_length=50)


@app.get("/")
def page():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/tools")
def tools():
    return [{"name": n, "description": d, "unseen": n in unseen} for n, d in catalogue.items()]


@app.post("/route")
def route(request: Request):
    table = {t.name.strip(): t.description.strip() for t in request.tools}
    if len(table) != len(request.tools):
        raise HTTPException(422, "Tool names must be different.")
    if "none" in table:
        raise HTTPException(422, "The name 'none' is reserved.")
    with lock:
        router.set_tools(table)
        decision = router.route(request.query)
    return {"tool": decision.tool, "probabilities": decision.probabilities}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
