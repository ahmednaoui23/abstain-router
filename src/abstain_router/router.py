"""Small public interface: register tools once, then route queries."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from .data import tool_text
from .inference import embed
from .model import BASE_MODEL, AbstainRouter


@dataclass(frozen=True)
class Decision:
    tool: str | None  # None means that no tool fits
    probabilities: dict[str, float]  # one entry for each tool, plus "none"


class Router:
    def __init__(self, model: AbstainRouter, tokenizer, threshold: float = 0.0):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.threshold = threshold
        self.names: list[str] = []
        self._vectors: torch.Tensor | None = None

    @classmethod
    def load(cls, folder: str | Path, device: str | None = None) -> "Router":
        folder = Path(folder)
        config = json.loads((folder / "router.json").read_text(encoding="utf-8"))
        model = AbstainRouter(config["null_head"], pretrained=False)
        weights = {k: v.float() if v.is_floating_point() else v
                   for k, v in load_file(folder / "model.safetensors").items()}
        model.load_state_dict(weights)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return cls(model.to(device), AutoTokenizer.from_pretrained(BASE_MODEL), config["threshold"])

    @staticmethod
    def save(folder: str | Path, model: AbstainRouter, threshold: float) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        weights = {k: (v.half() if v.is_floating_point() else v).cpu().contiguous()
                   for k, v in model.state_dict().items()}
        save_file(weights, folder / "model.safetensors")
        config = {"base": BASE_MODEL, "null_head": model.null_head, "threshold": threshold}
        (folder / "router.json").write_text(json.dumps(config, indent=1), encoding="utf-8")

    def set_tools(self, tools: dict[str, str]) -> None:
        """Encode the tools once. Later calls to route only encode the query."""
        if not tools:
            raise ValueError("At least one tool is needed.")
        self.names = list(tools)
        self._vectors = embed(self.model, self.tokenizer,
                              [tool_text(n, d) for n, d in tools.items()])

    @torch.no_grad()
    def route(self, query: str) -> Decision:
        if self._vectors is None:
            raise RuntimeError("Call set_tools before route.")
        vector = embed(self.model, self.tokenizer, [query])
        logits = self.model.score(vector, self._vectors[None])[0]
        # Adding the threshold to "none" makes the most probable answer match the decision.
        logits[-1] += self.threshold
        probs = logits.softmax(0).tolist()
        best = max(range(len(probs)), key=probs.__getitem__)
        tool = self.names[best] if best < len(self.names) else None
        return Decision(tool, dict(zip([*self.names, "none"], probs, strict=True)))
