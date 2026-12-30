"""Fill docs/README.template.md with the numbers of results/ and write README.md."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "zero_shot": "MiniLM zero-shot",
    "llm": "Qwen2.5-1.5B-Instruct",
    "off": "Fine-tuned, no none",
    "constant": "Fine-tuned, constant none",
    "scores": "Score-only none head",
    "full": "**abstain-router**",
}


def main():
    data = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))
    llm = json.loads((ROOT / "results/llm.json").read_text(encoding="utf-8"))
    runs = data["methods"]

    def values(method, part, key):
        return [100 * (r["test"][part][key] if key else r["test"][part]) for r in runs[method]]

    def cell(method, part, key):
        v = values(method, part, key)
        return f"{np.mean(v):.1f} ({np.std(v, ddof=1):.1f})" if len(v) > 1 else f"{v[0]:.1f}"

    def table(columns):
        lines = ["| Method | " + " | ".join(c[0] for c in columns) + " |",
                 "|---|" + "---:|" * len(columns)]
        for m, label in NAMES.items():
            lines.append(f"| {label} | " + " | ".join(cell(m, p, k) for _, p, k in columns) + " |")
        return "\n".join(lines)

    def mean(method, part, key="accuracy"):
        return float(np.mean(values(method, part, key)))

    sizes = ["2", "5", "10", "15", "20", "25"]
    size_lines = ["| Method | " + " | ".join(f"{k} tools" for k in sizes) + " |",
                  "|---|" + "---:|" * len(sizes)]
    for m in ("zero_shot", "off", "constant", "scores", "full"):
        row = " | ".join(f"{100 * np.mean(data['sizes'][m][k]):.1f}" for k in sizes)
        size_lines.append(f"| {NAMES[m]} | {row} |")

    tuned = [mean(m, "unseen") for m in ("off", "constant", "scores", "full")]
    raw = runs["llm"][0]["test_without_tuning"]["unseen"]
    findings = [
        f"Fine-tuning on other tools helps on new ones: {mean('zero_shot', 'unseen'):.1f} % "
        f"for the untrained encoder, {mean('full', 'unseen'):.1f} % for abstain-router.",
        f"Qwen, about 65 times larger and not trained on this task, reaches "
        f"{mean('llm', 'unseen'):.1f} % with a tuned threshold and {100 * raw['accuracy']:.1f} % without. "
        f"Without the threshold it finds the right tool in {100 * raw['tool_accuracy']:.1f} % of "
        f"the episodes that contain it, but says \"none\" in only {100 * raw['none_recall']:.1f} % "
        f"of the episodes where it is missing.",
        f"The order of the tools matters for Qwen: its answer changed in "
        f" {100 * llm['order_changes']:.1f} % of {llm['order_episodes']} "
        f"episodes when the same tools were listed in another order. The answer of "
        f"abstain-router changed in {100 * data['order_changes']:.1f} % of 1,000 episodes.",
        f"The way of modelling \"none\" matters much less than expected: the four fine-tuned "
        f"variants are between {min(tuned):.1f} % and {max(tuned):.1f} %. The simpler score-only "
        f"head is even slightly ahead on this test. abstain-router stays the main model because "
        f"it was the planned one and has the best average on validation. Choosing the winner on "
        f"the test would be unfair.",
    ]
    timing = data["latency_ms"]
    speed = "\n".join([
        "Median time for one request with 10 tools, tokenisation included:", "",
        "| Method | GPU (RTX 4050 Laptop) | CPU (4 threads) |", "|---|---:|---:|",
        f"| abstain-router, tools cached | {timing['cuda']:.1f} ms | {timing['cpu']:.1f} ms |",
        f"| Qwen2.5-1.5B-Instruct, one pass | {llm['latency_ms']:.1f} ms | not measured |"])
    blocks = {
        "MAIN": table([("All", "unseen", "accuracy"),
                       ("Random candidates", "unseen_random", "accuracy"),
                       ("Hard candidates", "unseen_hard", "accuracy")]),
        "FINDINGS": "\n".join(f"- {f}" for f in findings),
        "DETAIL": table([("Tool chosen correctly", "unseen", "tool_accuracy"),
                         ("None precision", "unseen", "none_precision"),
                         ("None recall", "unseen", "none_recall"),
                         ("None F1", "unseen", "none_f1"), ("AUROC", "unseen", "auroc"),
                         ("Out of scope", "oos_none_recall", None)]),
        "SEEN": table([("Random candidates", "seen_random", "accuracy"),
                       ("Hard candidates", "seen_hard", "accuracy")]),
        "SIZES": "\n".join(size_lines),
        "SPEED": speed,
        "FULL": f"{mean('full', 'unseen'):.0f}",
    }
    text = (ROOT / "docs/README.template.md").read_text(encoding="utf-8")
    for key, block in blocks.items():
        text = text.replace(f"@@{key}@@", block)
    (ROOT / "README.md").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
