"""Baseline: Qwen2.5-1.5B-Instruct reads the options and answers with one letter."""

import argparse
import json
import random
import string
import time

import numpy as np
import torch
from common import DEVICE, RESULTS, setup, write_json
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM = (
    "You route user requests to tools. Answer with the letter of the tool that can handle the "
    "request. If no listed tool can handle it, answer with the letter of 'none of these tools'."
)


def prompt(tokenizer, query, options, tools):
    lines = [f"{string.ascii_uppercase[i]}. {o.replace('_', ' ')}: {tools[o]}"
             for i, o in enumerate(options)]
    lines.append(f"{string.ascii_uppercase[len(options)]}. none of these tools")
    user = f"Request: {query}\n\nTools:\n" + "\n".join(lines) + "\n\nAnswer with one letter."
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def score(model, tokenizer, items, tools, batch_size):
    """items: list of (query, options). Return letter logits [N, K + 1]."""
    k = len(items[0][1])
    letters = [tokenizer.encode(c, add_special_tokens=False)[0]
               for c in string.ascii_uppercase[: k + 1]]
    texts = [prompt(tokenizer, q, o, tools) for q, o in items]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros((len(texts), k + 1), dtype=np.float32)
    for i in range(0, len(order), batch_size):
        index = order[i : i + batch_size]
        enc = tokenizer([texts[j] for j in index], return_tensors="pt", padding=True).to(DEVICE)
        logits = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1, letters]
        out[index] = logits.float().cpu().numpy()
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    ctx = setup()
    tokenizer = AutoTokenizer.from_pretrained(NAME, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float16).to(DEVICE).eval()
    out = {}
    for split in ("val", "test"):
        items = [(e.query, e.options) for e in ctx[split]][: args.limit]
        start = time.time()
        out[split] = score(model, tokenizer, items, ctx["tools"], args.batch_size)
        print(split, len(items), f"{time.time() - start:.0f} s", flush=True)

    # How often does the answer change when the same options are listed in another order?
    unseen = [i for i, e in enumerate(ctx["test"][: args.limit]) if e.group.startswith("unseen")]
    rng = random.Random(0)
    picked = rng.sample(unseen, min(500, len(unseen))) if unseen else []
    changed = 0
    if picked:
        moved = [(ctx["test"][i].query, tuple(rng.sample(ctx["test"][i].options, 10)))
                 for i in picked]
        again = score(model, tokenizer, moved, ctx["tools"], args.batch_size)
        for i, (_, options), row in zip(picked, moved, again, strict=True):
            before = [*ctx["test"][i].options, None][int(out["test"][i].argmax())]
            changed += before != [*options, None][int(row.argmax())]
    # One request at a time, ten tools.
    times = []
    for e in ctx["test"][:60]:
        start = time.perf_counter()
        score(model, tokenizer, [(e.query, e.options)], ctx["tools"], 1)
        times.append((time.perf_counter() - start) * 1000)
    extra = {"model": NAME, "order_changes": changed / max(len(picked), 1),
             "order_episodes": len(picked), "latency_ms": float(np.median(times[10:]))}
    print(json.dumps(extra))
    if not args.limit:
        np.savez(RESULTS / "llm_logits.npz", **out)
        write_json(RESULTS / "llm.json", extra)
