"""Evaluate every method on the same test episodes. Thresholds come from validation."""

import json
import random
import time

import numpy as np
import torch
from common import CHECKPOINTS, DEVICE, RESULTS, SEEDS, setup, write_json
from transformers import AutoTokenizer

from abstain_router.data import Episode, sample_options
from abstain_router.inference import null_confidence, plain_confidence, score_episodes
from abstain_router.metrics import ece, summary
from abstain_router.model import BASE_MODEL, NULL_HEADS, AbstainRouter
from abstain_router.router import Router
from abstain_router.training import calibrate

SLICES = {
    "unseen": ("unseen/",), "unseen_random": ("unseen/random",), "unseen_hard": ("unseen/hard",),
    "seen": ("seen/",), "seen_random": ("seen/random",), "seen_hard": ("seen/hard",),
}
SIZES = (2, 5, 10, 15, 20, 25)


def softmax(x):
    x = np.exp(x - x.max(1, keepdims=True))
    return x / x.sum(1, keepdims=True)


def report(logits, setting, episodes):
    """Metrics for each slice, plus the raw predictions."""
    gold = np.array([e.gold for e in episodes])
    groups = np.array([e.group for e in episodes])
    has_null = setting["signal"] == "null"
    choice, conf = null_confidence(logits) if has_null else plain_confidence(logits)[setting["signal"]]
    t = setting["threshold"]
    out = {}
    for name, prefixes in SLICES.items():
        m = np.array([g.startswith(prefixes) for g in groups])
        out[name] = summary(choice[m], conf[m], gold[m], t)
        if has_null:
            shifted = logits[m].copy()
            shifted[:, -1] += t
            probs = softmax(shifted)
            target = np.where(gold[m] == -1, logits.shape[1] - 1, gold[m])
            out[name]["ece"] = ece(probs.max(1), probs.argmax(1) == target)
    out["oos_none_recall"] = float((conf[groups == "oos"] <= t).mean())
    return out, choice, conf


def size_episodes(ctx, k):
    rng = random.Random(100 + k)
    pool = ctx["splits"]["test"]
    out = []
    for tool in pool:
        for query in ctx["queries"]["test"][tool]:
            for present in (True, False):
                options, gold = sample_options(tool, pool, k, present, False, ctx["neighbours"], rng)
                out.append(Episode(query, options, gold, "unseen/size"))
    return out


def latency(folder, ctx, device):
    """Median time for one new query with ten registered tools, tokenisation included."""
    router = Router.load(folder, device)
    router.set_tools({n: ctx["tools"][n] for n in ctx["splits"]["test"][:10]})
    times = []
    for e in ctx["test"][:220]:
        start = time.perf_counter()
        router.route(e.query)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times[20:]))


if __name__ == "__main__":
    ctx = setup()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    val_gold = np.array([e.gold for e in ctx["val"]])
    test_gold = np.array([e.gold for e in ctx["test"]])
    sized = {k: size_episodes(ctx, k) for k in SIZES}
    results, raw, sizes = {}, {"gold": test_gold}, {}

    def add(name, seed, head, val_logits, test_logits):
        setting = calibrate(val_logits, val_gold, head)
        metrics, choice, conf = report(test_logits, setting, ctx["test"])
        results.setdefault(name, []).append({"seed": seed, **setting, "test": metrics})
        raw[f"{name}|{seed}|choice"], raw[f"{name}|{seed}|conf"] = choice, conf
        raw[f"{name}|{seed}|threshold"] = np.array(setting["threshold"])
        print(f"{name:16s} seed {seed} validation {setting['accuracy']:.3f} "
              f"unseen {metrics['unseen']['accuracy']:.3f}", flush=True)
        return setting

    def add_model(name, seed, model):
        head = model.null_head
        logits = {s: score_episodes(model, tokenizer, ctx[s], ctx["tools"]) for s in ("val", "test")}
        setting = add(name, seed, head, logits["val"], logits["test"])
        for k, episodes in sized.items():
            row = score_episodes(model, tokenizer, episodes, ctx["tools"])
            choice, conf = (null_confidence(row) if head != "off"
                            else plain_confidence(row)[setting["signal"]])
            gold = np.array([e.gold for e in episodes])
            sizes.setdefault(name, {}).setdefault(str(k), []).append(
                summary(choice, conf, gold, setting["threshold"])["accuracy"])

    add_model("zero_shot", 0, AbstainRouter("off").to(DEVICE).eval())
    for head in NULL_HEADS:
        for seed in SEEDS:
            model = Router.load(CHECKPOINTS / f"{head}_seed{seed}", DEVICE).model
            add_model(head, seed, model)
            if head == "full" and seed == 0:
                # Check on real data that the option order never changes the answer.
                rng, flips = random.Random(0), 0
                sample = rng.sample([e for e in ctx["test"] if e.group != "oos"], 1000)
                moved = [Episode(e.query, tuple(rng.sample(e.options, 10)), -1, "") for e in sample]
                a = score_episodes(model, tokenizer, sample, ctx["tools"]).argmax(1)
                b = score_episodes(model, tokenizer, moved, ctx["tools"]).argmax(1)
                for x, y, i, j in zip(sample, moved, a, b, strict=True):
                    flips += [*x.options, None][i] != [*y.options, None][j]
                order_changes = flips / len(sample)
    llm_path = RESULTS / "llm_logits.npz"
    if llm_path.exists():
        llm = np.load(llm_path)
        add("llm", 0, "llm", llm["val"], llm["test"])
        results["llm"][0]["test_without_tuning"] = report(
            llm["test"], {"signal": "null", "threshold": 0.0}, ctx["test"])[0]
    folder = CHECKPOINTS / "full_seed0"
    torch.set_num_threads(4)
    timing = {d: latency(folder, ctx, d) for d in dict.fromkeys((DEVICE, "cpu"))}
    write_json(RESULTS / "metrics.json", {
        "methods": results, "sizes": sizes, "latency_ms": timing,
        "order_changes": order_changes, "test_tools": ctx["splits"]["test"],
        "validation_tools": ctx["splits"]["val"]})
    np.savez_compressed(RESULTS / "predictions.npz", **raw)
    print(json.dumps({"latency_ms": timing, "order_changes": order_changes}))
