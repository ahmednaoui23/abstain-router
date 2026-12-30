"""Training loop."""

from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .data import NONE, Episode, sample_options, tool_text
from .inference import null_confidence, plain_confidence, score_episodes
from .metrics import summary, tune_threshold
from .model import BASE_MODEL, AbstainRouter


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def calibrate(logits: np.ndarray, gold: np.ndarray, null_head: str) -> dict:
    """Pick the confidence signal and the threshold on validation data."""
    signals = {"null": null_confidence(logits)} if null_head != "off" else plain_confidence(logits)
    best = None
    for name, (choice, conf) in signals.items():
        threshold = tune_threshold(choice, conf, gold)
        accuracy = summary(choice, conf, gold, threshold)["accuracy"]
        if best is None or accuracy > best["accuracy"]:
            best = {"signal": name, "threshold": threshold, "accuracy": accuracy}
    return best


def render_tool(name: str, tools: dict[str, str], rng: random.Random) -> str:
    """Vary the tool text so that the model does not memorise one fixed string."""
    draw = rng.random()
    if draw < 0.6:
        return tool_text(name, tools[name])
    return tools[name] if draw < 0.9 else name.replace("_", " ")


def train(
    null_head: str,
    seed: int,
    train_queries: dict[str, list[str]],
    seen: list[str],
    tools: dict[str, str],
    neighbours: dict[str, list[str]],
    val_episodes: list[Episode],
    epochs: int = 6,
    batch_size: int = 64,
    lr: float = 3e-5,
    head_lr: float = 1e-3,
    p_missing: float = 0.35,
    p_oos: float = 0.05,
    device: str = "cuda",
    log=print,
) -> tuple[AbstainRouter, dict]:
    set_seed(seed)
    rng = random.Random(seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AbstainRouter(null_head).to(device)
    encoder = list(model.encoder.parameters())
    known = {id(p) for p in encoder}
    head = [p for p in model.parameters() if id(p) not in known]
    optimizer = torch.optim.AdamW(
        [{"params": encoder, "lr": lr, "weight_decay": 0.01},
         {"params": head, "lr": head_lr, "weight_decay": 0.0}]
    )
    items = [(q, t) for t in seen for q in train_queries[t]]
    steps = epochs * (len(items) // batch_size)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    val_gold = np.array([e.gold for e in val_episodes])
    best_state, best, history = None, {"accuracy": -1.0}, []

    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(items)
        start, losses = time.time(), []
        for i in range(0, len(items) - batch_size + 1, batch_size):
            k = rng.randint(2, 16)
            queries, option_rows, golds = [], [], []
            for query, tool in items[i : i + batch_size]:
                # Without a "none" output, only episodes that contain the right tool are usable.
                draw = rng.random() if null_head != "off" else 1.0
                if draw < p_oos:
                    queries.append(rng.choice(train_queries["oos"]))
                    option_rows.append(tuple(rng.sample(seen, k)))
                    golds.append(NONE)
                    continue
                present = draw >= p_oos + p_missing
                options, gold = sample_options(tool, seen, k, present, rng.random() < 0.5,
                                               neighbours, rng)
                queries.append(query)
                option_rows.append(options)
                golds.append(gold)
            unique = sorted({o for row in option_rows for o in row})
            column = {o: j for j, o in enumerate(unique)}
            texts = queries + [render_tool(o, tools, rng) for o in unique]
            enc = tokenizer(texts, padding=True, truncation=True, max_length=64,
                            return_tensors="pt").to(device)
            index = torch.tensor([[column[o] for o in row] for row in option_rows], device=device)
            target = torch.tensor([k if g == NONE else g for g in golds], device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                vectors = model.encode(enc["input_ids"], enc["attention_mask"])
            logits = model.score(vectors[: len(queries)], vectors[len(queries) :][index])
            loss = nn.functional.cross_entropy(logits, target)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            losses.append(loss.item())
        val_logits = score_episodes(model, tokenizer, val_episodes, tools)
        result = calibrate(val_logits, val_gold, null_head)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **result,
                        "seconds": time.time() - start})
        log(f"{null_head} seed {seed} epoch {epoch}: loss {history[-1]['loss']:.3f} "
            f"validation accuracy {result['accuracy']:.4f} ({history[-1]['seconds']:.0f} s)")
        if result["accuracy"] > best["accuracy"]:
            best = {**result, "epoch": epoch}
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, {"best": best, "history": history, "epochs": epochs, "batch_size": batch_size,
                   "lr": lr, "head_lr": head_lr, "p_missing": p_missing, "p_oos": p_oos}
