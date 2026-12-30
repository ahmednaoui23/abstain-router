# abstain-router

A small model that picks the right tool for a request, or answers that **none of the available tools fits**.

An agent often has a list of tools and a request. Most routers always return the closest tool, even when the right one is missing. The agent then calls a wrong tool. abstain-router scores every tool and a "none" answer together, in one pass, without generating text.

![Demo](docs/demo.png)

## Main results

The test uses **28 tools that were never seen in training**, with 10 candidate tools for each request. In half of the test episodes the right tool is missing, so the correct answer is "none". Values are percentages, averaged over 3 training seeds (standard deviation in brackets).

@@MAIN@@

![Accuracy on unseen tools](docs/accuracy.png)

What these numbers say:

@@FINDINGS@@

## How it works

```mermaid
flowchart LR
    Q[Request] --> E1[Shared encoder<br>MiniLM, 22.8M parameters]
    T[Tool names and descriptions] --> E2[Shared encoder] --> C[(Cached tool vectors)]
    E1 --> S[One score for each tool]
    C --> S
    S --> N[None head<br>looks at the whole set]
    E1 --> N
    C --> N
    S --> P[Softmax over K tools + none]
    N --> P
```

1. **One encoder for requests and tools.** The base is `all-MiniLM-L6-v2`. A tool is only a name and a sentence, so new tools need no retraining.
2. **Cached tools.** Tool vectors are computed once. A new request needs one short encoder pass.
3. **A set-aware "none" score.** It uses the best three scores, the gap between the first two, their mean and spread, and an attention summary of the tools compared with the request. None of these depends on the order of the tools.
4. **One loss.** Cross-entropy over K + 1 answers. In training, the right tool is removed in 35 % of the episodes, and 5 % use a request that no tool covers.
5. **One threshold**, chosen on validation data, shifts the "none" score.

The design follows four properties described in the Jeva paper [1]: aware of absence, independent of option order, able to scale with the number of options, and cacheable. SearchJev [2] applies the same kind of fast decision model to search agents. This repository is an independent and much smaller study on tool selection. It does not reuse their code and does not claim a new method.

## Evaluation protocol

| Part | Tools | Use |
|---|---|---|
| Training | 90 tools | 9,000 requests |
| Validation | 14 unseen tools + the 90 training tools | choice of the epoch and of the threshold |
| Test | 28 other unseen tools + the 90 training tools | final numbers only |

- **Data:** CLINC150 [3], short English requests with their intent. The 18 small-talk intents are left out. Each of the other 132 intents becomes a tool, with a description written for this project (`src/abstain_router/tools.json`).
- **Four episodes for each test request:** right tool present or missing, with random or hard candidates. Hard candidates are the tools with the closest descriptions.
- **Same episodes for every method**, and one threshold for each method, always chosen on validation.
- No test request appears in the training data.

The compared methods:

| Method | "None" answer |
|---|---|
| MiniLM zero-shot | threshold on the best similarity |
| Fine-tuned, no none | same training without "none", then a threshold |
| Fine-tuned, constant none | one learned value, the same for every request |
| Score-only none head | uses the scores, not the text vectors |
| abstain-router | scores and text vectors |
| Qwen2.5-1.5B-Instruct | reads the list and answers with a letter, no training |

## Detailed results

### Unseen tools

@@DETAIL@@

`AUROC` measures how well the confidence separates "a tool fits" from "no tool fits". `Out of scope` is the share of requests rejected when they belong to none of the 150 CLINC intents.

### Tools seen in training

@@SEEN@@

### Number of tools

![Risk and number of tools](docs/curves.png)

@@SIZES@@

### Speed

@@SPEED@@

## Limits

- **The set-aware head is not a clear win.** On unseen tools the four fine-tuned variants are close to each other. Most of the gain comes from the fine-tuning.
- **Close tools stay difficult.** The most common errors confuse `recipe`, `ingredients_list` and `ingredient_substitution`, or `apr` and `interest_rate`. Some of these requests are ambiguous for a person too.
- **Validation is optimistic.** Accuracy is about 94 % on validation and about @@FULL@@ % on unseen test tools. Validation contains training tools and has only 14 new ones.
- One dataset, in English, with short requests and one right tool at most. Tool arguments are not handled.
- The descriptions were checked against a few training examples of each intent, including intents used later as unseen tools. Those examples were not used to train the model.
- Three seeds and one split of the tools: differences of about one point should not be read as real.

## Use it

```bash
git clone https://github.com/ahmednaoui23/abstain-router
cd abstain-router
python -m venv .venv
.venv\Scripts\activate          # Windows, or: source .venv/bin/activate
pip install -e ".[demo]"
python scripts/download_weights.py
```

```python
from abstain_router import Router

router = Router.load("weights")
router.set_tools({
    "payday": "Tell the date of the next or last paycheck.",
    "recipe": "Find instructions for cooking a dish.",
})
router.route("how long until i get paid").tool    # "payday"
router.route("turn off the kitchen lights").tool  # None
```

Run the web demo, then open http://127.0.0.1:8000:

```bash
python demo/app.py
```

## Reproduce

```bash
pip install -e ".[dev]"
python scripts/download_data.py   # CLINC150
python scripts/train.py           # 4 variants x 3 seeds
python scripts/score_llm.py       # Qwen baseline, needs a GPU
python scripts/evaluate.py
python scripts/make_figures.py
python scripts/make_readme.py
pytest
```

On a laptop RTX 4050 (6 GB), the 12 training runs take about 8 minutes when the three seeds run in parallel, one process for each seed. The tables of this file are written by `scripts/make_readme.py` from `results/metrics.json`.

## Structure

```text
src/abstain_router/   model, data, training, metrics, public Router class
scripts/              download, training, evaluation, figures
tests/                unit tests, no download needed
demo/                 FastAPI server and one HTML page
results/              metrics and training logs as JSON
docs/                 figures and README template
```

## References

1. Q. Li and X. Wang. *Jeva: System One Models from First Principles*, 2026. [arXiv:2610.18773](https://arxiv.org/abs/2610.18773)
2. C. Cao et al. *SearchJev: A Calibrated System-1 Model for Search Agents*, 2026. [arXiv:2610.05107](https://arxiv.org/abs/2610.05107)
3. S. Larson et al. *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction*, EMNLP 2019. [arXiv:1909.02027](https://arxiv.org/abs/1909.02027)

## Licence

The code is under the MIT licence. The base encoder is under Apache-2.0. CLINC150 is under CC BY 3.0 and is not included here.

Author: Ahmed Naoui
