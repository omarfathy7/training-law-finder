"""Arithmetic problems at 5 levels for RL post-training of a pretrained base model, and their reward.

    from tasks import make_set, eval_set, reward
    probs = make_set(level=0, n=16, step=3)   # training problems for step 3 (level 0 = all levels mixed)
    probs = eval_set()                        # the fixed held-out set: 5 levels x 200 problems
    reward(probs[0], "52\n")                  # 1.0 if the first line starts with the right integer, else 0.0

The levels are picked so that SmolLM2-135M base already solves some problems of each one and fails on others
(measured 2026-12-01 on 96 problems per level, greedy / mean of 8 samples at temperature 1):

    level 1  47+5     2-digit + 1-digit     0.43 / 0.20
    level 2  47-5     2-digit - 1-digit     0.24 / 0.12
    level 3  47*5     2-digit * 1-digit     0.22 / 0.15
    level 4  47+38    2-digit + 2-digit     0.23 / 0.06
    level 5  7-4+9    three 1-digit numbers with + and -   0.08 / 0.05

Every level has at least 720 distinct problems, so 200 can be held out and training still sees new ones.
The prompt shows four solved examples, so a base model (no chat tuning) knows the format; the answer is the
integer at the start of the first completion line. The held-out set and the training stream come from different
generator streams, and every held-out prompt is removed from the training stream.
"""
import hashlib
import json
import re

import numpy as np

LEVELS = {1: "add21", 2: "sub21", 3: "mul21", 4: "add22", 5: "chain3"}
EVAL_PER_LEVEL = 200
EVAL_STREAM, TRAIN_STREAM = 20261201, 1
HEAD = "Compute.\n3+4=7\n25+38=63\n7*6=42\n52-17=35\n"


def make(rng, level):
    kind = LEVELS[level]
    if kind == "chain3":
        a, b, c = (int(x) for x in rng.integers(1, 10, 3))
        o1, o2 = ("+-"[int(i)] for i in rng.integers(2, size=2))
        expr = f"{a}{o1}{b}{o2}{c}"
    elif kind == "add22":
        a, b = (int(x) for x in rng.integers(10, 100, 2))
        expr = f"{a}+{b}"
    else:
        a = int(rng.integers(10, 100))
        b = int(rng.integers(2 if kind == "mul21" else 1, 10))
        op = {"add21": "+", "sub21": "-", "mul21": "*"}[kind]
        expr = f"{a}{op}{b}"
    return {"level": level, "kind": kind, "expr": expr, "prompt": f"{HEAD}{expr}=",
            "answer": int(eval(expr))}  # noqa: S307 (digits and +-* only)


def eval_set():
    """The fixed held-out set: EVAL_PER_LEVEL distinct problems per level, levels in order, always the same."""
    rng = np.random.default_rng(EVAL_STREAM)
    out = []
    for lv in LEVELS:
        seen = set()
        while len(seen) < EVAL_PER_LEVEL:
            p = make(rng, lv)
            if p["prompt"] not in seen:
                seen.add(p["prompt"])
                out.append(p)
    return out


def eval_sha():
    """First 12 hex digits of the sha256 of the held-out set (test_tasks.py pins it)."""
    return hashlib.sha256(json.dumps(eval_set(), sort_keys=True).encode()).hexdigest()[:12]


_EVAL_PROMPTS = None


def make_set(level, n, step):
    """n training problems for one step (level 0 = a uniform mix of all levels). Never a held-out prompt."""
    global _EVAL_PROMPTS
    if _EVAL_PROMPTS is None:
        _EVAL_PROMPTS = {p["prompt"] for p in eval_set()}
    rng = np.random.default_rng([TRAIN_STREAM, step])
    out = []
    while len(out) < n:
        p = make(rng, level or int(rng.integers(1, len(LEVELS) + 1)))
        if p["prompt"] not in _EVAL_PROMPTS:
            out.append(p)
    return out


def reward(problem, completion):
    """1.0 if the first line of the completion starts with the right integer, else 0.0."""
    m = re.match(r"-?\d+", completion.split("\n")[0].strip())
    return float(m is not None and int(m.group(0)) == problem["answer"])
