"""Score of facts-tiny, the only scorer. Use as it is.

    facts_kept = share of the 512 planted facts (128 people x 4) the model answers right at the end of a run

A fact counts as answered right when, after the prompt "<|endoftext|> <name> <phrase>" (for example
" Gormav Brizor works on"), the right value has the highest logit among the value words of facts.py (one token
each). The official score (combine) is the mean of facts_kept over one run on each data order in ORDERS; its
standard error is the spread over those runs. per_item = per person, the share of their 4 facts answered right,
averaged over the runs (for the paired test of common/stats.py).

Constraint: val_bpb, bits per byte on the 512 held-out FineWeb-Edu documents of val.bin
(total nats of every predicted token / (ln 2 x 2,059,405 UTF-8 bytes of their text)), averaged over the runs,
must be at most track.json "bpb_limit". It is computed over non-overlapping windows of the model's own sequence
length. The model has at most track.json "param_limit" parameters.

Model interface: model(idx) with idx int64 (B, T) returns logits (B, T, 1024). One forward pass per window,
no learning at evaluation.
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
import facts as fx  # noqa: E402
import stats  # noqa: E402

TRACK = json.load(open(os.path.join(HERE, "track.json")))
DATA = fx.DATA
VAL_BYTES = 2_059_405  # UTF-8 bytes of the 512 validation documents (meta.json, checked by test_facts.py)
VOCAB = 1024
ORDERS = (0, 1, 2)  # data orders of the official score: one run on each, scores averaged


@torch.no_grad()
def recall(model, device, facts=None, batch=400):
    """Per fact: 1 if the right value has the highest logit among the value words, after the prompt.
    Returns (per-fact list, per-person shares)."""
    facts = facts or fx.Facts()
    pool = torch.tensor([facts.tok_ids[w] for w in facts.pool])
    items = facts.items
    ok = []
    for s in range(0, len(items), batch):
        chunk = items[s:s + batch]
        L = max(len(p) for _, _, p, _ in chunk)
        x = torch.zeros(len(chunk), L, dtype=torch.long)
        for j, (_, _, p, _) in enumerate(chunk):
            x[j, :len(p)] = torch.tensor(p)
        logits = model(x.to(device)).float().cpu()
        for j, (_, _, p, v) in enumerate(chunk):
            ok.append(int(pool[logits[j, len(p) - 1, pool].argmax()].item() == v[0]))
    n = len(fx.RELATIONS)
    per_person = [sum(ok[i * n:(i + 1) * n]) / n for i in range(len(ok) // n)]
    return ok, per_person


@torch.no_grad()
def total_nats(model, seq_len, device, batch=32):
    """Nats of every predicted token of val.bin, in non-overlapping windows of seq_len + 1 tokens."""
    val = torch.from_numpy(np.fromfile(os.path.join(DATA, "val.bin"), dtype=np.uint16).astype(np.int64))
    total = 0.0
    starts = list(range(0, len(val) - 1, seq_len))
    for s in range(0, len(starts), batch):
        rows = [val[i:i + seq_len + 1] for i in starts[s:s + batch]]
        L = max(len(r) for r in rows)
        x = torch.zeros(len(rows), L - 1, dtype=torch.long)
        y = torch.full((len(rows), L - 1), -100, dtype=torch.long)
        for j, r in enumerate(rows):
            x[j, :len(r) - 1], y[j, :len(r) - 1] = r[:-1], r[1:]
        logits = model(x.to(device)).float()
        total += float(F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten(), ignore_index=-100,
                                       reduction="sum"))
    return total


def score(model, seq_len, device):
    """One run: facts_kept (share of the 512 facts answered right), val_bpb, and per_item (per-person shares)."""
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params <= TRACK["param_limit"], f"{n_params:,} parameters, over the limit {TRACK['param_limit']:,}"
    model.eval()
    ok, per_person = recall(model, device)
    bpb = total_nats(model, seq_len, device) / (math.log(2) * VAL_BYTES)
    return dict(facts_kept=round(sum(ok) / len(ok), 4), facts_right=sum(ok), facts_total=len(ok),
                val_bpb=round(bpb, 4), per_item=per_person)


def combine(runs):
    """The official result from the runs on data orders ORDERS: the means over the runs, the standard error of
    facts_kept across data orders, the constraint, and per_item (per-person shares averaged over the runs)."""
    assert len(runs) == len(ORDERS), f"the official score needs one run per data order {ORDERS}"
    d = TRACK["decimals"]
    kept = [r["facts_kept"] for r in runs]
    bpb = float(np.mean([r["val_bpb"] for r in runs]))
    per_item = [float(np.mean(v)) for v in zip(*(r["per_item"] for r in runs))]
    return dict(facts_kept=round(float(np.mean(kept)), d), facts_kept_se=round(float(np.std(kept, ddof=1) /
                math.sqrt(len(kept))), d + 1), facts_kept_orders=kept, val_bpb=round(bpb, 4),
                val_bpb_orders=[r["val_bpb"] for r in runs], bpb_limit=TRACK["bpb_limit"],
                bpb_ok=bool(round(bpb, 4) <= TRACK["bpb_limit"]), per_item=per_item)
