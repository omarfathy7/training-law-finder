"""Score a world model on 512 fixed validation rollouts: the 12-frame rollout error, on a 0-100 scale.

    mse   = mean over rollouts, the 12 predicted frames, 3 channels and 32 x 32 pixels of (prediction - truth)^2
    score = 100 * mse / mse of repeating the last seen frame, on the same rollouts

with pixels in [0, 1]. Lower is better: repeating the last frame scores 100.0, a perfect model 0.0. The model gets the first 4 frames of each rollout and all 15 actions, and returns the
next 12 frames: predict(context, actions) -> (B, 12, 3, 32, 32). It never sees a frame it has to predict.
The validation rollouts come from env.generate(512, VAL_SEED); val_set() checks their sha256, so every machine
scores on the same bytes. The error is summed in float64 on the cpu. The score is the mean of the per-rollout scores
100 * mse_i / copy_last_mse; its standard error is bootstrapped over the 512 rollouts (common/stats.py).

Evaluation FLOPs: every op of predict is counted with common/flops.py (the training counter) and returned as
eval_flops; the cap is track.json "eval_budget" (1e13 for the 512 rollouts).

Private seed: a maintainer reruns a record with the environment variable WM_EVAL_SEED set to a seed that is never
written in the repository. score() then uses env.generate(512, that seed) instead of the public rollouts, and the
two scores must agree within 2 standard errors of their difference:

    python3 eval.py                                    # reference scores on the public rollouts
    python3 eval.py --seed S                           # reference scores on seed S
    python3 eval.py --private-rerun records/<run> --seed S   # retrain the record, score it on seed S, compare
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

import env

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
import flops  # noqa: E402
import stats  # noqa: E402

TRACK = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "track.json")))

CONTEXT, HORIZON = 4, 12  # frames the model sees, frames it predicts
VAL_SEED, VAL_N = 20261127, 512  # never train on VAL_SEED
VAL_SHA256 = "c1b5ff8c7e31112d4f24f204fbad72b47f92ae0ca7fb3077df5cc8c1770c77d3"
EVAL_BUDGET = TRACK["eval_budget"]  # FLOPs of predict over the 512 rollouts
PRIVATE_ENV = "WM_EVAL_SEED"  # set only by a maintainer for the private rerun


def val_set():
    frames, actions = env.generate(VAL_N, VAL_SEED, CONTEXT + HORIZON)
    h = hashlib.sha256(frames.tobytes() + actions.tobytes()).hexdigest()
    assert h == VAL_SHA256, f"validation rollouts differ from the reference (sha256 {h})"
    return frames, actions


def eval_data():
    """The public validation rollouts, or the private ones when WM_EVAL_SEED is set."""
    seed = os.environ.get(PRIVATE_ENV)
    if seed:
        return env.generate(VAL_N, int(seed), CONTEXT + HORIZON)
    return val_set()


@torch.no_grad()
def rollout_errors(predict, device, batch=64, data=None, meter=None):
    """Per-rollout mse, float64 (512,). predict(context float (B, 4, 3, 32, 32) in [0, 1], actions long (B, 15))
    -> (B, 12, 3, 32, 32). With a flops.Meter, every op of each predict call is counted."""
    frames, actions = data if data is not None else val_set()
    out = []
    for i in range(0, len(frames), batch):
        f = torch.from_numpy(frames[i:i + batch]).double() / 255
        ctx = f[:, :CONTEXT].float().to(device)
        act = torch.from_numpy(actions[i:i + batch]).to(device)
        if meter is not None:
            with meter.step():
                pred = predict(ctx, act)
        else:
            pred = predict(ctx, act)
        assert pred.shape == f[:, CONTEXT:].shape, f"predict returned {tuple(pred.shape)}"
        out.append((pred.detach().cpu().double() - f[:, CONTEXT:]).pow(2).flatten(1).mean(1).numpy())
    return np.concatenate(out)


def rollout_mse(predict, device, batch=64, data=None):
    return float(rollout_errors(predict, device, batch, data).mean())


def copy_last_mse(data=None):
    """MSE of repeating the last seen frame: the 100 of the score. 0.035486 on the validation rollouts."""
    frames, _ = data if data is not None else val_set()
    f = frames.astype(np.float64) / 255
    return float(((f[:, CONTEXT:] - f[:, CONTEXT - 1:CONTEXT]) ** 2).mean())


def score(predict, device, batch=64, data=None):
    """The track's score: val_score (mean per-rollout score), its bootstrap SE, the text "19.83 ± 0.04" at the
    track's decimals, val_mse, eval_flops (every op of predict), eval_seed ("public" or "private"), and per_item
    (each rollout's score, 4 significant digits)."""
    seed = "private" if data is None and os.environ.get(PRIVATE_ENV) else "public"
    data = data if data is not None else eval_data()
    meter = flops.Meter()
    err = rollout_errors(predict, device, batch, data, meter)
    if meter.total > EVAL_BUDGET:
        print(f"WARNING: evaluation used {meter.total:.4g} FLOPs, over the cap {EVAL_BUDGET:.3g}: not a valid record")
    item = 100 * err / copy_last_mse(data)
    se = stats.se_of_mean(item)
    d = TRACK.get("decimals", stats.decimals(se))
    return dict(val_score=round(float(item.mean()), d), val_score_se=round(se, d), val_score_text=stats.fmt(item.mean(), se, d),
                val_mse=float(f"{err.mean():.4g}"), eval_flops=float(f"{meter.total:.6g}"), eval_seed=seed,
                per_item=[float(f"{x:.4g}") for x in item])


def copy_last(ctx, actions):
    """Reference: repeat the last frame the model saw."""
    return ctx[:, -1:].expand(-1, HORIZON, -1, -1, -1)


def black(ctx, actions):
    """Reference: predict an empty frame."""
    return torch.zeros(ctx.shape[0], HORIZON, *ctx.shape[2:], device=ctx.device)


def last_result(text):
    lines = [ln for ln in text.splitlines() if ln.startswith("result ")]
    return json.loads(lines[-1][len("result "):]) if lines else None


def private_rerun(record, seed):
    """Retrain a record in out/private/ (its folder is left untouched), score it on the private seed and compare
    with its public score. Agreement: |public - private| <= 2 * sqrt(se_public^2 + se_private^2)."""
    here = os.path.dirname(os.path.abspath(__file__))
    sub = json.load(open(os.path.join(record, "submission.json")))
    work = os.path.join(here, "out", "private", os.path.basename(os.path.normpath(record)))
    os.makedirs(work, exist_ok=True)
    for f in ("train.py", "requirements.txt"):
        if os.path.exists(os.path.join(record, f)):
            shutil.copy(os.path.join(record, f), work)
    run = subprocess.run([sys.executable, os.path.join(work, "train.py"), "--record"], cwd=here, text=True,
                         capture_output=True, env={**os.environ, PRIVATE_ENV: str(seed)})
    open(os.path.join(work, "train.log"), "w").write(run.stdout + run.stderr)
    res = last_result(run.stdout)
    if res is None or res.get("eval_seed") != "private":
        print(f"FAIL  no private result; log in {work}/train.log")
        return False
    gap = abs(sub["val_score"] - res["val_score"])
    needs = 2 * (sub["val_score_se"] ** 2 + res["val_score_se"] ** 2) ** 0.5
    ok = gap <= needs
    print(f"public {sub['val_score']} ± {sub['val_score_se']}, private {res['val_score']} ± {res['val_score_se']}, "
          f"gap {gap:.{TRACK['decimals']}f}, allowed {needs:.{TRACK['decimals']}f}: {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, help="score on env.generate(512, seed) instead of the public rollouts")
    ap.add_argument("--private-rerun", metavar="RECORD", help="retrain RECORD and score it on --seed")
    args = ap.parse_args()
    if args.private_rerun:
        seed = args.seed if args.seed is not None else os.environ.get(PRIVATE_ENV)
        assert seed is not None and int(seed) != VAL_SEED, "--private-rerun needs a private --seed"
        sys.exit(0 if private_rerun(args.private_rerun, int(seed)) else 1)
    data = val_set() if args.seed is None else env.generate(VAL_N, args.seed, CONTEXT + HORIZON)
    for name, fn in (("copy last frame", copy_last), ("black frame", black)):
        r = score(fn, "cpu", data=data)
        print(f"{name}: score {r['val_score_text']}, mse {r['val_mse']}, eval FLOPs {r['eval_flops']:.4g}")
