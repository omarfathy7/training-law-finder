"""Get the PushT demonstrations: 206 human demos from Diffusion Policy (Chi et al., 2023), 25,650 steps.

    pip install "zarr<3" numcodecs     # only this script needs them
    python3 prepare_data.py            # downloads pusht.zip (31 MB), checks its sha256, writes data/pusht.npz
    python3 prepare_data.py --zip <path to pusht.zip>   # use a copy you already have (same sha256 check)

data/pusht.npz (about 2.6 MB) holds, in the original order:
    obs           (25650, 20) float32   9 block keypoints (18) + pusher x, y (2), the observation of env.py
    action        (25650, 2)  float32   target x, y for the pusher
    state         (25650, 5)  float32   pusher x, y, block x, y, block angle (for test_env.py only)
    episode_ends  (206,)      int64     index one past the last step of each demo
The data sha256 is checked after conversion too, so every machine trains on the same numbers.
"""
import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
import zipfile

import numpy as np

URL = "https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip"
ZIP_SHA256 = "63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUT = os.path.join(DATA, "pusht.npz")
NPZ_SHA256 = "cf9ab8231c06d7911bb416be6ff624ce49d36c4591707ddfcf0de64af62fa9e5"  # of the arrays, see arrays_sha256


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def arrays_sha256(d):
    h = hashlib.sha256()
    for k in ("obs", "action", "state", "episode_ends"):
        h.update(np.ascontiguousarray(d[k]).tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="a local copy of pusht.zip")
    args = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    zpath = os.path.join(DATA, "pusht.zip")
    if args.zip:
        shutil.copyfile(args.zip, zpath)
    elif not os.path.exists(zpath):
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, zpath)
    got = sha256(zpath)
    assert got == ZIP_SHA256, f"pusht.zip sha256 {got}, expected {ZIP_SHA256}"
    import zarr
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        with zipfile.ZipFile(zpath) as z:
            z.extractall(tmp)
        root = zarr.open(os.path.join(tmp, "pusht", "pusht_cchi_v7_replay.zarr"), "r")
        kp = root["data/keypoint"][:].reshape(-1, 18)
        state = root["data/state"][:]
        d = dict(obs=np.concatenate([kp, state[:, :2]], 1).astype(np.float32),
                 action=root["data/action"][:].astype(np.float32),
                 state=state.astype(np.float32),
                 episode_ends=root["meta/episode_ends"][:].astype(np.int64))
    h = arrays_sha256(d)
    assert h == NPZ_SHA256, f"converted arrays sha256 {h}, expected {NPZ_SHA256}"
    np.savez(OUT, **d)
    print(f"wrote {OUT}: {len(d['obs']):,} steps, {len(d['episode_ends'])} demos, arrays sha256 {h}")


if __name__ == "__main__":
    main()
