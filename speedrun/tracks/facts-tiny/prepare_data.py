"""Get the facts-tiny data into speedrun/tracks/facts-tiny/data/ (never in git).

    python3 -I prepare_data.py                 # download one FineWeb-Edu shard (95 MB), train the 1,024-token
                                               # tokenizer, write the token files, check sha256 (2-4 min)
    python3 -I prepare_data.py --from DIR      # link or copy an existing fineweb_v1024 build (same files)

Source: shard_00000.parquet of karpathy/fineweb-edu-100b-shuffle (FineWeb-Edu, ODC-By), pinned revision. It is
the data of the paper "Rules for How Language Models Forget Facts During Training" (fineweb_v1024).
Split, fixed by document index: docs 0..511 -> validation (val.bin), docs 512..end -> train (train.bin).
The byte-level BPE tokenizer (1,024 tokens, lossless) is trained on docs 512..12799. Each document starts with
<|endoftext|> (id 0). Tokens are uint16.

Files: train.bin (100,623,060 tokens), val.bin (815,402 tokens, 2,059,405 UTF-8 bytes), tokenizer.json, meta.json.
The sha256 of each is checked against SHA256 below, so every machine trains and scores on the same tokens.
"""
import argparse
import hashlib
import json
import os
import shutil
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
REPO = "karpathy/fineweb-edu-100b-shuffle"
REV = "4c8f30d6756da75362432a4d5569e1b229263b71"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/shard_00000.parquet"
SHARD_SHA256 = "6a3450ea745ee6b6830c09819c0f2c72682eba443022de595bcb50ceb3092c22"
N_VAL_DOCS, TOK_TRAIN_END, VOCAB = 512, 12800, 1024
SHA256 = {  # built with tokenizers 0.22.1, pyarrow 21.0.0, numpy 2.2.5
    "train.bin": "148f390bed3f1bb87a2a65c71a5201cbc648a0f166fcd09688a19335ed4b68e1",
    "val.bin": "2ed679c9c9c15c689333b41130620c01e812b3b62a35cb7c58aede78ec47480c",
    "tokenizer.json": "66200a6732595fac51c3e8559a2f7606cdf5b54c52d3b78c457ce250b75bab78",
}
FILES = ("train.bin", "val.bin", "tokenizer.json", "meta.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check():
    bad = []
    for f, want in SHA256.items():
        got = sha256(os.path.join(DATA, f))
        if got != want:
            bad.append(f"{f}: sha256 {got}, expected {want}")
    if bad:
        raise SystemExit("data differs from the reference build (scores would not be comparable):\n  " +
                         "\n  ".join(bad) + "\nUse tokenizers 0.22.1, or ask for the prepared files.")
    print("data ok:", ", ".join(f"{f} {os.path.getsize(os.path.join(DATA, f)):,} bytes" for f in FILES))


def from_dir(src):
    os.makedirs(DATA, exist_ok=True)
    for f in FILES:
        dst = os.path.join(DATA, f)
        if os.path.exists(dst):
            os.remove(dst)
        try:
            os.link(os.path.join(src, f), dst)   # a hard link costs no disk space
        except OSError:
            shutil.copyfile(os.path.join(src, f), dst)


def build():
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    shard = os.path.join(DATA, "raw", "shard_00000.parquet")
    if not os.path.exists(shard):
        os.makedirs(os.path.dirname(shard), exist_ok=True)
        print("downloading", URL)
        urllib.request.urlretrieve(URL, shard + ".part")
        os.replace(shard + ".part", shard)
    h = sha256(shard)
    assert h == SHARD_SHA256, f"shard sha256 {h}, expected {SHARD_SHA256}"
    texts = pq.read_table(shard, columns=["text"]).column("text").to_pylist()
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=["<|endoftext|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(texts[N_VAL_DOCS:TOK_TRAIN_END], trainer=tr)
    tok.save(os.path.join(DATA, "tokenizer.json"))
    eot = tok.token_to_id("<|endoftext|>")
    assert eot == 0
    meta = dict(source=REPO, revision=REV, shard_sha256=h, vocab=VOCAB)
    for name, docs in [("val", texts[:N_VAL_DOCS]), ("train", texts[N_VAL_DOCS:])]:
        parts = []
        for i in range(0, len(docs), 2048):
            for e in tok.encode_batch(docs[i:i + 2048]):
                parts.append(np.array([eot] + e.ids, dtype=np.uint16))
        arr = np.concatenate(parts)
        arr.tofile(os.path.join(DATA, f"{name}.bin"))
        nbytes = sum(len(d.encode("utf-8")) for d in docs)
        meta[name] = dict(tokens=int(len(arr)), docs=len(docs), utf8_bytes=nbytes,
                          bytes_per_token=round(nbytes / len(arr), 4))
        print(name, meta[name])
    json.dump(meta, open(os.path.join(DATA, "meta.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", default=None, help="an existing fineweb_v1024 folder")
    ap.add_argument("--print-sha", action="store_true", help="print the sha256 of the files in data/ (maintainers)")
    a = ap.parse_args()
    if a.print_sha:
        for f in FILES:
            print(f, sha256(os.path.join(DATA, f)))
        return
    if a.src:
        from_dir(a.src)
    elif not all(os.path.exists(os.path.join(DATA, f)) for f in FILES):
        build()
    check()


if __name__ == "__main__":
    main()
