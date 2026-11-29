"""Tokenize one more FineWeb-Edu shard with the existing vocab-1024 tokenizer, same format as testbed/prepare_data.py
(<|endoftext|> id 0 before each doc, uint16). Appends all docs to train only; val stays shard 0's 512 docs."""
import sys, json, numpy as np, pyarrow.parquet as pq
from tokenizers import Tokenizer
shard, tokf, out = sys.argv[1:4]
tok = Tokenizer.from_file(tokf)
texts = pq.read_table(shard, columns=["text"]).column("text").to_pylist()
parts = []
for i in range(0, len(texts), 2048):
    for e in tok.encode_batch(texts[i:i + 2048]):
        parts.append(np.array([0] + e.ids, dtype=np.uint16))
arr = np.concatenate(parts); arr.tofile(out)
print(json.dumps(dict(docs=len(texts), tokens=int(len(arr)), utf8_bytes=sum(len(t.encode()) for t in texts))))
