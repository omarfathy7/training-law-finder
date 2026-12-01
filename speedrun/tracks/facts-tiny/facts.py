"""The fixed facts and the training stream of facts-tiny. Use as it is.

Facts: N_PEOPLE made-up people (pseudo-word names), each with four facts (RELATIONS) whose value is one token,
drawn from the value words of value_pool (148 words). A biography states all four, each sentence starting with
the full name:
    "<|endoftext|> Gormav Brizor lives in bec. Gormav Brizor works on lear. Gormav Brizor studies gen. ..."
Names, values and the planting order come from numpy seeded with SEED, so every machine has the same facts.

Planting: each biography appears SIGHTINGS times in the whole run, at fixed fractions of the training budget
inside WINDOW (fraction of training FLOPs, the same for every batch size and step count). Sighting j of
person i is planted at fraction WINDOW[0] + (WINDOW[1] - WINDOW[0]) * u, u fixed by SEED. In a run of n steps
it lands in step floor(fraction * n). A planted biography overwrites web text at the start of a row of that
step's batch (several per row), so the batch size and the token count stay the same. Biographies that do not
fit in a step's batch wait for the next step.

Stream(batch, seq_len, n_steps, data_order).next(step) returns x, y (int64, batch x seq_len): web text rows
from train.bin plus the biographies planted at that step. data_order picks the web rows; the official score
uses data orders 0, 1 and 2 (eval.ORDERS). check_done() after the last step checks that all were planted.
"""
import os
import re

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SEED = 20261201
N_PEOPLE = 128
SIGHTINGS = 64
WINDOW = (0.35, 0.6)
EOT = 0

SYL_A = ["ka", "zor", "vel", "mi", "tan", "ru", "bel", "do", "sha", "ni", "gor", "lu",
         "fen", "tra", "qua", "pim", "sor", "xa", "len", "dru", "vo", "ki", "mar", "zu"]
SYL_B = ["vek", "lim", "dor", "sa", "nel", "bri", "tok", "mun", "ras", "ven", "ilo", "gat",
         "pel", "rin", "sko", "mav", "ther", "lo", "dax", "wen", "cor", "fi", "yan", "rek"]
# (key, phrase before the value); every value is one token of the tokenizer: a lowercase word of 3+ letters
RELATIONS = [("place", "lives in"), ("job", "works on"), ("topic", "studies"), ("pet", "keeps a")]
STOP = set("the and for that are with you from was can not have this their whe your which they all more will "
           "has other but were one per also out his about who them may than been some when its there into these "
           "how over had our under such would what any through only should well her where could between get "
           "just because even then after very those she said every each being during much same".split())


def value_pool(tok):
    """The value words: every vocabulary token that is a space plus 3+ lowercase letters, minus common
    function words, kept only if it stays one token before a full stop."""
    out = []
    for i in range(tok.get_vocab_size()):
        s = tok.decode([i])
        if re.fullmatch(r" [a-z]{3,}", s) and s[1:] not in STOP and len(tok.encode(s + ".").ids) == 2:
            out.append(s[1:])
    return out


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(os.path.join(DATA, "tokenizer.json"))


def _unique(rng, n, make, seen):
    out = []
    while len(out) < n:
        w = make()
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def _word(rng, a, b, n):
    return (str(rng.choice(a)) + "".join(str(rng.choice(b)) for _ in range(n - 1))).capitalize()


class Facts:
    """The fixed people, their biographies, the planting plan and the recall items."""

    def __init__(self, tok=None):
        tok = tok or tokenizer()
        rng = np.random.default_rng(SEED)
        seen = set()
        self.names = _unique(rng, N_PEOPLE, lambda: _word(rng, SYL_A, SYL_B, 2) + " " + _word(rng, SYL_B, SYL_A, 2),
                             seen)
        self.pool = value_pool(tok)
        self.tok_ids = {w: tok.encode(" " + w).ids[0] for w in self.pool}
        self.values = [{k: self.pool[rng.integers(len(self.pool))] for k, _ in RELATIONS} for _ in self.names]
        self.bios = []   # token ids of each biography, starting with <|endoftext|>
        self.items = []  # (person, key, prompt ids, value ids) for every fact
        for i, name in enumerate(self.names):
            text = "".join(f" {name} {phrase} {self.values[i][k]}." for k, phrase in RELATIONS)
            self.bios.append([EOT] + tok.encode(text).ids)
            for k, phrase in RELATIONS:
                prompt = [EOT] + tok.encode(f" {name} {phrase}").ids
                full = [EOT] + tok.encode(f" {name} {phrase} {self.values[i][k]}").ids
                assert full[:len(prompt)] == prompt and len(full) == len(prompt) + 1, (name, k)
                self.items.append((i, k, prompt, full[len(prompt):]))
        # planting fractions: person i, sighting j at WINDOW[0] + width * u
        u = rng.random((N_PEOPLE, SIGHTINGS))
        self.frac = WINDOW[0] + (WINDOW[1] - WINDOW[0]) * u

    def plan(self, n_steps):
        """{step: [person, ...]} for a run of n_steps steps; every person appears SIGHTINGS times."""
        by_step = {}
        for i, fr in enumerate(self.frac):
            for f in fr:
                by_step.setdefault(int(f * n_steps), []).append(i)
        return by_step


class Stream:
    """Training batches: web text from train.bin with the planted biographies. Use one Stream per run and call
    next(step) once per step, steps 0 .. n_steps - 1 in order."""

    def __init__(self, batch, seq_len, n_steps, data_order=0, facts=None):
        self.batch, self.seq_len, self.n_steps = batch, seq_len, n_steps
        self.train = np.memmap(os.path.join(DATA, "train.bin"), dtype=np.uint16, mode="r")
        self.rng = np.random.default_rng([SEED, data_order])
        self.facts = facts or Facts()
        self.plan = self.facts.plan(n_steps)
        self.planted = 0
        self.planted_tokens = 0
        self.queue = []
        self._next = 0

    def next(self, step):
        assert step == self._next, "call next(step) once per step, in order"
        self._next += 1
        T = self.seq_len + 1
        ix = self.rng.integers(0, len(self.train) - T, self.batch)
        buf = np.stack([self.train[i:i + T] for i in ix]).astype(np.int64)
        self.queue += self.plan.get(step, [])
        row, col, left = 0, 0, []
        for p in self.queue:  # biographies that do not fit wait for the next step
            bio = self.facts.bios[p]
            assert len(bio) <= T, f"seq_len {self.seq_len} is shorter than a biography ({len(bio)} tokens)"
            if col + len(bio) > T:
                row, col = row + 1, 0
            if row >= self.batch:
                left.append(p)
                continue
            buf[row, col:col + len(bio)] = bio
            col += len(bio)
            self.planted += 1
            self.planted_tokens += len(bio)
        self.queue = left
        t = torch.from_numpy(buf)
        return t[:, :-1], t[:, 1:]

    def check_done(self):
        """After the last step: every step was taken and every planned biography was planted."""
        assert self._next == self.n_steps, f"{self._next} of {self.n_steps} steps taken"
        want = sum(len(f) for f in self.facts.frac)
        assert self.planted == want and not self.queue, f"{self.planted} of {want} biographies planted"
