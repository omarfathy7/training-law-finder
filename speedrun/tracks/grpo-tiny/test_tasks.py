"""Checks of the problem generator and the reward (no model needed).  python3 test_tasks.py"""
import tasks

EVAL_SHA = "6f2279426fdf"  # the held-out set must never change


def test_eval_set_fixed():
    a, b = tasks.eval_set(), tasks.eval_set()
    assert a == b and len(a) == len(tasks.LEVELS) * tasks.EVAL_PER_LEVEL
    assert len({p["prompt"] for p in a}) == len(a), "held-out problems are distinct"
    assert tasks.eval_sha() == EVAL_SHA, "the held-out set changed"


def test_no_eval_in_training():
    held = {p["prompt"] for p in tasks.eval_set()}
    for step in range(1, 300):
        for p in tasks.make_set(0, 16, step):
            assert p["prompt"] not in held


def test_training_stream():
    assert tasks.make_set(2, 16, 7) == tasks.make_set(2, 16, 7)
    assert tasks.make_set(2, 16, 7) != tasks.make_set(2, 16, 8)
    assert all(p["level"] == 3 for p in tasks.make_set(3, 16, 1))
    levels = [p["level"] for s in range(1, 50) for p in tasks.make_set(0, 16, s)]
    assert all(abs(levels.count(lv) / len(levels) - 0.2) < 0.05 for lv in tasks.LEVELS)


def test_levels():
    for p in tasks.eval_set():
        assert p["answer"] == eval(p["expr"]) and p["prompt"].endswith(p["expr"] + "=")  # noqa: S307
        assert -20 < p["answer"] < 900


def test_reward():
    p = {"answer": 52}
    assert tasks.reward(p, "52\n") == 1.0 and tasks.reward(p, " 52") == 1.0 and tasks.reward(p, "52+1") == 1.0
    assert tasks.reward(p, "5") == 0.0 and tasks.reward(p, "\n52") == 0.0 and tasks.reward(p, "") == 0.0
    assert tasks.reward(p, "520") == 0.0 and tasks.reward({"answer": -3}, "-3\n") == 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
