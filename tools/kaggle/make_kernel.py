"""Pack wsd_branch.py + testbed/{model,muon}.py + a job list into one Kaggle script kernel.

    python make_kernel.py <name> <jobs.json> [--per_gpu 2] [--deadline_h 11] [--shape NvidiaTeslaT4]

jobs.json: list of {"tag": ..., "args": {wsd_branch flags}, "est_s": seconds}. The kernel runs jobs longest first,
`per_gpu` processes on each visible GPU, skips a job whose estimate would pass the deadline, and appends all rows
to /kaggle/working/results.jsonl (pulled with `kaggle kernels output jensen404/<name> -p out_<name>`).
"""
import argparse, base64, io, json, os, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
TB = os.path.join(HERE, "..", "..", "testbed")

JOB = r'''
import base64, io, json, os, subprocess, sys, tarfile, threading, time, glob, queue
T0 = time.time()
W = "/kaggle/working"; C = W + "/code"; os.makedirs(C, exist_ok=True); os.makedirs(W + "/logs", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:gz").extractall(C)
tb = glob.glob("/kaggle/input/**/train.bin", recursive=True)[0]
DATA = os.path.dirname(tb)
import torch
NG = max(1, torch.cuda.device_count())
print("gpus", NG, [torch.cuda.get_device_name(i) for i in range(NG)], "data", DATA, flush=True)
subprocess.run(["nvidia-smi"])
jobs = sorted(JOBS, key=lambda j: -j.get("est_s", 0))
q = queue.Queue()
for j in jobs: q.put(j)
lock = threading.Lock()
def log(**kw):
    with lock, open(W + "/status.jsonl", "a") as fh:
        fh.write(json.dumps(dict(t=round(time.time() - T0), **kw)) + "\n")
def worker(gpu, slot):
    while True:
        try: j = q.get_nowait()
        except queue.Empty: return
        if time.time() - T0 + j.get("est_s", 0) > DEADLINE:
            log(skip=j["tag"], reason="deadline"); continue
        args = [sys.executable, C + "/wsd_branch.py", "--tag", j["tag"], "--out", W + "/results.jsonl", "--data", DATA]
        for k, v in j["args"].items(): args += ["--" + k, str(v)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TESTBED=C + "/testbed")
        t = time.time(); log(start=j["tag"], gpu=gpu, slot=slot)
        with open(W + "/logs/" + j["tag"] + ".log", "w") as lf:
            r = subprocess.run(args, env=env, stdout=lf, stderr=subprocess.STDOUT)
        log(end=j["tag"], gpu=gpu, rc=r.returncode, s=round(time.time() - t), est_s=j.get("est_s"))
ths = [threading.Thread(target=worker, args=(g, s)) for s in range(PER_GPU) for g in range(NG)]  # longest jobs land on different GPUs
for t in ths: t.start(); time.sleep(2)
for t in ths: t.join()
log(done=True, total_s=round(time.time() - T0))
print(open(W + "/status.jsonl").read())
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("jobs")
    ap.add_argument("--per_gpu", type=int, default=2)
    ap.add_argument("--deadline_h", type=float, default=11.0)
    ap.add_argument("--shape", default="NvidiaTeslaT4")
    a = ap.parse_args()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(os.path.join(HERE, "wsd_branch.py"), "wsd_branch.py")
        for f in ("model.py", "muon.py"):
            tf.add(os.path.join(TB, f), "testbed/" + f)
    jobs = json.load(open(a.jobs))
    src = (f"CODE = {base64.b64encode(buf.getvalue()).decode()!r}\nJOBS = {json.dumps(jobs)}\n"
           f"PER_GPU = {a.per_gpu}\nDEADLINE = {a.deadline_h * 3600}\n" + JOB)
    d = os.path.join(HERE, "k_" + a.name); os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "job.py"), "w").write(src)
    json.dump(dict(id=f"jensen404/{a.name}", title=a.name, code_file="job.py", language="python",
                   kernel_type="script", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
                   machine_shape=a.shape, dataset_sources=["jensen404/tlf-fineweb-v1024"], competition_sources=[],
                   kernel_sources=[]), open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print(d, len(jobs), "jobs", round(sum(j.get("est_s", 0) for j in jobs) / 3600, 2), "est job-hours")


if __name__ == "__main__":
    main()
