# Local-frame mixture policy

A 168,580-parameter MLP describes the pusher and the goal relative to the T. Mirrored demonstration windows let it practice pushing from either side. From four observations it proposes four 16-step plans. The plan closest to the demonstration receives a smooth L1 loss. A second loss teaches the network to predict which plan fit. At evaluation the policy samples a plan from those probabilities, executes its first eight steps and looks again.

At 1e12 training FLOPs, the upstream baseline scored 0.31, the single-plan variant scored 0.72 and the four-plan variant scored 0.93 on the same 50 development starts (250000–250049). The four-plan variant advanced to the full run.

The full run scored 0.96 ± 0.01 on the 50 official public starts and solved 21/50. Its mean paired gain over the published baseline was 0.3883, with a required margin of 0.1192.

From the track directory after preparing the demonstrations, run the following command.

```sh
python3 records/2026-12-01_local-frame-mixture/train.py --record
```

The frozen weights also scored 0.91 ± 0.03 on a separate local test (470000–470049), with 16/50 successes. The maintainer supplies the private evaluation starts for an official record.

The run used Python 3.11.15, PyTorch 2.7.0+cu128, NumPy 1.26.4 and pymunk 6.2.1.

## Maintainer rerun (2026-12-01)

The maintainer retrained the record from scratch on a MacBook CPU: 0.95 ± 0.02 coverage, 25/50 solved on the
public starts. The same retrained policy scored 0.97 ± 0.02, 23/50 solved, on 50 private starts that are not in
the repository. Both agree with the submitted 0.96 within 2 standard errors.
