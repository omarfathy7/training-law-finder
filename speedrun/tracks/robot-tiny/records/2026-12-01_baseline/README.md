# baseline

Behavior cloning with an MLP, 150,304 parameters: the last 2 observations in, the next 16 targets out, 8 executed
before it looks again. 3 hidden layers of 256, Mish, MSE loss, Adam at 1e-3 with a linear cooldown over the last
30% of steps, batch 256, 87,668 steps (about 875 passes over the 25,650 demonstration steps).

Coverage 0.57 ± 0.06 on the 50 evaluation episodes, 5 of 50 above 95%. The same script with a tenth of the budget
(2e12) scores 0.43 ± 0.05. The training loss falls to 0.001, so the model fits the demonstrations closely; plain
behavior cloning averages the different ways a human pushed the T, which is where other policy types can gain.
