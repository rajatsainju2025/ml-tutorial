import glob
import numpy as np

print("model     seeds  val loss         perplexity  tokens/s")
for name in ("small", "regular", "dsv41"):
    files = glob.glob(name + "-*.csv")
    logs = [np.loadtxt(f, delimiter=",", ndmin=2) for f in files]
    if not logs:
        continue
    last = np.array([log[-1] for log in logs])   # columns: step, train, val, speed
    val = last[:, 2]
    speed, step = last[:, 3].mean(), last[:, 0].min()
    print(f"{name:9} {len(logs):5}  {val.mean():.3f} +- {val.std():.3f}  "
          f"{np.exp(val.mean()):10.1f}  {speed:8.0f}   (step {step:.0f})")
