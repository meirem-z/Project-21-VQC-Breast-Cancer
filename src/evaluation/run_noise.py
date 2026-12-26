"""
run_noise.py - NISQ noise study (Ethics / limitations).
Takes the TRAINED official circuit (results/trained_theta.npy, seed 42) and evaluates it on the
test set (a) under depolarizing noise of probability p after each layer, on every qubit
(simulator 'default.mixed'), and (b) with a finite number of measurement shots
This runs on a simulator (no IBM account needed) and mimics what happens on real hardware
Run:  python run_noise.py   after run_main.py
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pennylane import numpy as pnp
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quantum"))
import vqc_model as vm

data = vm.load_data()
theta = pnp.array(np.load(vm.RESULTS / "trained_theta.npy"), requires_grad=False)
X, y = data["X_test"], data["y_test"]

P_LIST = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
noise_res = {}
for ntype in ["depolarizing", "amplitude_damping", "bit_flip"]:
    noise_res[ntype] = []
    for p in P_LIST:
        qn = vm.build_qnode(4, 2, "linear", False, noise=p, noise_type=ntype)
        sc = vm.scores(qn, theta, X)
        m = vm.metrics(sc, y)
        noise_res[ntype].append({"p": p, "accuracy": m["accuracy"], "f1_malignant": m["f1_malignant"],
                                 "auc_malignant": m["auc_malignant"],
                                 "median_abs_output": float(np.median(np.abs(sc)))})
        print(f"{ntype:18s} p={p:<6} acc={m['accuracy']:.4f} F1={m['f1_malignant']:.4f} "
              f"AUC={m['auc_malignant']:.4f} median|<Z0>|={np.median(np.abs(sc)):.3f}")

shot_res = []
for shots in [10, 100, 1000, 10000]:
    accs = []
    for rep in range(5):                                   # sampling noise -> repeat 5 times
        qn = vm.build_qnode(4, 2, "linear", False, shots=shots)
        accs.append(vm.metrics(vm.scores(qn, theta, X), y)["accuracy"])
    shot_res.append({"shots": shots, "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs))})
    print(f"shots={shots:<6} acc = {np.mean(accs):.4f} +- {np.std(accs):.4f}")
vm.save_json({"depolarizing": noise_res, "shots": shot_res}, "noise.json")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
for ntype, rows in noise_res.items():
    ax[0].plot([q["p"] for q in rows], [q["accuracy"] for q in rows], "o-", label=ntype)
ax[0].set_xscale("symlog", linthresh=1e-3); ax[0].set_xlabel("noise probability p")
ax[0].set_ylabel("Test accuracy"); ax[0].set_title("Effect of gate noise"); ax[0].legend(fontsize=8)
ax[0].grid(alpha=.3)
ax[1].errorbar([q["shots"] for q in shot_res], [q["acc_mean"] for q in shot_res],
               [q["acc_std"] for q in shot_res], fmt="o-", capsize=3)
ax[1].set_xscale("log"); ax[1].set_xlabel("shots per circuit"); ax[1].set_ylabel("Test accuracy")
ax[1].set_title("Finite sampling"); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(vm.RESULTS / "fig_noise.png", dpi=200); plt.close()
