"""
run_main.py - Main experiment: VQC (4 qubits, 2 layers, linear CNOT, Adam, MSE, 100 epochs, batch 32).
Runs 3 seeds (mean +- std), saves figures + predictions for Member 3.
Run:  python run_main.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from sklearn.svm import SVC
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quantum"))
import vqc_model as vm

SEEDS = [42, 1, 2]          # 42 = "official" run (its predictions are given to Member 3)
data = vm.load_data()
R = vm.RESULTS

runs, arrays = [], {}
for sd in SEEDS:
    out, arr = vm.run_experiment(f"main_seed{sd}", data, seed=sd)
    runs.append(out); arrays[sd] = arr
    print(f"seed {sd}: val acc={out['val']['accuracy']:.4f} | test acc={out['test']['accuracy']:.4f} "
          f"F1={out['test']['f1_malignant']:.4f} AUC={out['test']['auc_malignant']:.4f} "
          f"| time={out['train_time_s']}s")
vm.save_json(runs, "main_runs.json")

# ---- official run (seed 42): save predictions + parameters for Member 3 ----
o = arrays[42]
np.savez(R / "vqc_predictions.npz", y_val=data["y_val"], y_test=data["y_test"],
         val_scores=o["val_scores"], test_scores=o["test_scores"], theta=o["theta"])
np.save(R / "trained_theta.npy", o["theta"])

# ---- reference baselines (official numbers belong to Member 1; computed here only for plots) ----
maj = int(np.bincount(data["y_train"]).argmax())
yte = data["y_test"]
base = {"majority": {"accuracy": float(np.mean(yte == maj)), "f1_malignant": 0.0, "auc_malignant": 0.5}}
import time
svm = SVC(kernel="rbf")
start = time.perf_counter()
svm.fit(data["X_train"], data["y_train"])
svm_time = time.perf_counter() - start
svm_s = svm.decision_function(data["X_test"])
base["svm_rbf_reference"] = vm.metrics(svm_s, yte)
base["svm_rbf_reference"]["train_time_s"] = svm_time
vm.save_json(base, "baselines_reference.json")
print("majority:", base["majority"]["accuracy"], "| SVM(ref):", round(base["svm_rbf_reference"]["accuracy"], 4))

# ---- Figure 1: loss curve ----
h = runs[0]["history"]
ep = [r["epoch"] for r in h]
plt.figure(figsize=(6, 4))
plt.plot(ep, [r["train_loss"] for r in h], label="train MSE")
plt.plot(ep, [r["val_loss"] for r in h], label="validation MSE")
plt.xlabel("Epoch"); plt.ylabel("MSE loss"); plt.title("VQC training curve (seed 42)")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(R / "fig_loss_curve.png", dpi=200); plt.close()

# ---- Figure 2: confusion matrix (test) ----
cm = np.array(runs[0]["test"]["confusion_matrix"])
plt.figure(figsize=(4, 3.6))
plt.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.xticks([0, 1], ["malignant", "benign"]); plt.yticks([0, 1], ["malignant", "benign"])
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("VQC - confusion matrix (test)")
plt.tight_layout(); plt.savefig(R / "fig_confusion_matrix.png", dpi=200); plt.close()

# ---- Figure 3: ROC curve (malignant = positive) ----
plt.figure(figsize=(4.8, 4.2))
for lab, sc in [("VQC", o["test_scores"]), ("SVM RBF (ref.)", svm_s)]:
    fpr, tpr, _ = roc_curve(1 - yte, -sc)
    auc = vm.metrics(sc, yte)["auc_malignant"]
    plt.plot(fpr, tpr, label=f"{lab} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=.8)
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC - test set")
plt.legend(loc="lower right"); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(R / "fig_roc.png", dpi=200); plt.close()

# ---- Figure 4: decision boundary in the plane of PCA components 1-2 ----
qn = vm.build_qnode(4, 2, "linear", False)
theta = vm.pnp.array(o["theta"], requires_grad=False)
g = np.linspace(-np.pi, np.pi, 120)
G1, G2 = np.meshgrid(g, g)
fixed = data["X_train"][:, 2:].mean(axis=0)            # components 3,4 fixed at training mean
grid = np.column_stack([G1.ravel(), G2.ravel(), np.tile(fixed, (G1.size, 1))])
Z = vm.scores(qn, theta, grid).reshape(G1.shape)
plt.figure(figsize=(6, 5))
cs = plt.contourf(G1, G2, Z, levels=np.linspace(-1, 1, 21), cmap="RdBu", alpha=.8)
plt.colorbar(cs, label=r"$\langle Z_0 \rangle$")
plt.contour(G1, G2, Z, levels=[0], colors="k", linewidths=1.5)
Xt = data["X_test"]
plt.scatter(Xt[yte == 0, 0], Xt[yte == 0, 1], c="red", edgecolor="k", s=25, label="malignant (test)")
plt.scatter(Xt[yte == 1, 0], Xt[yte == 1, 1], c="blue", edgecolor="k", s=25, label="benign (test)")
plt.xlim(-np.pi, np.pi); plt.ylim(-np.pi, np.pi)
plt.xlabel("PCA component 1 (angle)"); plt.ylabel("PCA component 2 (angle)")
plt.title("VQC decision boundary (comp. 3, 4 fixed at mean)"); plt.legend(loc="upper right", fontsize=8)
plt.tight_layout(); plt.savefig(R / "fig_decision_boundary.png", dpi=200); plt.close()

# ---- summary over seeds ----
for split in ["val", "test"]:
    for m in ["accuracy", "f1_malignant", "auc_malignant"]:
        v = [r[split][m] for r in runs]
        print(f"{split:4s} {m:14s}: {np.mean(v):.4f} +- {np.std(v):.4f}")
print("depth:", runs[0]["depth"], "| gates:", runs[0]["n_gates"], "| params:", runs[0]["n_params"])