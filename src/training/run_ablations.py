"""
run_ablations.py - Ablation studies (extensions of the project).
Usage:  python run_ablations.py layers entangler optimizer reuploading   (any subset; default = all)
Each run uses seed 42; results are merged into results/ablations.json.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quantum"))
import vqc_model as vm

GROUPS = {
    "layers":      [("layers=1", dict(n_layers=1)), ("layers=2", dict(n_layers=2)),
                    ("layers=3", dict(n_layers=3))],
    "entangler":   [("linear", dict(entangler="linear")), ("ring", dict(entangler="ring")),
                    ("all-to-all", dict(entangler="all"))],
    "optimizer":   [("Adam", dict(optimizer="adam")), ("SPSA", dict(optimizer="spsa")),
                    ("COBYLA", dict(optimizer="cobyla"))],
    "reuploading": [("no re-uploading", dict(reuploading=False)),
                    ("re-uploading", dict(reuploading=True))],
}

wanted = sys.argv[1:] or list(GROUPS)
data = vm.load_data()
res = vm.load_json("ablations.json", {})
cache = {}                                    # the baseline config is shared by several groups
for g in wanted:
    res[g] = []
    for label, cfg in GROUPS[g]:
        key = tuple(sorted(cfg.items()))
        base_like = cfg in (dict(n_layers=2), dict(entangler=vm.ENTANGLER), dict(optimizer="adam"),
                            dict(reuploading=False))
        if base_like and "base" in cache:
            out = dict(cache["base"])
        else:
            out, _ = vm.run_experiment(f"{g}:{label}", data, seed=42, **cfg)
            if base_like:
                cache["base"] = out
        out = dict(out); out["label"] = label
        out.pop("history", None)
        res[g].append(out)
        print(f"[{g:11s}] {label:16s} val acc={out['val']['accuracy']:.4f} test acc={out['test']['accuracy']:.4f} "
              f"F1={out['test']['f1_malignant']:.4f} AUC={out['test']['auc_malignant']:.4f} "
              f"params={out['n_params']} depth={out['depth']} time={out['train_time_s']}s")
    vm.save_json(res, "ablations.json")

# ---- figure: test accuracy / AUC of every configuration ----
labels, acc, auc = [], [], []
for g, items in res.items():
    for it in items:
        labels.append(f"{g}: {it['label']}"); acc.append(it["val"]["accuracy"]); auc.append(it["val"]["auc_malignant"])
y = np.arange(len(labels))
plt.figure(figsize=(7, 0.38 * len(labels) + 1.5))
plt.barh(y - 0.2, acc, 0.4, label="Accuracy (validation)")
plt.barh(y + 0.2, auc, 0.4, label="AUC (validation)")
plt.yticks(y, labels, fontsize=8); plt.xlim(0.5, 1.0); plt.gca().invert_yaxis()
plt.legend(fontsize=8, loc="lower right"); plt.grid(axis="x", alpha=.3); plt.title("Ablation studies (seed 42, validation)")
plt.tight_layout(); plt.savefig(vm.RESULTS / "fig_ablations.png", dpi=200); plt.close()
