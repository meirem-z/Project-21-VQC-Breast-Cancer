"""
run_barren_plateau.py - Gradient variance vs number of qubits (extension of the project).
For each n we draw random parameters, compute d<O>/d theta_0 with the PARAMETER-SHIFT rule
(2 circuit evaluations) and report Var over draws.
Three settings:  (a) local cost Z_0, 2 layers (shallow)   (b) local cost Z_0, n layers (deep)
                 (c) global cost Z0 Z1 ... Z_{n-1}, n layers (deep)
Run:  python run_barren_plateau.py
"""
import numpy as np
import pennylane as qml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quantum"))
import vqc_model as vm

N_LIST = [2, 4, 6, 8, 10]
N_DRAWS = 150
rng = np.random.default_rng(0)


def make(n, layers, glob):
    """Build the circuit with a local or global cost observable."""
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def f(x, th):
        """Return the expectation value for inputs x and angles th."""
        for i in range(n):
            qml.RY(x[i], wires=i)
        for l in range(layers):
            for i in range(n):
                qml.RY(th[l, i, 0], wires=i)
                qml.RZ(th[l, i, 1], wires=i)
            for a, b in vm.cnot_pairs(n, vm.ENTANGLER):
                qml.CNOT(wires=[a, b])
        obs = qml.PauliZ(0)
        if glob:
            for i in range(1, n):
                obs = obs @ qml.PauliZ(i)
        return qml.expval(obs)
    return f


settings = {"local cost, 2 layers": (lambda n: 2, False),
            "local cost, n layers": (lambda n: n, False),
            "global cost, n layers": (lambda n: n, True)}
res = {k: [] for k in settings}
for n in N_LIST:
    for name, (lf, glob) in settings.items():
        L = lf(n)
        f = make(n, L, glob)
        grads = []
        for _ in range(N_DRAWS):
            x = rng.uniform(-np.pi, np.pi, n)
            th = rng.uniform(0, 2 * np.pi, (L, n, 2))
            tp, tm = th.copy(), th.copy()
            tp[0, 0, 0] += np.pi / 2
            tm[0, 0, 0] -= np.pi / 2
            grads.append((f(x, tp) - f(x, tm)) / 2)          # parameter-shift rule
        res[name].append(float(np.var(grads)))
    print(n, {k: f"{v[-1]:.2e}" for k, v in res.items()})
vm.save_json({"n_qubits": N_LIST, "n_draws": N_DRAWS, "variance": res}, "barren_plateau.json")

plt.figure(figsize=(6, 4.2))
for name, v in res.items():
    plt.semilogy(N_LIST, v, "o-", label=name)
plt.xlabel("Number of qubits n"); plt.ylabel(r"Var[$\partial \langle O \rangle / \partial \theta_0$]")
plt.title("Barren plateau analysis"); plt.legend(fontsize=8); plt.grid(alpha=.3, which="both")
plt.tight_layout(); plt.savefig(vm.RESULTS / "fig_barren_plateau.png", dpi=200); plt.close()
for name, v in res.items():
    slope = np.polyfit(N_LIST, np.log2(v), 1)[0]
    print(f"{name:24s}: log2(Var) slope per qubit = {slope:+.2f}")