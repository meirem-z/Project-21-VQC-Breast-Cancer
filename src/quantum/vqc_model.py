"""
vqc_model.py  -  Configurable Variational Quantum Classifier

This module generalises vqc_circuit.py so that we can run the experiments of the
project (ablations on layers / entanglement / optimizer / re-uploading, noise study).
Everything is evaluated on ALL samples at once (parameter broadcasting) which makes
training ~20x faster than looping over samples.

Conventions (same as Member 1):
  * labels in processed_data.npz: 0 = malignant, 1 = benign
  * circuit output  s = <Z0> (qubit 0) in [-1, 1].   s >= 0  -> predict benign (1)
  * F1 and AUC are computed with MALIGNANT as the positive class.
"""
import json
import time
from pathlib import Path

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]          # repository root
DATA_PATH = ROOT / "data" / "processed_data.npz"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
ENTANGLER = "ring"       # entangling pattern of the main model


# --------------------------------------------------------------------------- data
def load_data(path=DATA_PATH):
    """Return dict with X_train, y_train, X_val, y_val, X_test, y_test."""
    d = np.load(path)
    return {k: d[k] for k in d.files}


# ------------------------------------------------------------------------ circuit
def cnot_pairs(n, pattern):
    """Entangling pattern: linear (0-1,1-2,..), ring (linear + n-1 -> 0), all (all pairs)."""
    if pattern == "linear":
        return [(i, i + 1) for i in range(n - 1)]
    if pattern == "ring":
        return [(i, i + 1) for i in range(n - 1)] + [(n - 1, 0)]
    if pattern == "all":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    raise ValueError(pattern)


def build_qnode(n_qubits=4, n_layers=2, entangler=ENTANGLER, reuploading=False,
                noise=0.0, shots=None, noise_type="depolarizing"):
    """Build the VQC as a QNode taking (X of shape (N, n_qubits), theta of shape (L, n, 2)).
    noise > 0 adds a noise channel (depolarizing / amplitude_damping / bit_flip) after each layer."""
    device = "default.mixed" if noise > 0 else "default.qubit"
    dev = qml.device(device, wires=n_qubits, shots=shots)
    diff = "parameter-shift" if (noise == 0 and shots is None) else None
    pairs = cnot_pairs(n_qubits, entangler)

    def circuit(X, theta):
        """Run the VQC on a batch X and return <Z0> per sample."""
        def encode():                                   # angle encoding RY(x_i)
            """Angle-encode the features with RY rotations."""
            for i in range(n_qubits):
                qml.RY(X[:, i], wires=i)

        if not reuploading:
            encode()
        for l in range(n_layers):
            if reuploading:
                encode()                                # data re-uploading
            for i in range(n_qubits):                   # trainable rotations
                qml.RY(theta[l, i, 0], wires=i)
                qml.RZ(theta[l, i, 1], wires=i)
            for a, b in pairs:                          # entanglement
                qml.CNOT(wires=[a, b])
            if noise > 0:                               # simple NISQ noise model
                channel = {"depolarizing": qml.DepolarizingChannel,
                           "amplitude_damping": qml.AmplitudeDamping,
                           "bit_flip": qml.BitFlip}[noise_type]
                for i in range(n_qubits):
                    channel(noise, wires=i)
        return qml.expval(qml.PauliZ(0))                # qubit 0 (project specification)

    return qml.QNode(circuit, dev, interface="autograd", diff_method=diff)


def init_theta(seed=42, n_layers=2, n_qubits=4):
    """Return seeded random initial angles of shape (L, n, 2)."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)   
    return pnp.array(rng.uniform(0, 2 * np.pi, (n_layers, n_qubits, 2)), requires_grad=True)


def scores(qnode, theta, X):
    """Circuit outputs for all samples, as a plain numpy array."""
    out = qnode(pnp.array(X, requires_grad=False), theta)
    return np.asarray(out, dtype=float).reshape(-1)


def mse_loss(qnode, theta, X, y_pm1):
    """Mean squared error between circuit outputs and labels in {-1, +1}."""
    return pnp.mean((qnode(pnp.array(X, requires_grad=False), theta) - y_pm1) ** 2)


# ------------------------------------------------------------------------ metrics
def metrics(score, y01):
    """Accuracy, F1 and AUC with MALIGNANT (label 0) as positive class + confusion matrix."""
    pred = (score >= 0).astype(int)
    return {
        "accuracy": float(accuracy_score(y01, pred)),
        "f1_malignant": float(f1_score(y01, pred, pos_label=0, zero_division=0)),
        "auc_malignant": float(roc_auc_score(1 - y01, -score)),
        "confusion_matrix": confusion_matrix(y01, pred).tolist(),
    }


# ----------------------------------------------------------------------- training
def train(qnode, theta, data, optimizer="adam", epochs=100, batch_size=32, lr=0.05,
          seed=0, cobyla_maxiter=600):
    """Train with Adam / SPSA (mini-batch) or COBYLA (full batch). Returns theta, history, time."""
    Xtr, ytr = data["X_train"], 2 * data["y_train"] - 1
    Xva, yva = data["X_val"], 2 * data["y_val"] - 1
    rng = np.random.default_rng(seed)
    history = []

    def log(epoch, th):
        """Append train/validation loss and accuracy to the history."""
        history.append({
            "epoch": epoch,
            "train_loss": float(mse_loss(qnode, th, Xtr, ytr)),
            "val_loss": float(mse_loss(qnode, th, Xva, yva)),
            "val_acc": float(np.mean((scores(qnode, th, Xva) >= 0) == (yva > 0))),
        })

    t0 = time.time()
    if optimizer in ("adam", "spsa"):
        steps = int(np.ceil(len(Xtr) / batch_size))
        opt = (qml.AdamOptimizer(stepsize=lr) if optimizer == "adam"
               else qml.SPSAOptimizer(maxiter=epochs * steps))
        for epoch in range(epochs):
            idx = rng.permutation(len(Xtr))
            for s in range(0, len(idx), batch_size):
                b = idx[s:s + batch_size]
                theta = opt.step(lambda t: mse_loss(qnode, t, Xtr[b], ytr[b]), theta)
            log(epoch, theta)
    elif optimizer == "cobyla":
        shape = theta.shape
        state = {"it": 0}

        def fun(flat):
            """COBYLA objective: training MSE for flat parameters."""
            return float(mse_loss(qnode, pnp.array(flat.reshape(shape)), Xtr, ytr))

        def cb(flat):
            """COBYLA callback: log progress periodically."""
            state["it"] += 1
            if state["it"] % max(1, cobyla_maxiter // epochs) == 0:
                log(state["it"], pnp.array(flat.reshape(shape)))

        res = minimize(fun, np.array(theta).flatten(), method="COBYLA", callback=cb,
                       options={"maxiter": cobyla_maxiter, "rhobeg": 0.5})
        theta = pnp.array(res.x.reshape(shape), requires_grad=True)
    else:
        raise ValueError(optimizer)
    return theta, history, time.time() - t0


def run_experiment(name, data, seed=42, n_qubits=4, n_layers=2, entangler=ENTANGLER,
                   reuploading=False, optimizer="adam", epochs=100, **kw):
    """Build, train and evaluate one configuration. Returns a JSON-friendly dict + arrays."""
    qnode = build_qnode(n_qubits, n_layers, entangler, reuploading)
    theta0 = init_theta(seed, n_layers, n_qubits)
    theta, hist, t = train(qnode, theta0, data, optimizer, epochs, seed=seed, **kw)
    s_val = scores(qnode, theta, data["X_val"])
    s_te = scores(qnode, theta, data["X_test"])
    try:
        resources = qml.specs(qnode, level="device")(data["X_test"][:2], theta)["resources"]
        depth, gates = int(resources.depth), int(resources.num_gates)
    except Exception:
        depth, gates = None, None
    out = {
        "name": name, "seed": seed, "n_qubits": n_qubits, "n_layers": n_layers,
        "entangler": entangler, "reuploading": reuploading, "optimizer": optimizer,
        "n_params": int(np.array(theta).size), "depth": depth, "n_gates": gates,
        "train_time_s": round(t, 2),
        "val": metrics(s_val, data["y_val"]), "test": metrics(s_te, data["y_test"]),
        "history": hist,
    }
    arrays = {"theta": np.array(theta), "val_scores": s_val, "test_scores": s_te}
    return out, arrays


def save_json(obj, name):
    """Write an object to results/<name> as JSON."""
    with open(RESULTS / name, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(name, default=None):
    """Read results/<name>, or return default if missing."""
    p = RESULTS / name
    return json.load(open(p)) if p.exists() else default