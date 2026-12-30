"""

4 qubits, angle encoding (RY), 2 variational layers {RY, RZ} + ring CNOT (as in code skeleton 5.1.5),
measurement: <Z> on qubit 0 (project specification).
The last CNOT (3 -> 0) lets all four features reach qubit 0.
Trainable parameters: 2 layers x 4 qubits x 2 = 16.
"""
import numpy as np
import pennylane as qml

N_QUBITS = 4
N_LAYERS = 2

# 1) Quantum device
dev = qml.device("default.qubit", wires=N_QUBITS)


def encoding(x):
    """Angle encoding: RY(x_i) on qubit i (x_i in [-pi, pi])."""
    for i in range(N_QUBITS):
        qml.RY(x[i], wires=i)


def variational_layer(w):
    """One layer: trainable RY, RZ on each qubit, then a CNOT ring.
    w has shape (N_QUBITS, 2): w[i,0] -> RY, w[i,1] -> RZ."""
    for i in range(N_QUBITS):
        qml.RY(w[i, 0], wires=i)
        qml.RZ(w[i, 1], wires=i)
    for i in range(N_QUBITS):              # ring entanglement 0-1, 1-2, 2-3, 3-0
        qml.CNOT(wires=[i, (i + 1) % N_QUBITS])


# 2) QNode
@qml.qnode(dev, interface="autograd", diff_method="parameter-shift")
def vqc(x, theta):
    """theta shape: (N_LAYERS, N_QUBITS, 2). Returns <Z_0> in [-1, 1]."""
    encoding(x)
    for l in range(N_LAYERS):
        variational_layer(theta[l])
    return qml.expval(qml.PauliZ(0))


def predict(x, theta):
    """Class prediction in {-1, +1}."""
    return 1 if vqc(x, theta) >= 0 else -1


def init_params(seed=42):
    """Return random trainable angles of shape (layers, qubits, 2)."""
    rng = np.random.default_rng(seed)
    return qml.numpy.array(rng.uniform(0, 2 * np.pi, (N_LAYERS, N_QUBITS, 2)),
                           requires_grad=True)


if __name__ == "__main__":
    theta = init_params()
    print("Number of trainable parameters:", theta.size)

    # --- circuit diagram (text + image)
    x0 = np.array([0.5, -1.0, 1.5, 2.0])
    print(qml.draw(vqc, level="top")(x0, theta))
    import matplotlib
    matplotlib.use("Agg")
    fig, ax = qml.draw_mpl(vqc, level="top", style="pennylane")(x0, theta)
    fig.savefig("circuit_diagram.png", dpi=200, bbox_inches="tight")

    # --- tests on sample inputs
    rng = np.random.default_rng(0)
    samples = rng.uniform(-np.pi, np.pi, (6, N_QUBITS))
    print("\n sample | <Z0>     | pred")
    for k, s in enumerate(samples):
        o = float(vqc(s, theta))
        assert -1 <= o <= 1
        print(f"   {k}    | {o:+.4f} | {predict(s, theta):+d}")

    # sanity checks
    z = float(vqc(np.zeros(4), qml.numpy.zeros((N_LAYERS, N_QUBITS, 2))))
    print("\nCheck 1: x=0, theta=0 -> <Z0> =", z, "(expected +1)")
    # parameter-shift gradient vs finite difference
    x = samples[0]
    g = qml.grad(lambda t: vqc(x, t))(theta)
    eps, t2 = 1e-6, theta.copy()
    t2[0, 0, 0] += eps
    fd = (float(vqc(x, t2)) - float(vqc(x, theta))) / eps
    print("Check 2: parameter-shift grad =", round(float(g[0, 0, 0]), 6), "| finite diff =", round(fd, 6))
    print("Gradient shape:", g.shape)
    print("Circuit specs:", qml.specs(vqc, level="device")(x0, theta)["resources"])