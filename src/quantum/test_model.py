"""Unit tests for the quantum part. Run:  python test_model.py"""
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
import vqc_circuit as vc
import vqc_model as vm

data = vm.load_data()

# 1) data interface
assert data["X_train"].shape[1] == 4, "need 4 features"
assert set(np.unique(data["y_train"])) == {0, 1}
print("OK 1: data has 4 features and labels in {0,1}")

# 2) configurable model == original circuit (same outputs)
theta = vm.init_theta(42, 2, 4)
qn = vm.build_qnode()
X = data["X_test"][:10]
a = vm.scores(qn, theta, X)
b = np.array([float(vc.vqc(x, theta)) for x in X])
assert np.allclose(a, b, atol=1e-8)
print("OK 2: batched model equals vqc_circuit.vqc on 10 samples")

# 3) output range
s = vm.scores(qn, theta, data["X_train"])
assert s.min() >= -1 - 1e-9 and s.max() <= 1 + 1e-9
print("OK 3: outputs <Z0> in [-1, 1]")

# 4) entangling patterns: number of CNOTs for 4 qubits
assert len(vm.cnot_pairs(4, "linear")) == 3
assert len(vm.cnot_pairs(4, "ring")) == 4
assert len(vm.cnot_pairs(4, "all")) == 6
print("OK 4: CNOT counts linear/ring/all = 3/4/6")

# 5) parameter-shift gradient == backprop gradient
x = data["X_test"][:1]
shift_q = vm.build_qnode()
g_bp = qml.grad(lambda t: shift_q(pnp.array(x, requires_grad=False), t)[0])(theta)
th = np.array(theta)
th_p, th_m = th.copy(), th.copy()
th_p[0, 0, 0] += np.pi / 2
th_m[0, 0, 0] -= np.pi / 2
g_ps = (vm.scores(shift_q, pnp.array(th_p), x)[0] - vm.scores(shift_q, pnp.array(th_m), x)[0]) / 2
assert abs(g_bp[0, 0, 0] - g_ps) < 1e-8
print("OK 5: parameter-shift gradient == backprop gradient (%.6f)" % g_ps)

# 6) zero input and zero parameters -> |0000> -> <Z0> = +1
z = vm.scores(qn, pnp.zeros((2, 4, 2)), np.zeros((3, 4)))
assert np.allclose(z, 1.0)
print("OK 6: x=0, theta=0 gives <Z0> = +1")
# 7) every one of the 4 features must influence the output
base = vm.scores(qn, theta, X)
for j in range(4):
    X_mod = X.copy()
    X_mod[:, j] += 0.7
    assert not np.allclose(vm.scores(qn, theta, X_mod), base), f"feature {j + 1} is ignored"
print("OK 7: all 4 features affect the output")
print("\nALL TESTS PASSED")
