#!/usr/bin/env python3
import numpy as np
newton_method = __import__('3-newton').newton_method
logistic_hessian = __import__('3-newton').logistic_hessian
logistic_gradient = __import__('3-newton').logistic_gradient
logistic_gd = __import__('2-logistic_gd').logistic_gd

# Non-separable toy data
rng = np.random.default_rng(0)
m = 200
x = rng.normal(size=m)
X = np.c_[np.ones(m), x]
p_true = 1 / (1 + np.exp(-(0.5 + 2.0 * x)))
y = (rng.uniform(size=m) < p_true).astype(float)
X0, y0 = X.copy(), y.copy()

# 1. Hessian: shape, symmetry, eigenvalues >= 0
theta = np.array([0.3, -0.7])
H = logistic_hessian(X, theta)
print(H.shape, np.allclose(H, H.T), np.all(np.linalg.eigvalsh(H) >= -1e-12))

# 2. Hessian vs numerical derivative of the gradient
eps = 1e-6
num = np.zeros((2, 2))
for j in range(2):
    d = np.zeros(2)
    d[j] = eps
    num[:, j] = (logistic_gradient(X, y, theta + d)
                 - logistic_gradient(X, y, theta - d)) / (2 * eps)
print(np.allclose(num, H, atol=1e-6))

# 3. Newton converges in a few updates, and the costs never go up
t_n, c_n = newton_method(X, y, iterations=20, tol=1e-10)
print(len(c_n), c_n[0], c_n[-1])
print(np.all(np.diff(c_n) <= 1e-12))
print(t_n.round(4))

# 4. same answer as gradient descent
t_gd, _ = logistic_gd(X, y, alpha=0.5, iterations=5000)
print(np.allclose(t_n, t_gd, atol=1e-3))

# 5. iterations=0 and a huge tol
t0, c0 = newton_method(X, y, iterations=0)
print(t0, len(c0))
_, c_big = newton_method(X, y, tol=1e3)
print(len(c_big))                      # exactly one update -> 2

# 6. separable data: reg=0 fails or blows up, reg>0 stays finite
ys = (x > 0).astype(float)
try:
    t_s, _ = newton_method(X, ys, iterations=50, reg=0.0)
    print("reg=0 theta norm:", np.linalg.norm(t_s))
except np.linalg.LinAlgError:
    print("reg=0: LinAlgError (singular Hessian)")
t_r, c_r = newton_method(X, ys, iterations=50, reg=1e-2)
print(np.all(np.isfinite(t_r)), np.linalg.norm(t_r) < 100)

# 7. regularization shrinks theta on non-separable data
t_reg, _ = newton_method(X, y, reg=1.0)
print(np.linalg.norm(t_reg) < np.linalg.norm(t_n))

# 8. theta0 and the inputs are unchanged
start = np.array([1.0, -1.0])
start_copy = start.copy()
newton_method(X, y, iterations=3, theta0=start)
print(np.array_equal(start, start_copy))
print(np.array_equal(X, X0), np.array_equal(y, y0))
