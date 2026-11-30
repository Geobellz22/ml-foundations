#!/usr/bin/env python3
import numpy as np
logistic_gd = __import__('2-logistic_gd').logistic_gd
logistic_cost = __import__('1-logistic_cost').logistic_cost
logistic_gradient = __import__('1-logistic_cost').logistic_gradient

# Toy data that is NOT perfectly separable, so the optimum is finite
rng = np.random.default_rng(0)
m = 200
x = rng.normal(size=m)
X = np.c_[np.ones(m), x]
p_true = 1 / (1 + np.exp(-(0.5 + 2.0 * x)))
y = (rng.uniform(size=m) < p_true).astype(float)
X0, y0 = X.copy(), y.copy()

# 1. shapes and the starting cost (log 2 when theta starts at zero)
theta, costs = logistic_gd(X, y, alpha=0.1, iterations=500)
print(theta.shape, costs.shape)
print(costs[0], costs[-1])
print(theta.round(3))

# 2. cost never goes up for a small stable alpha
print(np.all(np.diff(costs) <= 1e-12))

# 3. last cost equals the cost of the returned theta
print(np.isclose(costs[-1], logistic_cost(X, y, theta)))

# 4. gradient is small near the optimum
print(np.linalg.norm(logistic_gradient(X, y, theta)) < 0.05)

# 5. iterations=0 returns the starting theta and a costs array of length 1
t0, c0 = logistic_gd(X, y, iterations=0)
print(t0, c0.shape)

# 6. theta0 must not be modified
start = np.array([1.0, -1.0])
start_copy = start.copy()
logistic_gd(X, y, alpha=0.1, iterations=10, theta0=start)
print(np.array_equal(start, start_copy))

# 7. an integer theta0 still works
t_int, _ = logistic_gd(X, y, alpha=0.1, iterations=5,
                       theta0=np.array([1, 1]))
print(t_int.dtype)

# 8. inputs unchanged
print(np.array_equal(X, X0), np.array_equal(y, y0))
