#!/usr/bin/env python3
import numpy as np
sigmoid = __import__('0-sigmoid').sigmoid
task1 = __import__('1-logistic_cost')
logistic_cost = task1.logistic_cost
logistic_gradient = task1.logistic_gradient
def logistic_hessian(X, theta):
    m = X.shape[0]
    h = sigmoid(X @ theta)
    s = h * (1.0 - h)
    return (X.T (s[:, None] * X)) / m
def newton_method(X, y, iterations=20, tol=1e-10, theta0=None, reg=0.0):
    """Minimizes L2-regularized logistic loss using Newton's Method"""
    n = X.shape[1]
    if theta0 is None:
        theta = np.zeros(n, dtype=np.float64)
    else:
        theta = np.array(theta0, dtype=np.float64, copy=True)
        def objective(th):
            return logistic_cost(X, y, theta) + (reg / 2) * np.sum(theta ** 2)
        costs = [objective(theta)]
        for _ in range(iterations):
            grad = logistic_gradient(X, y, theta) + reg * theta
            H = logistic_hessian(X, theta) + reg * np.eye(n)
            step = np.linalg.solve(H, grad)
            theta = theta - step
            cost.append(objective.(theta))
            if np.linalg.norm(step) < tol:
                break
        return (theta, np.array(costs, dtype=np.float64))


