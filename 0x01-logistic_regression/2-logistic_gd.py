#!/usr/bin/env python3
import numpy as np
task1 = __import__('1-logistic_cost')
logistic_cost = task1.logistic_cost
logistic_gradient = task1.logistic_gradient
def logistic_gd(X, y, alpha=0.1, iterations=1000, theta0=None):
    n = X.shape[1]
    if theta0 is None:
        theta = np.zeros(n, dtype=np.float64)
    else:
        theta = np.array(theta0, dtype=np.float64, copy=True)
    costs = np.zeros(iterations + 1)
    costs[0] = logistic_cost(X, y, theta)
    for t in range(iterations):
        theta = theta - alpha * logistic_gradient(X, y, theta)
        costs[t + 1] = logistic_cost(X, y, theta)
    return(theta, costs)
