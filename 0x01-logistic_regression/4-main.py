#!/usr/bin/env python3
import numpy as np
predict_proba = __import__('4-predict').predict_proba
predict = __import__('4-predict').predict
accuracy = __import__('4-predict').accuracy

X = np.array([[1., 2.0], [1., -3.0], [1., 0.1]])
theta = np.array([0., 1.])
X0, theta0 = X.copy(), theta.copy()

# 1. probabilities: sigma([2, -3, 0.1])
p = predict_proba(X, theta)
print(p.round(4), p.shape)

# 2. predictions are an integer array of 0/1
pred = predict(X, theta)
print(pred, pred.dtype, pred.shape)

# 3. theta = 0: every probability is 0.5, and 0.5 >= 0.5 gives class 1
print(predict_proba(X, np.zeros(2)))
print(predict(X, np.zeros(2)))

# 4. thresholds
print(predict(X, theta, threshold=0.9))
print(predict(X, theta, threshold=0.0))

# 5. extreme theta: no warnings, probabilities are exactly 0 or 1
with np.errstate(over='raise', divide='raise', invalid='raise'):
    Xe = np.array([[1., 1.], [1., -1.]])
    print(predict_proba(Xe, np.array([0., 1000.])))
    print(predict_proba(Xe, np.array([0., -1000.])))
    print(predict(Xe, np.array([0., 1000.])))

# 6. accuracy
print(accuracy([0, 1, 1, 0], [0, 1, 1, 0]))           # 1.0
print(accuracy([0, 1, 1, 0], [1, 0, 0, 1]))           # 0.0
a = accuracy([0, 1, 1, 0], [0, 1, 0, 0])
print(a, type(a))                                      # 0.75 <class 'float'>

# 7. accuracy with float labels and a column-shaped prediction
print(accuracy(np.array([0., 1., 1.]), np.array([[0], [1], [0]])))  # 0.666...

# 8. inputs unchanged
print(np.array_equal(X, X0), np.array_equal(theta, theta0))
