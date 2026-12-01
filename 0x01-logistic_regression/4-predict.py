#!/usr/bin/env python3
import numpy as np
sigmoid = __import__('0-sigmoid').sigmoid
def predict_proba(X, theta):
    return sigmoid(X @ theta)
def predict(X, theta, threshold=0.5):
    probs = predict_proba(X, theta)
    return (probs >= threshold).astype(int)

def accuracy(y_true, y_pred):
    """Compute the classification accuracy as a Python float."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    return float(np.mean(y_true_arr == y_pred_arr))

