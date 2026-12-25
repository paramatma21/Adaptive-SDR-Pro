"""Training-based least-squares FIR equaliser for single-carrier symbols (symbol spaced)."""
import numpy as np


def ls_equalize(rx, training, taps=11, ridge=1e-3):
    rx = np.asarray(rx, complex)
    delay = taps // 2
    padded = np.concatenate([np.zeros(delay), rx, np.zeros(taps)])
    X = np.lib.stride_tricks.sliding_window_view(padded, taps)[:len(rx)]
    A, d = X[:len(training)], np.asarray(training)
    w = np.linalg.solve(A.conj().T @ A + ridge * np.eye(taps), A.conj().T @ d)
    return X @ w
