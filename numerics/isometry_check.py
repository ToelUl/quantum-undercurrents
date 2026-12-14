"""Verify the embedding of paired qutrits into the two-site Hilbert space and the
four analytic probability curves of Fig. 2(b) (App. A 4 c and SM S2 D).
"""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm


def check():
    """Compare the paired and full-space dynamics against all four archived curves.

    Returns:
        Residuals and quarter-period probabilities on the 401-angle grid.
    """
    v = np.array([1, 2, 3]) / np.sqrt(14)
    x = np.array([2, -1, 0]) / np.sqrt(5)
    y = np.cross(v, x)
    embedding = np.eye(9)[:, [0, 4, 8]]
    h3 = np.outer(v, v)
    h9 = np.zeros((9, 9))
    h9[np.ix_([0, 4, 8], [0, 4, 8])] = np.outer([1, 2, 3], [1, 2, 3]) / 14
    kick3 = np.diag([-1, 1, 1])
    kick9 = np.kron(kick3, np.eye(3))
    effect3 = np.diag([0, 1, 0])
    effect9 = np.kron(effect3, np.eye(3))
    norm = np.linalg.norm
    residuals = dict(
        isometry=norm(embedding.T @ embedding - np.eye(3)),
        hamiltonian=norm(h9 @ embedding - embedding @ h3),
        kick=norm(kick9 @ embedding - embedding @ kick3),
        effect=norm(effect9 @ embedding - embedding @ effect3),
    )
    angles = np.linspace(0, 2 * np.pi, 401)
    table = np.loadtxt(
        Path(__file__).with_name("dark_readout_curves.csv"), delimiter=",", skiprows=1
    )
    residuals["grid"] = float(np.max(abs(angles - table[:, 0])))
    marginal_pairs = []
    curves = []
    for sign, col in [(1, 1), (-1, 2)]:
        c = (x + sign * 1j * y) / np.sqrt(2)
        pair = embedding @ c
        matrix = pair.reshape(3, 3)
        marginal_pairs.append((matrix @ matrix.conj().T, matrix.T @ matrix.conj()))
        joint = np.array([expm(-1j * u * h9) @ kick9 @ pair for u in angles])
        compact = np.array([expm(-1j * u * h3) @ kick3 @ c for u in angles])
        p9 = (abs(joint[:, 3:6]) ** 2).sum(axis=1)
        p3 = abs(compact[:, 1]) ** 2
        curves.append(p3)
        analytic = (
            5 / 14
            + 12 / 343 * (1 - np.cos(angles))
            + sign * 6 / (7 * np.sqrt(14)) * np.sin(angles)
        )
        residuals[f"trajectory_{sign}"] = float(np.max(abs(joint - compact @ embedding.T)))
        residuals[f"probability_{sign}"] = float(np.max(abs(p3 - p9)))
        residuals[f"analytic_{sign}"] = float(np.max(abs(p9 - analytic)))
        residuals[f"csv_{sign}"] = float(np.max(abs(p9 - table[:, col])))
        residuals[f"stationarity_{sign}"] = float(norm(h9 @ pair))
    for i, name in enumerate(["A", "B"]):
        residuals[f"marginal_{name}"] = float(norm(marginal_pairs[0][i] - marginal_pairs[1][i]))
    residuals["mixture_csv"] = float(np.max(abs((curves[0] + curves[1]) / 2 - table[:, 3])))
    residuals["unpulsed_csv"] = float(np.max(abs(table[:, 4] - marginal_pairs[0][0][1, 1])))
    assert max(residuals.values()) < 1e-12
    return dict(
        angles=len(angles),
        interval_radians=[0, 2 * np.pi],
        residuals=residuals,
        quarter_period=[a[100] for a in curves],
        random_sampling=False,
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
