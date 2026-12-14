"""Check the two local quadrature settings in Eq. (18) on both unpulsed dark states
and their equal mixture. Hardware digits 0 and 1 are paper levels 1 and 2.
"""

import json

import numpy as np


def joint_score(state, observable_a, observable_b):
    """Average joint eigenvalue products over all local detector outcomes.

    Args:
        state: 9 by 9 logical density matrix.
        observable_a: First qutrit's Hermitian observable.
        observable_b: Second qutrit's Hermitian observable.

    Returns:
        Unconditional mean including zero-valued outcomes.
    """
    scores_a, basis_a = np.linalg.eigh(observable_a)
    scores_b, basis_b = np.linalg.eigh(observable_b)
    basis = np.kron(basis_a, basis_b)
    probabilities = np.real(np.diag(basis.conj().T @ state @ basis)).reshape(3, 3)
    np.testing.assert_allclose(probabilities.sum(), 1.0, rtol=0, atol=1e-14)
    assert probabilities.min() > -1e-14
    return float(scores_a @ probabilities @ scores_b)


def verify():
    """Check the signed current operator on the whole two-qutrit Hilbert space.

    Returns:
        Ideal quadrature expectations, inferred currents and operator residuals.
    """
    digits = np.eye(3)
    lowering = np.outer(digits[0], digits[1])
    x = lowering + lowering.T
    y = 1j * (lowering - lowering.T)  # SM convention on hardware digits 0, 1
    v = np.array([1.0, 2.0, 3.0]) / np.sqrt(14)
    bright = np.diag(v).ravel()
    h_over_delta = np.outer(bright, bright)
    p0, p1 = [np.kron(np.outer(k, k), digits) for k in digits[:2]]
    edge = p0 @ h_over_delta @ p1
    current = (edge - edge.conj().T) / 1j
    from_settings = -v[0] * v[1] * (np.kron(x, y) + np.kron(y, x)) / 2
    residual = float(np.linalg.norm(current - from_settings, ord=2))
    assert residual < 1e-14
    u = np.array([2.0, -1.0, 0.0]) / np.sqrt(5)
    z = (u + 1j * np.cross(v, u)) / np.sqrt(2)
    pure = np.diag(z).ravel()
    plus = np.outer(pure, pure.conj())
    states = [
        ("plus", plus, 1),
        ("minus", plus.conj(), -1),
        ("equal_mixture", (plus + plus.conj()) / 2, 0),
    ]
    cases = {}
    for name, rho, sign in states:
        xy = joint_score(rho, x, y)
        yx = joint_score(rho, y, x)
        inferred = float(-v[0] * v[1] * (xy + yx) / 2)
        target = float(np.trace(rho @ current).real)
        np.testing.assert_allclose(
            [inferred, target], sign * 3 / (7 * np.sqrt(14)), rtol=0, atol=1e-14
        )
        cases[name] = dict(
            X_A_Y_B=xy,
            Y_A_X_B=yx,
            inferred_J_over_Delta=inferred,
            projected_J_over_Delta=target,
        )
    return dict(
        data_class="Exact ideal-model expectations; no sampled measurements.",
        Hilbert_space="Two qutrits; 9 dimensions; hardware digits 0,1 addressed.",
        local_scores=[-1, 0, 1],
        operator_norm_residual=residual,
        states=cases,
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
