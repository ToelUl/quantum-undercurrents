"""Cross-check phase flips, ring degeneracies and coherence witnesses against Secs.
II-V and SM S1, S2 and S4. Reads the archived model endpoint probabilities in probe.json
and emits numerical residuals plus provenance.
"""

from itertools import product, combinations
from pathlib import Path
import hashlib
import json
import math
import platform
import warnings

import numpy as np
from scipy.linalg import expm
import scipy


def projector(x):
    """Build the outer product for a pure preparation.

    Args:
        x: Normalized ket in the selected joint basis.

    Returns:
        Density matrix of the given state.
    """
    return np.outer(x, x.conj())


def local_spectrum(state, dim):
    """Read the marginal eigenvalues of A.

    Args:
        state: Joint density operator in A-major order.
        dim: Equal local Hilbert-space dimension.

    Returns:
        Eigenvalues in ascending order, including degeneracies.
    """
    return np.linalg.eigvalsh(state.reshape(dim, dim, dim, dim).trace(axis1=1, axis2=3))


def witness_values(rho, dim):
    """Compare the pair-coherence bounds to partial-transpose negativity.

    Args:
        rho: Joint state in paired local bases.
        dim: Local dimension on both sides.

    Returns:
        Simple witness, tighter bound and negativity, in that order.
    """
    rho_pt = rho.reshape(dim, dim, dim, dim).transpose(0, 3, 2, 1).reshape(rho.shape)
    negativity = -np.minimum(0.0, np.linalg.eigvalsh(rho_pt)).sum()
    simple = 0.0
    tight = 0.0
    for i, j in combinations(range(dim), 2):
        c = abs(rho[i * (dim + 1), j * (dim + 1)])
        u = rho[i * dim + j, i * dim + j].real
        v = rho[j * dim + i, j * dim + i].real
        simple += c - (u + v) / 2
        tight += max(0.0, np.hypot((u - v) / 2, c) - (u + v) / 2)
    assert max(0.0, simple) - 1e-13 <= tight <= negativity + 1e-13
    return [simple, tight, negativity]


def selected_ring_state(V):
    """Select the maximal balanced-current member of the ground doublet.

    Args:
        V: Three energies in displacement order 0, +1, -1.

    Returns:
        Pure branch density matrix and its balanced particle-current eigenvalue.
    """
    t = np.roll(np.eye(3), 1, axis=0)
    eye = np.eye(3)
    # H_b=-t_b(T+T†), I_b=i*t_b*(T−T†)/3 under a uniform twist.
    interaction = np.diag([V[(b - a) % 3] for a, b in product(range(3), repeat=2)])
    ham = -np.kron(t + t.T, eye) + np.kron(eye, t + t.T) + interaction
    current = (1j / 6) * (np.kron(t - t.T, eye) - np.kron(eye, t - t.T))
    energies, eigenvectors = np.linalg.eigh(ham)
    G = eigenvectors[:, abs(energies - energies[0]) < 1e-10]
    assert G.shape[1] == 2
    s, U = np.linalg.eigh(G.conj().T @ current @ G)
    return projector(G @ U[:, -1]), s[-1]


def verify():
    """Reconstruct the analytic limits and independently compare modeled controls.

    Returns:
        Structured residuals and provenance of the inputs.
    """
    here = Path(__file__).resolve().parent
    probe = here / "probe.json"
    observations = json.loads(probe.read_text(encoding="utf-8-sig"))
    result = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "source_sha256": hashlib.sha256(probe.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "random_seed": 771804,
        "SIs": "normalized with Delta=hbar=1",
    }
    v = np.array([1.0, 2.0, 3.0]) / np.sqrt(14)
    # Different frame than manuscript companion script. Relative SO(2) change is a global phase.
    x = np.cross(v, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(v, x)
    bright = np.diag(v).ravel()
    H = projector(bright)
    local = np.eye(3)
    P = [np.kron(projector(e), local) for e in local]
    flip = np.eye(9) - 2 * P[0]
    numerical = []
    for sign in (1, -1):
        psi = np.diag((x + 1j * sign * y) / np.sqrt(2)).ravel()
        rho = projector(psi)
        current = 2 * np.trace(rho @ P[0] @ H @ P[1]).imag

        def state_at(tau):
            """Evolve the phase-flipped dark state in the enclosing test.

            Args:
                tau: Dimensionless hold time Delta*t/hbar.

            Returns:
                Joint density matrix after unitary evolution.
            """
            return projector(expm(-1j * tau * H) @ flip @ psi)

        q = [np.trace(P[1] @ state_at(u)).real for u in (np.pi / 2, 3 * np.pi / 2)]
        assert abs((q[0] - q[1]) / 4 - current) < 2e-15

        def entropies(t):
            """Evaluate the two marginal spectral diagnostics after the flip.

            Args:
                t: Dimensionless hold time.

            Returns:
                Array of von Neumann entropy in nats and marginal purity.
            """
            p = local_spectrum(state_at(t), 3)
            return np.array([-p @ np.log(p), p @ p])

        ep = 1e-5
        rates = (entropies(ep) - entropies(-ep)) / (2 * ep)
        p = np.array([13.0, 10.0, 5.0]) / 28
        pred = np.array([-2 * current * math.log(p[1] / p[2]), 4 * current * (p[1] - p[2])])
        assert max(abs(rates - pred)) < 3e-10
        numerical.append(
            dict(
                sign=sign,
                probabilities=q,
                current=current,
                entropy_rate=rates[0],
                purity_rate=rates[1],
            )
        )
    result["dark"] = numerical
    n = 20000
    h = math.sqrt(math.log(4 / 0.04) / n)
    cap = 0.210
    half = (h + cap) / 4
    target = abs(numerical[0]["current"])
    assert target > 2 * half
    model = []
    for c in observations["cases"]:
        bias = abs(c["report"][0] - c["report"][1] - 4 * c["state"] * target)
        assert abs(bias - c["absolute_difference_bias"]) < 5e-13
        model.append(
            dict(
                model=c["model"],
                state=c["state"],
                difference_bias=bias,
                compatible=bool(bias <= cap),
            )
        )
    result["budget"] = dict(
        n_per_endpoint=n,
        read_risk=0.04,
        calibration_risk=0.01,
        cap=cap,
        difference_halfwidth=h,
        halfwidth_in_current=half,
        guaranteed_sign_margin=target - 2 * half,
        calibration_is_hypothesis=True,
        cases=model,
    )
    s = np.sqrt(np.array([13.0, 10.0, 5.0]) / 28)
    eta = 1 / (1 + 9 * s[0] * s[1])
    twirl = np.zeros((9, 9), complex)
    for r in product(range(3), repeat=3):
        z = np.sqrt(s) * np.exp(2j * np.pi * np.array(r) / 3)
        twirl += projector(np.kron(z, z.conj())) / 27
    pure = projector(np.diag(s).ravel())
    rhosep = eta * pure + (1 - eta) * np.eye(9) / 9
    remainder = rhosep - eta * twirl
    assert max(abs((remainder - np.diag(remainder.diagonal())).ravel())) < 1e-15
    assert min(remainder.diagonal().real) > -1e-15
    assert (
        min(np.linalg.eigvalsh(rhosep.reshape(3, 3, 3, 3).transpose(0, 3, 2, 1).reshape(9, 9)))
        > -1e-15
    )
    result["exact_white_noise_boundary"] = eta
    rng = np.random.default_rng(result["random_seed"])
    # Nontrivial grouped response in stationary paired state with four different marginal weights.
    h4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    h4 = h4 + h4.conj().T
    _, u = np.linalg.eigh(h4)
    R = projector(u[:, 2])
    four = np.eye(4)
    pgroup = np.diag([1.0, 1.0, 0.0, 0.0])
    other = np.diag(four[2])
    F = np.eye(4) - 2 * pgroup
    derivative = 1j * np.trace(F @ R @ F @ (h4 @ other - other @ h4))
    joining = sum(2 * np.trace(R @ np.diag(four[k]) @ h4 @ other).imag for k in (0, 1))
    assert abs(derivative - 2 * joining) < 1e-13 and abs(joining) > 1e-4
    result["cluster_check"] = dict(sum_of_edges=joining, probability_derivative=derivative.real)
    control = {}
    for name, interaction in [("offset_mirror", [-8, -8, 0]), ("asymmetric", [-8, 0.5, -0.5])]:
        rr, j = selected_ring_state(interaction)
        control[name] = dict(physical_current=j, W_tightW_negativity=witness_values(rr, 3))
    result["controls"] = control
    assert np.allclose(
        control["offset_mirror"]["W_tightW_negativity"], [0.2248, 0.2746, 0.5874], atol=5e-5
    )
    for _ in range(64):
        a = rng.normal(size=(9, 3)) + 1j * rng.normal(size=(9, 3))
        rr = a @ a.conj().T
        witness_values(rr / np.trace(rr), 3)
    result["random_witness_tests"] = 64
    result["gap_count_at_rounded_gap"] = int(8 * math.log(120) / 0.00126**2) + 1
    return result


if __name__ == "__main__":
    with warnings.catch_warnings(record=True) as w:
        data = verify()
        data["warnings"] = [str(x.message) for x in w]
    data["status"] = "passed"
    Path(__file__).with_name("checks-replayed.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(data, indent=2))
