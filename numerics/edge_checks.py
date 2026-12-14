"""Verify the sign and strength of the stationary block current in Secs. II and III
and SM S1. The receiving block is the first index. The direct transmon check uses
the paper's signed Y quadrature and includes trials with zero score.
"""

import argparse
import json
import numpy as np


def proj(vector):
    """Form a rank-one density matrix or projector.

    Args:
        vector: Normalized complex ket.

    Returns:
        Outer product in its input basis.
    """
    return np.outer(vector, vector.conj())


def marginal(rho, n, side):
    """Trace the other species out of the A-major product basis.

    Args:
        rho: Joint density matrix.
        n: Local dimension on each side.
        side: Side to retain, 0 for A or 1 for B.

    Returns:
        Density matrix on the retained side.
    """
    joint = rho.reshape(n, n, n, n)
    return np.trace(joint, axis1=1 - side, axis2=3 - side)


def dark_frame():
    """Return the oriented real frame of the paired dark states, with x cross y = v."""
    v = np.array([1, 2, 3]) / np.sqrt(14)
    x = np.array([2, -1, 0]) / np.sqrt(5)
    return v, x, np.cross(v, x)


def dark_checks():
    """Check the decoded operator identity of Eq. (18) and conjugate currents.

    Returns:
        Operator-norm residual and signed results at eta=1 and eta=1/8.
    """
    n = 3
    basis = np.eye(n)
    v, x, y = dark_frame()
    joint_h = proj(np.diag(v).ravel())
    p = [np.kron(proj(a), basis) for a in basis]
    coupling = p[0] @ joint_h @ p[1]
    edge_observable = (coupling - coupling.conj().T) / 1j
    decode = np.zeros((9, 9))
    for a in range(n):
        for b in range(n):
            decode[n * a + (b - a) % n, n * a + b] = 1
    y_sm = 1j * (np.outer(basis[0], basis[1]) - np.outer(basis[1], basis[0]))
    local = np.kron(y_sm, proj(basis[0]))
    residual = np.linalg.norm(decode @ edge_observable @ decode.T + v[0] * v[1] * local, 2)
    assert residual < 1e-13
    pos = proj(np.diag((x + 1j * y) / np.sqrt(2)).ravel())
    examples = []
    for eta in (1.0, 1 / 8):
        rho = eta * pos + (1 - eta) * np.eye(9) / 9
        results = []
        for state in [rho, rho.conj()]:
            for s in (0, 1):
                assert np.allclose(
                    marginal(rho, n, s), marginal(state, n, s), atol=1e-13, rtol=0
                )
            assert np.linalg.norm(state @ joint_h - joint_h @ state, 2) < 1e-13
            current = 2 * np.trace(state @ coupling).imag
            mean = np.trace(decode @ state @ decode.T @ local).real
            assert abs(current + v[0] * v[1] * mean) < 1e-13
            results.append(dict(J_over_Delta=current, unconditioned_SM_Y_score=mean))
        assert abs(results[0]["J_over_Delta"] - eta * 3 / (7 * np.sqrt(14))) < 1e-13
        assert abs(results[0]["J_over_Delta"] + results[1]["J_over_Delta"]) < 1e-13
        examples.append(dict(eta=eta, signs=results))
    return dict(operator_norm_residual=residual, examples=examples)


def operators(interaction, t_a, t_b, phi_a, phi_b):
    """Build the uniform ring operators in Sec. IV A.

    Args:
        interaction: Energies indexed by (b-a) modulo the ring length.
        t_a: Signed hopping coefficient for A.
        t_b: Signed hopping coefficient for B.
        phi_a: Total twist on A in radians.
        phi_b: Total twist on B in radians.

    Returns:
        Joint Hamiltonian, balanced flux-current operator and interaction matrix.
    """
    n = len(interaction)
    shift = np.roll(np.eye(n), 1, axis=0)
    hop_a = -t_a * np.exp(1j * phi_a / n) * shift
    hop_b = -t_b * np.exp(1j * phi_b / n) * shift
    ta = np.kron(hop_a, np.eye(n))
    tb = np.kron(np.eye(n), hop_b)
    coupling = np.diag([interaction[(b - a) % n] for a in range(n) for b in range(n)])
    return (
        ta + tb + ta.conj().T + tb.conj().T + coupling,
        (ta + tb - ta.conj().T - tb.conj().T) / (2j * n),
        coupling,
    )


def entropy(rho):
    """Compute von Neumann entropy in nats.

    Args:
        rho: Positive density matrix of unit trace.

    Returns:
        Entropy with zero eigenvalues omitted from the logarithm.
    """
    w = np.linalg.eigvalsh(rho)
    return -(w[w > 0] * np.log(w[w > 0])).sum()


def table_i():
    """Rebuild the three matched stationary preparations of Appendix A 4 e.

    The Hamiltonian is in units of Delta. The current uses the state before
    the pulse; the probability derivative uses the commutator after the pulse.
    All level numbers in the output follow the paper (1, 2, 3).
    """
    v, x, y = dark_frame()
    joint = np.eye(9)
    paired = joint[:, [0, 4, 8]]
    h = proj(paired @ v)
    blocks = [np.kron(proj(ket), np.eye(3)) for ket in np.eye(3)]
    flip = joint - 2 * blocks[0]
    lam = 0.94 / 9
    background = lam * joint + 0.04 * proj(joint[2]) + 0.02 * proj(joint[3])
    marginal_a = np.array([53, 50, 47]) / 150
    marginal_b = np.array([50, 47, 53]) / 150

    # Each perturbation splits two background eigenvalues by +/-0.02.
    spectrum = np.sort(lam + np.array([-0.02, 0, 0, 0, 0, 0, 0.02, 0.02, 0.04]))
    joint_entropy = -spectrum @ np.log(spectrum)
    reference_resources = [
        0.04,
        entropy(background) - joint_entropy,
        -marginal_a @ np.log(marginal_a) - marginal_b @ np.log(marginal_b) - joint_entropy,
        spectrum @ spectrum,
    ]
    cases = (
        ("uncoupled_12_23", joint[1], joint[5], 1, 0),
        ("paired_plus", paired @ x, paired @ y, 1, 1),
        ("paired_minus", paired @ x, paired @ y, -1, -1),
    )
    rows = []
    tol = 1e-13
    for name, u, w, coherence_sign, current_sign in cases:
        rho = background + 0.02j * coherence_sign * (np.outer(w, u) - np.outer(u, w))
        a, b = marginal(rho, 3, 0), marginal(rho, 3, 1)
        pinched = sum(p @ rho @ p for p in blocks)
        post = flip @ rho @ flip
        j = float(2 * np.trace(rho @ blocks[0] @ h @ blocks[1]).imag)
        slope = float((-1j * np.trace(blocks[1] @ (h @ post - post @ h))).real)
        imaginarity = float(np.linalg.svd(rho - rho.conj(), compute_uv=False).sum() / 2)
        coherence = float(entropy(pinched) - entropy(rho))
        mutual = float(entropy(a) + entropy(b) - entropy(rho))
        purity = float(np.trace(rho @ rho).real)
        residual = float(np.linalg.norm(h @ rho - rho @ h))
        for actual, expected in (
            (rho, rho.conj().T), (np.trace(rho), 1), (np.linalg.eigvalsh(rho), spectrum),
            (residual, 0), (a, np.diag(marginal_a)), (b, np.diag(marginal_b)),
            (pinched, background), (marginal(post, 3, 0), a), (marginal(post, 3, 1), b),
            ([imaginarity, coherence, mutual, purity], reference_resources),
            (j, current_sign * 0.04 * np.prod(v)), (slope, 2 * j),
        ):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=tol, err_msg=name)
        if not purity < 1 / 8:
            raise ValueError(f"{name}: the Appendix A 4 e separability certificate failed")
        rows.append(dict(
            preparation=name, J_1_from_2_over_Delta=j, level2_initial_slope_in_Delta_over_hbar=slope,
            imag_rho_22_11=float(rho[4, 0].imag), I_K=imaginarity, C_spec_nats=coherence,
            mutual_information_nats=mutual, purity=purity, stationarity_residual_over_Delta=residual,
        ))
    return dict(
        reference="Table I; Appendix A 4 e; Proposition III.1",
        level_labels="paper levels 1, 2, 3 in the common product basis",
        preflip_edge={"source_A_level": 2, "destination_A_level": 1},
        flipped_A_level=1, monitored_pre_pulse_A_level=2,
        marginal_A_diagonal=marginal_a.tolist(), marginal_B_diagonal=marginal_b.tolist(),
        separability_certificate="Trace(rho^2) <= 1/8 for these two-qutrit states",
        absolute_check_tolerance=tol, rows=rows,
    )


def gibbs_bound():
    """Compare global and edge-only bounds on dephasing entropy gain.

    Returns:
        Gibbs current magnitude, both coupling norms, bounds and measured entropy gain.
    """
    h, _, interaction = operators([-8, 0.5, -0.5], 1, -1, 0.2, 0)
    w, u = np.linalg.eigh(h)
    boltz = np.exp(-(w - w.min()) / 20)
    rho = (u * (boltz / boltz.sum())) @ u.conj().T
    weights, eigenvectors = np.linalg.eigh(marginal(rho, 3, 0))
    assert np.diff(weights).min() > 0.003
    blocks = [np.kron(proj(v), np.eye(3)) for v in eigenvectors.T]
    dephased = sum(p @ rho @ p for p in blocks)
    strength = np.linalg.norm(interaction, 2)
    bounds = []
    for a, b in [(0, 1), (1, 2), (2, 0)]:
        x = blocks[a] @ interaction @ blocks[b]
        edge_norm = np.linalg.norm(x, 2)
        assert abs(edge_norm - np.sqrt(64 + 0.75) / 3) < 1e-10
        j = 2 * np.trace(rho @ x).imag
        bounds.append(
            [abs(j), edge_norm, j * j / (2 * strength**2), j * j / (2 * edge_norm**2)]
        )
    np.testing.assert_allclose(bounds, [bounds[0]] * 3, atol=1e-12)
    abs_j, edge_norm, global_bound, local_bound = bounds[0]
    cspec = entropy(dephased) - entropy(rho)
    assert global_bound < local_bound < cspec
    return dict(
        abs_J=abs_j,
        full_norm=strength,
        edge_norm=edge_norm,
        global_bound=global_bound,
        edge_bound=local_bound,
        improvement=local_bound / global_bound,
        C_spec=cspec,
    )


def sizes():
    """Test the current in resolved chiral branches on rings of size 3 through 8.

    Returns:
        Maximum absolute spectral-block current for each finite size.
    """
    results = {}
    for n in range(3, 9):
        interaction = np.zeros(n)
        interaction[[0, 1, -1]] = [-8, 0.7, -0.3]
        h, particle_current, _ = operators(interaction, 1, 1, 0, np.pi)
        e, u = np.linalg.eigh(h)
        assert abs(e[0] - e[1]) < 1e-11 and e[2] - e[1] > 1e-6
        doublet = u[:, :2]
        j, basis = np.linalg.eigh(doublet.conj().T @ particle_current @ doublet)
        assert j[0] < 0 < j[1]
        state = doublet @ basis[:, 1]
        weights, v = np.linalg.eigh(marginal(proj(state), n, 0))
        # All occupied weights are resolved for these specific branch members.
        assert weights[0] > 1e-10 and np.diff(weights).min() > 1e-9
        projected_states = np.stack([np.kron(proj(z), np.eye(n)) @ state for z in v.T], axis=1)
        currents = 2 * (projected_states.conj().T @ h @ projected_states).imag
        assert np.max(abs(currents.sum(axis=1))) < 1e-11
        results[str(n)] = float(np.max(abs(currents)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table-i", action="store_true", help="Reconstruct the three rows of Table I.")
    if parser.parse_args().table_i:
        result = table_i()
    else:
        result = dict(dark=dark_checks(), gibbs=gibbs_bound(), size_scan=sizes())
    print(json.dumps(result, indent=2, allow_nan=False))
