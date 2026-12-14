"""Reproduce the position-snapshot and independent-frame examples of Sec. V,
Eq. (29), Appendix D 5 and SM S2 E-F. The site order is 3*a+b, r=(b-a) mod 3, and t_A=hbar=k_B=1.
Fourier_edges is the historical result-field name for fixed momentum edges. Only
resolved complete marginal eigenspaces define a block current.
"""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.stats import beta

from support.statistics.generators.marginal_groups import TRIANGLE_TOLERANCE, weight_groups


IDS = np.arange(3)
K = 2 * np.pi * IDS / 3
F = np.exp(1j * np.outer(IDS, K)) / np.sqrt(3)
V = np.array([-8.0, -1.0, -0.5])
T_B_SNAPSHOT = 0.7  # In units of t_A, for the Sec. V snapshots.
REL = (IDS[None, :] - IDS[:, None]) % 3
EYE = np.eye(3)
Q = [np.kron(np.outer(z, z.conj()), EYE) for z in F.T]
EDGES = [(0, 1), (1, 2), (2, 0)]
DEGENERACY_TOLERANCE = TRIANGLE_TOLERANCE
PHYSICS_POINTS = ((0, 1), (1, 1), (2, 0))
SEED = 20261118021
PAIR = [np.column_stack([np.kron(F[:, m], F[:, (s - m) % 3]) for m in IDS]) for s in IDS]


def close(left, right, tol=2e-12):
    """Check an identity against a maximum absolute tolerance.

    Args:
        left: First scalar or array.
        right: Comparison scalar or array.
        tol: Maximum permitted absolute discrepancy.

    Returns:
        Largest absolute residual.
    """
    residual = float(np.max(np.abs(np.asarray(left) - np.asarray(right))))
    if not np.isfinite(residual) or residual > tol:
        raise ValueError(f"cross-check discrepancy {residual:.12g}")
    return residual


def site(phi, v=V, nonuniform=0.0):
    """Build the Sec. V periodic ring with t_A=1, t_B/t_A=0.7 and phi_B=0.

    Args:
        phi: Total A-loop Peierls phase in radians. Each forward hop carries exp(+i*phi/3).
        v: Displacement energies for r=0,1,2.
        nonuniform: Strength of a zero-mean bond-amplitude perturbation.

    Returns:
        9 by 9 joint Hamiltonian in hopping units.
    """

    def bonds(amp, flux, offsets):
        """Build one species' hopping terms on the three cyclic bonds.

        Args:
            amp: Mean signed hopping.
            flux: Total flux in radians.
            offsets: Amplitude corrections in forward-bond order.

        Returns:
            Hermitian hopping matrix on the three sites.
        """
        h = np.zeros((3, 3), complex)
        for a in IDS:
            h[(a + 1) % 3, a] = -(amp + offsets[a]) * np.exp(1j * flux / 3)
        return h + h.conj().T

    offsets = np.array([nonuniform, 0.0, -nonuniform])
    return (
        np.kron(bonds(1.0, phi, offsets), EYE)
        + np.kron(EYE, bonds(T_B_SNAPSHOT, 0.0, offsets[::-1]))
        + np.diag(v[REL].ravel())
    )


def sectors(phi, v=V):
    """Construct the three translation sectors of the clean Sec. V ring independently.

    The B hopping is t_B/t_A=0.7 with zero B phase. Uniform bonds preserve translations.

    Args:
        phi: Total A-loop Peierls phase in radians.
        v: Interaction energies by displacement.

    Returns:
        Three 3 by 3 matrices ordered by total momentum.
    """
    coeff = np.exp(1j * np.outer(K, IDS)) @ v / 3
    return [
        np.diag(-2 * np.cos(K - phi / 3) - 2 * T_B_SNAPSHOT * np.cos(K[s] - K))
        + coeff[(IDS[:, None] - IDS[None, :]) % 3]
        for s in IDS
    ]


def thermal(h, temp):
    """Form the canonical Gibbs density matrix including the zero-temperature limit.

    Args:
        h: Hermitian Hamiltonian in site units.
        temp: Nonnegative temperature in hopping units.

    Returns:
        Normalized state; at zero temperature the ground eigenspace is equally
        populated.
    """
    if not np.isfinite(temp) or temp < 0:
        raise ValueError("Temperature must be finite and nonnegative.")
    # Subtract a scalar before diagonalization so an arbitrary energy origin
    # cannot enlarge the tolerance used to resolve the ground-state multiplet.
    energy, state = np.linalg.eigh(h - h[0, 0].real * np.eye(len(h)))
    if temp == 0:
        tolerance = 64 * np.finfo(float).eps * np.ptp(energy)
        weights = energy - energy[0] <= tolerance
    else:
        weights = np.exp(-(energy - energy[0]) / temp)
    return (state * (weights / weights.sum())) @ state.conj().T


def current(rho, h, first, second):
    """Evaluate the signed flow into the first subspace from the second.

    Args:
        rho: Joint density matrix.
        h: Hamiltonian in the same basis.
        first: Destination projector.
        second: Source projector.

    Returns:
        Twice the imaginary trace in energy units.
    """
    return float(2 * np.trace(rho @ first @ h @ second).imag)


def scores(v):
    """Construct the position-diagonal weights of Eq. (29).

    Args:
        v: Displacement energies V(0), V(1), V(2).

    Returns:
        Three scores w_r yielding the oriented mean when averaged over positions.
    """
    return np.sqrt(3) * (np.roll(v, 1) - np.roll(v, -1)) / 9


def spectral_groups(eigenvalues):
    """Group marginal eigenvalues and list the highest-weight block first."""
    groups = weight_groups(eigenvalues, DEGENERACY_TOLERANCE)
    return [np.asarray(group, dtype=int) for group in reversed(groups)]


def physics(phi, temp, v=V, nonuniform=0.0):
    """Compare the position signal, fixed momentum edges and complete blocks.

    Args:
        phi: Total A flux in radians.
        temp: Temperature in hopping units.
        v: Displacement interaction energies.
        nonuniform: Amplitude of nonuniform hopping; zero selects the translation-invariant
            checks.

    Returns:
        Observables and numerical residuals, followed by the joint Gibbs state.
    """
    h = site(phi, v, nonuniform)
    rho = thermal(h, temp)
    reduced = np.einsum("abcb->ac", rho.reshape(3, 3, 3, 3))
    pop = np.diag(F.conj().T @ reduced @ F).real
    g = reduced[1, 0]
    eig, basis = np.linalg.eigh(reduced)
    blocks = []
    for group in spectral_groups(eig):
        block = basis[:, group]
        blocks.append(np.kron(block @ block.conj().T, EYE))
    edge = [current(rho, h, Q[a], Q[b]) for a, b in EDGES]
    true = [[current(rho, h, a, b) for b in blocks] for a in blocks]
    probabilities = np.bincount(REL.ravel(), weights=rho.diagonal().real)
    result = dict(
        phi_A=phi,
        temperature=temp,
        Fourier_edges=edge,
        p_k=pop.tolist(),
        block_ranks=[round(np.trace(z).real / 3) for z in blocks],
        complete_currents=true,
        minimum_p_gap=float(min(np.diff(np.sort(pop)))),
        minimum_energy_gap_above_ground=float(np.diff(np.linalg.eigvalsh(h))[0]),
        snapshot=float(scores(v) @ probabilities),
        P=probabilities.tolist(),
        stationarity_residual=float(np.linalg.norm(h @ rho - rho @ h)),
    )
    if not nonuniform:
        sector_h = sectors(phi, v)
        joined = sum(z @ b @ z.conj().T for z, b in zip(PAIR, sector_h))
        result["sector_matrix_error"] = close(joined, h)
        # One full partition function, including all three sector weights.
        reference_energy = sector_h[0][0, 0].real
        sector_spectra = [np.linalg.eigh(b - reference_energy * EYE) for b in sector_h]
        energy_min = min(e[0] for e, _ in sector_spectra)
        bandwidth = max(e[-1] for e, _ in sector_spectra) - energy_min
        tolerance = 64 * np.finfo(float).eps * bandwidth
        blocks_th = []
        for energies, vectors in sector_spectra:
            offsets = energies - energy_min
            weights = offsets <= tolerance if temp == 0 else np.exp(-offsets / temp)
            blocks_th.append((vectors * weights) @ vectors.conj().T)
        normalization = sum(z.trace() for z in blocks_th).real
        result["sector_thermal_error"] = close(
            sum(z @ r @ z.conj().T for z, r in zip(PAIR, blocks_th)) / normalization, rho
        )
        result["sector_edge_error"] = close(
            [
                sum(2 * (b[a, c] * r[c, a]).imag for b, r in zip(sector_h, blocks_th))
                / normalization
                for a, c in EDGES
            ],
            edge,
        )
        result["snapshot_error"] = close(edge, result["snapshot"])
        result["bond_quadrature_error"] = close(pop, 1 / 3 + 2 * np.real(g * np.exp(-1j * K)))
        if len(blocks) == 3:
            order = list(np.argsort(-pop))
            result["block_edge_error"] = close(
                [true[order.index(a)][order.index(b)] for a, b in EDGES], edge
            )
        else:
            result["two_block_null_error"] = close(true, 0)
    return result, rho


def ramp():
    """Test preparation with a five-unit interaction ramp at finite flux.

    Returns:
        DOP853 and midpoint fidelities, sampled minimum gap and lifetime estimates.
    """
    h0 = site(2.0, 0 * V)
    interaction = np.diag(V[REL].ravel())
    psi0 = np.linalg.eigh(h0)[1][:, 0]
    target = np.linalg.eigh(h0 + interaction)[1][:, 0]

    def h_at(t):
        """Evaluate the Hamiltonian during the sinusoidal interaction ramp.

        Args:
            t: Time between zero and five, in hbar/t_A.

        Returns:
            Instantaneous site Hamiltonian in hopping units.
        """
        return h0 + np.sin(np.pi * t / 10) ** 2 * interaction

    sol = solve_ivp(
        lambda t, y: -1j * h_at(t) @ y, (0, 5), psi0, method="DOP853", rtol=1e-12, atol=1e-14
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    fidelity = abs(np.vdot(target, sol.y[:, -1])) ** 2
    values = {}
    for n in [400, 800]:
        psi = psi0
        for i in range(n):
            psi = expm(-1j * h_at((i + 0.5) * 5 / n) * 5 / n) @ psi
        values[str(n)] = abs(np.vdot(target, psi)) ** 2
    close(fidelity, values["800"], 5e-9)
    gaps = [np.linalg.eigvalsh(h_at(t)) for t in np.linspace(0, 5, 401)]
    return dict(
        duration=5,
        fidelity_dop853=fidelity,
        midpoint_fidelities=values,
        sampled_min_gap=min(e[1] - e[0] for e in gaps),
        points=401,
        required_lifetime_for_1pct_loss_in_hbar_per_t=-5 / np.log(0.99),
    )


def geometry_inputs():
    """Return the fitted Gaussian geometry and the four named perturbation inputs."""
    # log|V_r| = log(U)-c + c cos(k_r+alpha), c=2(R/xi)^2.
    mean, ac, bs = np.linalg.solve(
        np.column_stack([np.ones(3), np.cos(K), np.sin(K)]), np.log(-V)
    )
    c = np.hypot(ac, bs)
    alpha = np.arctan2(-bs, ac)
    xi = np.sqrt(2 / c)
    U = np.exp(mean + c)

    def potential(angle, width):
        """Evaluate the three displacement energies in the fitted Gaussian model.

        Args:
            angle: Relative twist angle in radians.
            width: Gaussian interaction width in ring-radius units.

        Returns:
            Energies V(r) in displacement order.
        """
        return -U * np.exp(-2 * (1 - np.cos(K + angle)) / width**2)

    close(potential(alpha, xi), V)
    corners = [
        potential(alpha + d * np.pi / 180, xi * f) for d in (-0.1, 0.1) for f in (0.995, 1.005)
    ]
    residual = max(np.max(abs(w - V)) for w in corners)
    inputs = [
        ("flux drift +0.02", 1.02, V, 0),
        ("nominal zero flux +0.02", 0.02, V, 0),
        ("nonuniform bonds 0.01", 1.0, V, 0.01),
        ("twist +0.1 deg and xi +0.5pct", 1.0, corners[-1], 0),
    ]
    return alpha, xi, U, residual, inputs


def geometry():
    """Infer the geometry and compute the historical readouts for its four perturbations."""
    alpha, xi, U, residual, inputs = geometry_inputs()
    scenarios = []
    for name, p, v, dh in inputs:
        result, _ = physics(p, 1, v, dh)
        scenarios.append(
            dict(
                case=name,
                snapshot=result["snapshot"],
                p_k=result["p_k"],
                complete_currents=result["complete_currents"],
                Fourier_edges=result["Fourier_edges"],
            )
        )
    return dict(
        alpha_degrees=np.degrees(alpha),
        xi_over_R=xi,
        U_over_t=U,
        largest_corner_V_change=residual,
        perturbations=scenarios,
    )


def scores_and_probabilities(h, rho):
    """Construct the independent local-quadrature measurements of SM S2 F.

    Args:
        h: Calibrated site Hamiltonian.
        rho: Joint density matrix before measurement.

    Returns:
        Per-setting sector, edge, axes, nine probabilities, scores and current
        coefficient.
    """
    entries = []
    for sector in IDS:
        for edge, (a, b) in enumerate(EDGES):
            # Oriented pair labels also define the + operator when a>b.
            def axes(z, w):
                """Construct signed X and Y on a two-mode subspace.

                Args:
                    z: First normalized mode ket.
                    w: Second orthogonal mode ket.

                Returns:
                    The two Hermitian quadratures using raising = ket(w)bra(z).
                """
                raising = np.outer(w, z.conj())
                return [raising + raising.conj().T, -1j * (raising - raising.conj().T)]

            a_ops = axes(F[:, a], F[:, b])
            b_ops = axes(F[:, (sector - a) % 3], F[:, (sector - b) % 3])
            hab = (PAIR[sector].conj().T @ h @ PAIR[sector])[a, b]
            coeffs = [hab.imag / 2, -hab.imag / 2, -hab.real / 2, -hab.real / 2]
            for (s, t), beta_weight in zip([(0, 0), (1, 1), (0, 1), (1, 0)], coeffs):
                ea, ua = np.linalg.eigh(a_ops[s])
                eb, ub = np.linalg.eigh(b_ops[t])
                basis = np.kron(ua, ub)
                prob = np.diag(basis.conj().T @ rho @ basis).real
                entries.append(
                    dict(
                        edge=edge,
                        sector=int(sector),
                        axes="XY"[s] + "XY"[t],
                        probs=prob,
                        score=np.rint(np.kron(ea, eb)),
                        coeff=beta_weight,
                    )
                )
    return entries


def counts_with_channel(rng, probabilities, n, loss, confusion):
    """Draw a fixed number of accepted outcomes after label-dependent losses.

    Args:
        rng: NumPy generator.
        probabilities: Probabilities over true native labels.
        n: Number of accepted shots, excluding losses.
        loss: Loss probability per label.
        confusion: Probability of cyclic misassignment among accepted outcomes.

    Returns:
        Integer counts of reported labels with sum n.
    """
    q = probabilities * (1 - loss)
    q /= q.sum()
    return rng.multinomial(n, (1 - confusion) * q + confusion * np.roll(q, 1))


def trial(phi=1, temp=1):
    """Run the seeded synthetic three-frame readout with explicit calibration.

    Args:
        phi: True total A flux in radians.
        temp: Preparation temperature in hopping units.

    Returns:
        Calibration counts, independent-frame estimates, intervals and resource budgets.
    """
    rng = np.random.default_rng(SEED)
    info, rho = physics(phi, temp)
    ideal_edge = info["Fourier_edges"][0]
    h = site(phi)
    basis_sets = scores_and_probabilities(h, rho)
    p_site = np.diag(rho).real
    calibration = []
    # Assume one stable, shared classical native post-rotation detector for all settings;
    # event-specific loss remains allowed. Label capacities cover full local readout.
    ncal = 30000
    loss = np.linspace(0.0001, 0.0005, 9)
    confusion = 0.00035
    for loss_i in loss:
        lost = int(rng.binomial(ncal, loss_i))
        wrong = int(rng.binomial(ncal - lost, confusion))
        calibration.append([ncal, lost, wrong])
    tail = 0.004 / 18

    def upper(k, n):
        """Compute a one-sided exact binomial upper confidence endpoint.

        Args:
            k: Number of observed events.
            n: Number of trials, positive.

        Returns:
            Upper bound using the enclosing per-cell tail allocation.
        """
        return 1.0 if k == n else beta.ppf(1 - tail, k + 1, n - k)

    loss_bound = max(upper(lost, n) for n, lost, _ in calibration)
    conf_bound = max(upper(wrong, n - lost) for n, lost, wrong in calibration)
    tv = loss_bound + conf_bound
    # Independent Ramsey design conditional on known local unwrapping branch, ideal probes.
    centers = V + np.array([0.005, -0.01, 0.005])
    ramsey_n = 1000000
    ramsey = rng.binomial(ramsey_n, (1 + np.sin(V - centers)) / 2)
    sine = 2 * ramsey / ramsey_n - 1
    sine_err = np.sqrt(2 * np.log(6 / 0.006) / ramsey_n)
    vhat = centers + np.arcsin(sine)
    eps_v = max(
        np.max(abs(np.arcsin(sine + sign * sine_err) - np.arcsin(sine))) for sign in [-1, 1]
    )
    w = scores(vhat)
    score_range = np.ptp(w)
    # 0.01 calibration, 0.01 snapshot, 0.01 all populations, 0.02 all three edges.
    ns, npop, nc = 50000, 40000, 140000
    positions = counts_with_channel(rng, p_site, ns, loss, confusion)
    rel_counts = np.bincount(REL.ravel(), weights=positions)
    snapshot = w @ rel_counts / ns
    snap_stat = score_range * np.sqrt(np.log(2 / 0.01) / (2 * ns))
    snap_sys = score_range * tv + 2 * np.sqrt(3) * eps_v / 9
    snapshot_width = snap_stat + snap_sys
    # Full native momentum-basis outcomes are ordered (m_A,m_B).
    kk = np.kron(F, F)
    mom_joint = np.diag(kk.conj().T @ rho @ kk).real
    momentum_counts = counts_with_channel(rng, mom_joint, npop, loss, confusion)
    pop = momentum_counts.reshape(3, 3).sum(axis=1) / npop
    pop_stat = np.sqrt(np.log(6 / 0.01) / (2 * npop))
    pop_width = pop_stat + tv
    cal_sets = scores_and_probabilities(site(phi, vhat), rho)
    corr = np.zeros(3)
    coeff_sq = np.zeros(3)
    coeff_abs = np.zeros(3)
    exact = np.zeros(3)
    raw = []
    for ref, est in zip(basis_sets, cal_sets):
        s, t = ref["sector"], ref["axes"]
        edge = ref["edge"]
        obs = counts_with_channel(rng, ref["probs"], nc, loss, confusion)
        corr[edge] += est["coeff"] * (obs @ ref["score"]) / nc
        exact[edge] += ref["coeff"] * (ref["probs"] @ ref["score"])
        coeff_sq[edge] += est["coeff"] ** 2
        coeff_abs[edge] += abs(est["coeff"])
        raw.append(dict(edge=edge, sector=s, axes=t, counts=obs.tolist()))
    close(exact, info["Fourier_edges"])
    corr_stat = np.sqrt(2 * np.log(6 / 0.02) * coeff_sq / nc)
    # Calibrating the complex V Fourier coefficient contributes at most eps_V:
    # sum_K 2 |rho_ba(K)| <= sum_K (rho_aa+rho_bb) <= 1.
    corr_width = corr_stat + 2 * coeff_abs * tv + eps_v
    if not (
        abs(snapshot - ideal_edge) < snapshot_width
        and snapshot > snapshot_width
        and min(np.diff(np.sort(pop))) > 2 * pop_width
        and np.max(abs(corr - exact) - corr_width) < 0
        and np.min(corr - corr_width) > 0
    ):
        raise ValueError("Synthetic sign, gap or simultaneous-coverage acceptance failed")
    # Equal-sized independent frames with arbitrary dependence inside one frame.
    # With probability .2 every unit shares one categorical outcome. Otherwise
    # units are independent. Each marginal reproduces the accepted distribution.
    nframe, units, common_probability = 5000, 10, 0.2
    unit_prob = p_site * (1 - loss)
    unit_prob /= unit_prob.sum()
    unit_prob = (1 - confusion) * unit_prob + confusion * np.roll(unit_prob, 1)
    frame_counts = rng.multinomial(units, unit_prob, size=nframe)
    shared = rng.random(nframe) < common_probability
    frame_counts[shared] = units * rng.multinomial(1, unit_prob, size=shared.sum())
    native_scores = w[REL.ravel()]
    frame_means = frame_counts @ native_scores / units
    frame_halfwidth = score_range * np.sqrt(np.log(2 / 0.01) / (2 * nframe)) + snap_sys
    frame_record = dict(
        frames=nframe,
        units_per_frame=units,
        common_probability=common_probability,
        shared_realizations=int(shared.sum()),
        mean=frame_means.mean(),
        design_variance_inflation=1 + (units - 1) * common_probability,
        observed_frame_standard_error=frame_means.std(ddof=1) / np.sqrt(nframe),
        confidence_interval=[
            frame_means.mean() - frame_halfwidth,
            frame_means.mean() + frame_halfwidth,
        ],
        accepted_counts_per_native_label=frame_counts.sum(axis=0).tolist(),
        independent_frames_assumed=True,
    )
    return dict(
        true_phi=phi,
        seed=SEED,
        calibration_per_native_label=ncal,
        calibration_columns=["attempts", "lost", "wrong_among_accepted"],
        calibration=calibration,
        loss_upper=loss_bound,
        confusion_upper=conf_bound,
        tv_upper=tv,
        ramsey_attempts_per_interaction=ramsey_n,
        ramsey_successes=ramsey.tolist(),
        ramsey_centers=centers.tolist(),
        calibrated_V=vhat.tolist(),
        eps_V=eps_v,
        positions=positions.tolist(),
        relative_counts=rel_counts.tolist(),
        n_position=ns,
        snapshot=snapshot,
        snapshot_stat=snap_stat,
        snapshot_sys=snap_sys,
        snapshot_CI=[snapshot - snapshot_width, snapshot + snapshot_width],
        n_momentum=npop,
        native_momentum_counts=momentum_counts.tolist(),
        observed_p=pop.tolist(),
        p_simultaneous_halfwidth=pop_width,
        minimum_gap_lower=min(np.diff(np.sort(pop))) - 2 * pop_width,
        n_per_correlator_setting=nc,
        correlators=raw,
        correlator_estimates=corr.tolist(),
        correlator_halfwidths=corr_width.tolist(),
        correlator_edge0_CI=[corr[0] - corr_width[0], corr[0] + corr_width[0]],
        balance_abs_upper=max(
            abs(corr - np.roll(corr, 1)) + corr_width + np.roll(corr_width, 1)
        ),
        balanced_stationary_target=info["stationarity_residual"],
        maximum_tv_for_positive_observed_snapshot=(
            snapshot - snap_stat - 2 * np.sqrt(3) * eps_v / 9
        )
        / score_range,
        maximum_tv_for_resolved_observed_gaps=min(np.diff(np.sort(pop))) / 2 - pop_stat,
        maximum_additional_correlator_setting_TV=min((corr - corr_width) / (2 * coeff_abs)),
        maximum_additional_per_mode_population_bias=min(np.diff(np.sort(pop))) / 2 - pop_width,
        independent_frame_illustration=frame_record,
        controls=dict(
            twisted_or_drifting_axes="conditional on calibrated rotation operators",
            high_loss_snapshot_sign_margin=snapshot
            - snap_stat
            - score_range * 0.03
            - 2 * np.sqrt(3) * eps_v / 9,
        ),
        minimum_independent_frames_for_positive_lower_bound_at_design_mean=int(
            np.floor(score_range**2 * np.log(2 / 0.01) / (2 * (ideal_edge - snap_sys) ** 2))
        )
        + 1,
    )


def native(obj):
    """Convert a NumPy scalar so the numerical record can be serialized.

    Args:
        obj: NumPy scalar passed by the JSON encoder.

    Returns:
        Equivalent native Python scalar.
    """
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def main():
    """Write the parameter cases, preparation, geometry and synthetic trial to JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("triangle-results.json")
    )
    args = ap.parse_args()
    points = [physics(phi, t)[0] for phi, t in PHYSICS_POINTS]
    result = dict(
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python=sys.version,
        platform=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        units="t_A=hbar=k_B=1; k_m=2pi m/3; destination first; V=(-8,-1,-0.5), t_B=0.7, phi_B=0",
        physics=points,
        ramp=ramp(),
        geometry=geometry(),
        protocol=trial(),
        warnings=[
            "Synthetic calibration and readouts, ideal rotation axes, independent accepted trials; no hardware data.",
            "Exact translation and stationarity are model prerequisites for the strongest interpretation.",
            "Calibration confidence is conditional on stable, classically diagonal response and valid Ramsey branch.",
        ],
    )
    args.output.write_text(
        json.dumps(result, indent=2, default=native, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("PASS", args.output)


if __name__ == "__main__":
    main()
