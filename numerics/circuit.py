"""Simulate the two-transmon phase-flip experiment of Sec. III and SM S2 C. Paper
levels 1, 2, 3 correspond to hardware digits 0, 1, 2. A is the leading tensor
factor; digit 3 models leakage. Ideal evolution uses angle Delta*t/hbar, gate
durations use microseconds, and current is reported in units of Delta.
"""

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
from scipy.linalg import expm
from scipy.stats import binom


OUT = Path(__file__).resolve().parent
I = np.eye(3)
DIGITS = np.arange(3)
F = np.exp(2j * np.pi * np.outer(DIGITS, DIGITS) / 3) / np.sqrt(3)
CZINV = np.diag(np.exp(-2j * np.pi * np.outer(DIGITS, DIGITS).ravel() / 3))
V = np.array([1.0, 2.0, 3.0]) / np.sqrt(14)
X = np.array([2.0, -1.0, 0.0]) / np.sqrt(5)
Y = np.cross(V, X)
BRIGHT = np.diag(V).ravel()
H = np.outer(BRIGHT, BRIGHT)
KICK = np.diag([-1.0, 1.0, 1.0])
LEVEL = np.kron(np.diag([0.0, 1.0, 0.0]), I)


def projector(psi):
    """Form the pure-state outer product.

    Args:
        psi: Complex amplitudes in the working basis.

    Returns:
        Matrix with entries psi[i] times conjugate(psi[j]).
    """
    return np.outer(psi, psi.conj())


def adjacent_rotation(i, angle):
    """Rotate a pair of neighboring hardware levels on one transmon.

    Args:
        i: Lower hardware digit, 0 or 1.
        angle: Rotation angle in radians; the lower input gains positive upper amplitude.

    Returns:
        Real plane rotation embedded in a three-level unitary.
    """
    u = I.astype(complex)
    u[i : i + 2, i : i + 2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    return u


def prepare_vector(v):
    """Prepare a normalized qutrit vector from hardware digit 0.

    Args:
        v: Three complex amplitudes in hardware order.

    Returns:
        Unitary with v as its first column.
    """
    mags = np.abs(v)
    r01 = adjacent_rotation(0, np.arctan2(np.linalg.norm(mags[1:]), mags[0]))
    r12 = adjacent_rotation(1, np.arctan2(mags[2], mags[1]))
    return np.diag(np.exp(1j * np.angle(v))) @ r12 @ r01


def local_gates(u, side):
    """Factor a qutrit unitary into native rotations in execution order.

    Args:
        u: 3 by 3 target unitary.
        side: Site 0 for A or 1 for B.

    Returns:
        Chronological (site, kind, unitary) tuples including the virtual frame.
    """
    a = u.astype(complex).copy()
    rotations = []
    for col in range(2):
        for row in range(2, col, -1):
            if abs(a[row, col]) < 1.0e-13:
                continue
            p, q = a[row - 1 : row + 1, col]
            norm = np.hypot(abs(p), abs(q))
            rotation = I.astype(complex)
            rotation[row - 1 : row + 1, row - 1 : row + 1] = [
                [p.conjugate() / norm, q.conjugate() / norm],
                [-q / norm, p / norm],
            ]
            a = rotation @ a
            rotations.append((side, "rotation", rotation.conj().T))
    assert np.max(abs(a - np.diag(np.diag(a)))) < 1e-12
    phases = np.diag(np.diag(a))
    gates = [(side, "frame", phases)] if np.max(abs(phases - I)) > 1e-13 else []
    return gates + rotations[::-1]


def shift(sign):
    """Compile the controlled sum or its inverse (SM S2 C). Eq. (18) uses its inverse.

    Args:
        sign: +1 adds A's digit to B modulo three; -1 subtracts it.

    Returns:
        Native gate list for S or its adjoint.
    """
    change = F.conj().T if sign == 1 else F
    return local_gates(change, 1) + [(2, "entangler", CZINV)] + local_gates(change.conj().T, 1)


def prep(sign):
    """Prepare one state of Eq. (6) with the corresponding current in Eq. (9).

    Args:
        sign: +1 or -1 selecting the sign of i*y in the dark-state amplitudes.

    Returns:
        Gate list mapping reset to the paired dark state.
    """
    c = (X + sign * 1j * Y) / np.sqrt(2)
    return local_gates(prepare_vector(c), 0) + shift(1)


def evolution(angle):
    """Compile evolution under the rank-one bright-state Hamiltonian.

    Args:
        angle: Dimensionless hold angle Delta*t/hbar.

    Returns:
        Native gates, up to a physically irrelevant global phase.
    """
    bright_rotation = prepare_vector(V)
    phase = np.diag([np.exp(-1j * angle / 3), 1.0, 1.0])
    # Four finite-field lines through (0,0). Each nonzero point lies on one.
    central = local_gates(phase, 0) + local_gates(phase, 1)
    for sign in (1, -1):
        central += shift(sign) + local_gates(phase, 1) + shift(-sign)
    return (
        shift(-1)
        + local_gates(bright_rotation.conj().T, 0)
        + central
        + local_gates(bright_rotation, 0)
        + shift(1)
    )


def matrix(gates):
    """Compose an ordered logical circuit with A as the leading index.

    Args:
        gates: Chronological gate tuples; site 2 denotes a joint gate.

    Returns:
        9 by 9 unitary acting on hardware digits 0 through 2.
    """
    u = np.eye(9)
    for side, _, gate in gates:
        joint = np.kron(gate, I) if side == 0 else np.kron(I, gate) if side == 1 else gate
        u = joint @ u
    return u


def reduce_state(rho, side, dim):
    """Trace out the partner of the selected subsystem.

    Args:
        rho: Joint matrix in A-major product order.
        side: Subsystem to keep, 0 for A or 1 for B.
        dim: Local dimension, 3 logical or 4 including leakage.

    Returns:
        Reduced density matrix on the specified side.
    """
    return np.trace(rho.reshape(dim, dim, dim, dim), axis1=1 - side, axis2=3 - side)


def distance(a, b):
    """Compute the trace distance used for marginal comparisons.

    Args:
        a: First Hermitian density matrix.
        b: Second density matrix in the same basis.

    Returns:
        Half the sum of absolute eigenvalues of the difference.
    """
    return np.abs(np.linalg.eigvalsh(a - b)).sum() / 2


def analytic(sign, angle):
    """Evaluate the ideal probability of paper block 2 after flipping block 1.

    Args:
        sign: Chirality +1 or -1; zero gives their equal mixture.
        angle: Hold angle Delta*t/hbar.

    Returns:
        Dimensionless probability in Fig. 2(b).
    """
    return (
        5 / 14 + 12 / 343 * (1 - np.cos(angle)) + sign * 6 / (7 * np.sqrt(14)) * np.sin(angle)
    )


def verify():
    """Check the ideal circuit against matrix exponentiation and the analytic slope.

    Returns:
        Maximum residuals on 65 angles for populations, stationarity and controls.
    """
    err = dict(
        unitary=0.0,
        population=0.0,
        marginal=0.0,
        stationary=0.0,
        no_kick=0.0,
        slope=0.0,
        mixture=0.0,
    )
    rho = {}
    for sign in (1, -1):
        psi = matrix(prep(sign))[:, 0]
        rho[sign] = projector(psi)
        assert (
            distance(rho[sign], projector(np.diag((X + sign * 1j * Y) / np.sqrt(2)).ravel()))
            < 2.0e-12
        )
    rho[0] = (rho[1] + rho[-1]) / 2
    pulse = np.kron(KICK, I)
    for angle in np.linspace(0, 2 * np.pi, 65):
        u = matrix(evolution(angle)) * np.exp(1j * angle / 3)
        err["unitary"] = max(err["unitary"], np.linalg.norm(u - expm(-1j * angle * H), 2))
        populations = []
        for sign, r in rho.items():
            for side in (0, 1):
                err["marginal"] = max(
                    err["marginal"],
                    distance(reduce_state(r, side, 3), np.diag([13, 10, 5]) / 28),
                )
            err["stationary"] = max(err["stationary"], np.linalg.norm(r @ H - H @ r))
            err["no_kick"] = max(err["no_kick"], distance(u @ r @ u.conj().T, r))
            after = pulse @ r @ pulse
            observed = np.trace(LEVEL @ u @ after @ u.conj().T).real
            populations.append(observed)
            slope = np.trace(LEVEL @ (-1j * (H @ after - after @ H))).real
            err["slope"] = max(err["slope"], abs(slope - sign * 6 / (7 * np.sqrt(14))))
            err["population"] = max(err["population"], abs(observed - analytic(sign, angle)))
        err["mixture"] = max(err["mixture"], abs(populations[2] - np.mean(populations[:2])))
    assert max(err.values()) < 2e-12
    return err


@dataclass(frozen=True)
class Model:
    """Store the modeled transmon settings for SM S2 C.

    Attributes:
        time_scale: Multiplier for exposure to relaxation and phase diffusion.
        pulse_us: Duration of a single local rotation in microseconds.
        leak: Probability of transfer from digit 2 to 3 per entangler per site.
        phase: Extra entangling phase on the hardware pair (2,2), in radians.
        prep_angle: Coherent preparation offset on A in radians.
        split: Dark-state splitting divided by the bright energy Delta.
        read_flip: Symmetric binary detector error probability.
        arm_bias: Additive detector offset with the preparation sign.
    """

    time_scale: float = 1.0
    pulse_us: float = 0.030
    leak: float = 0.002
    phase: float = 0.015
    prep_angle: float = 0.02
    split: float = 0.01
    read_flip: float = 0.02
    arm_bias: float = 0.002


@lru_cache(maxsize=256)
def relaxation(side, duration):
    """Build the local four-level Lindblad channel for a gate duration.

    Args:
        side: Transmon index 0 or 1, selecting its measured time constants.
        duration: Effective decay duration in microseconds.

    Returns:
        16 by 16 superoperator on row-major matrix entries.
    """
    t1a, t1b, t2a, t2b = ((45.0, 33.0, 36.0, 10.0), (58.0, 28.0, 76.0, 18.0))[side]
    channels = []
    for low, time in [(0, t1a), (1, t1b)]:
        collapse = np.zeros((4, 4))
        collapse[low, low + 1] = 1 / np.sqrt(time)
        channels.append(collapse)
    for low, rate in [(1, 1 / t2a - 0.5 / t1a), (2, 1 / t2b - 0.5 / t1a - 0.5 / t1b)]:
        channels.append(np.diag((np.arange(4) >= low) * np.sqrt(2 * rate)))
    gen = np.zeros((16, 16))
    for c in channels:
        n = c.T @ c
        gen += np.kron(c, c) - (np.kron(n, np.eye(4)) + np.kron(np.eye(4), n)) / 2
    return expm(gen * duration)


def local_channel(rho, superop, side):
    """Apply one site's channel while retaining correlations with its partner.

    Args:
        rho: 16 by 16 two-transmon density matrix.
        superop: 16 by 16 channel for one four-level site.
        side: Acted-on site, 0 for A or 1 for B.

    Returns:
        Joint density matrix after the local channel.
    """
    a = rho.reshape(4, 4, 4, 4)
    return (
        np.einsum("ikjl,jblc->ibkc", superop.reshape(4, 4, 4, 4), a)
        if side == 0
        else np.einsum("ikjl,ajbl->aibk", superop.reshape(4, 4, 4, 4), a)
    ).reshape(16, 16)


def apply_gates(rho, gates, model):
    """Propagate a joint state with the scheduled coherent and dissipative errors.

    Args:
        rho: Two-transmon state including digit 3.
        gates: Native gate tuples in chronological order.
        model: Model with phase, leakage and relaxation settings.

    Returns:
        Final normalized joint state on the 16-dimensional space.
    """
    idx = np.asarray([4 * a + b for a in DIGITS for b in DIGITS])
    for side, kind, g in gates:
        if side == 2:
            u = np.eye(16, dtype=complex)
            u[np.ix_(idx, idx)] = g
            u[10, 10] *= np.exp(-1j * model.phase)
            dt = 0.580
        else:
            one = np.eye(4, dtype=complex)
            one[:3, :3] = g
            u = np.kron(one, np.eye(4)) if side == 0 else np.kron(np.eye(4), one)
            dt = model.pulse_us if kind == "rotation" else 0.0
        rho = u @ rho @ u.conj().T
        for site in (0, 1):
            if dt * model.time_scale:
                rho = local_channel(rho, relaxation(site, dt * model.time_scale), site)
            if side == 2 and model.leak:
                k0 = np.diag([1.0, 1.0, np.sqrt(1 - model.leak), 1.0])
                k1 = np.zeros((4, 4))
                k1[3, 2] = np.sqrt(model.leak)
                rho = local_channel(rho, np.kron(k0, k0) + np.kron(k1, k1), site)
    assert abs(np.trace(rho) - 1) < 2.0e-12 and np.min(np.linalg.eigvalsh(rho)) > -2.0e-12
    return rho


def prepare_noisy(sign, model):
    """Propagate reset through the selected preparation and its coherent error.

    Args:
        sign: Dark-state preparation sign, +1 or -1.
        model: Transmon error model.

    Returns:
        Joint four-level-per-site density matrix before the flip.
    """
    rho = np.zeros((16, 16))
    rho[0, 0] = 1.0
    rho = apply_gates(rho, prep(sign), model)
    error = np.eye(4, dtype=complex)
    error[:3, :3] = adjacent_rotation(0, model.prep_angle)
    joint = np.kron(error, np.eye(4))
    return joint @ rho @ joint.conj().T


def simulate(sign, angle, kick, model):
    """Predict the binary block-2 report and the underlying joint state.

    Args:
        sign: Dark-state preparation sign.
        angle: Dimensionless hold angle Delta*t/hbar.
        kick: Whether to reverse the phase of block 1 on A.
        model: Transmon and detector error settings.

    Returns:
        Pair (reported probability, density matrix before detection).
    """
    rho = prepare_noisy(sign, model)
    # Initialization error is included in the prepared state. Splitting during each simulated hold.
    if kick:
        rho = apply_gates(rho, local_gates(KICK, 0), model)
    dark_x = np.diag(np.r_[X, 0.0]).ravel()
    u = np.eye(16, dtype=complex) + np.expm1(-1j * model.split * angle) * projector(dark_x)
    rho = apply_gates(u @ rho @ u.conj().T, evolution(angle), model)
    p = reduce_state(rho, 0, 4).diagonal()[1].real
    return (1 - 2 * model.read_flip) * p + model.read_flip + sign * model.arm_bias, rho


def timings(gates):
    """Count scheduled operations and estimate nominal serial duration.

    Args:
        gates: Chronological native gate list.

    Returns:
        Counts by gate kind and nominal duration in microseconds.
    """
    c = Counter(kind for _, kind, _ in gates)
    return dict(counts=dict(c), sequential_us=0.580 * c["entangler"] + 0.030 * c["rotation"])


def export_schedule():
    """Encode the native gate sequences for the archived circuit schedule.

    Returns:
        Stage-keyed gate records with sites, times and complex matrix components.
    """
    stages = {
        "prepare_plus": prep(1),
        "prepare_minus": prep(-1),
        "kick": local_gates(KICK, 0),
        "hold_zero": evolution(0),
        "hold_early": evolution(0.15),
        "hold_quarter": evolution(np.pi / 2),
    }
    data = {}
    for stage, gates in stages.items():
        rows = []
        for side, kind, unitary in gates:
            rows.append(
                dict(
                    site=("A", "B", "AB")[side],
                    gate=kind,
                    duration_us={"rotation": 0.030, "frame": 0.0, "entangler": 0.580}[kind],
                    real=unitary.real.round(14).tolist(),
                    imag=unitary.imag.round(14).tolist(),
                )
            )
        data[stage] = rows
    return data


def budgets(result):
    """Evaluate the conditional resource estimates in SM S2 B and C.

    Args:
        result: Observables from the illustrative noisy model in run().

    Returns:
        Per-task shot counts, counting margins and assumed systematic allowances.
    """
    read_risk = 0.04
    peak_n = 512
    peak_h = np.sqrt(np.log(2 / read_risk) / peak_n)
    slope_n, u = 10**6, 0.15
    # Simultaneous + and - intervals for differences of two Bernoulli means.
    h = np.sqrt(np.log(4 / read_risk) / slope_n)
    curvature = u * np.sqrt(10) / 28
    worst_edge = min(map(abs, result["finite_difference_currents"]))
    # On a good counting event, the data-dependent CI incurs h twice in planning.
    slope_budget = 2 * u * (worst_edge - curvature) - 2 * h
    tomo_n, dim = 10**6, 4
    tomo_h = 2 * np.sqrt(np.log(2 * 2 * dim**2 / read_risk) / tomo_n)
    tomo_radius = np.sqrt(10) * tomo_h
    drift_n = 200000
    drift_h = np.sqrt(np.log(4 / read_risk) / drift_n)
    biggest_drift = max(map(abs, result["no_kick_population_hold_drift"]))
    det_n = math.ceil(np.log(2 * 16 / 0.005) / (2 * 0.005**2))
    n_plus = np.arange(peak_n + 1)
    difference_threshold = peak_n * (peak_h + 0.02)
    p_plus, p_minus = result["kick_peak"]
    peak_power = np.dot(
        binom.pmf(n_plus, peak_n, p_plus),
        binom.cdf(np.ceil(n_plus - difference_threshold) - 1, peak_n, p_minus),
    )
    return dict(
        read_failure=read_risk,
        calibration_failure=0.01,
        peak=dict(
            shots_per_arm=peak_n,
            systematic_cap=0.02,
            halfwidth_stat=peak_h,
            modeled_mean_contrast=result["peak_contrast"],
            lower_bound_on_good_event=result["peak_contrast"] - 2 * peak_h - 0.02,
            exact_binomial_exclusion_probability=peak_power,
        ),
        early=dict(
            shots_per_arm_per_endpoint=slope_n,
            simultaneous_difference_halfwidth=h,
            curvature_J=curvature,
            max_systematic_population_difference_for_joint_sign=slope_budget,
            infinite_sample_systematic_threshold=2 * u * (worst_edge - curvature),
            actual_endpoint_difference_errors=[
                abs(analytic(s, u) - analytic(s, 0) - 2 * u * observed)
                for s, observed in zip((1, -1), result["finite_difference_currents"])
            ],
            illustrative_systematic_cap=0.02,
            joint_sign_design_margin_in_J=worst_edge - curvature - (2 * h + 0.02) / (2 * u),
        ),
        marginal=dict(
            levels=4,
            observables_per_side_per_arm=16,
            settings_per_arm=32,
            shots_per_setting=tomo_n,
            simultaneous_difference_halfwidth=tomo_h,
            trace_distance_radius=tomo_radius,
            assumed_trace_calibration_cap=0.005,
            zero_nominal_tomography_bias_upper=max(result["initial_marginal_trace_distances"])
            + 2 * tomo_radius
            + 0.005,
            upper_bound_on_good_event=max(result["initial_marginal_trace_distances"])
            + 2 * (tomo_radius + 0.005),
        ),
        no_kick=dict(
            shots_per_arm_per_endpoint=drift_n,
            systematic_difference_cap=0.004,
            max_local_drift_upper_on_good_event=biggest_drift + 2 * drift_h + 0.004,
        ),
        detector_calibration=dict(
            binary_cells=16,
            failure=0.005,
            cell_halfwidth=0.005,
            shots_per_cell=det_n,
            total_shots=det_n * 16,
        ),
    )


def run():
    """Evaluate the ideal circuit and each declared noisy control.

    Returns:
        Ideal residuals, gate durations, modeled readouts, budgets and provenance.
    """
    err = verify()
    nominal = Model()
    variants = {
        "illustrative": nominal,
        "ideal": Model(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "double_decoherence": replace(nominal, time_scale=2.0),
        "five_percent_leak_per_gate": replace(nominal, leak=0.05),
        "phase_0.15rad": replace(nominal, phase=0.15),
        "arm_drift_0.015": replace(nominal, arm_bias=0.015),
        "arm_drift_minus_0.015": replace(nominal, arm_bias=-0.015),
        "prep_0.15rad": replace(nominal, prep_angle=0.15),
        "splitting_0.15": replace(nominal, split=0.15),
        "read_flip_0.10": replace(nominal, read_flip=0.10),
    }
    observations = {}
    for tag, model in variants.items():
        populations = {}
        states = {}
        for sign in (1, -1):
            for u, kick in [
                (0, True),
                (0.15, True),
                (np.pi / 2, True),
                (0, False),
                (np.pi / 2, False),
            ]:
                p, rho = simulate(sign, u, kick, model)
                key = (sign, u, kick)
                populations[key] = p
                states[key] = rho
        marg = [
            distance(
                reduce_state(prepare_noisy(1, model), s, 4),
                reduce_state(prepare_noisy(-1, model), s, 4),
            )
            for s in (0, 1)
        ]
        observations[tag] = dict(
            parameters=vars(model),
            initial_marginal_trace_distances=marg,
            kick_peak=[populations[s, np.pi / 2, True] for s in (1, -1)],
            peak_contrast=populations[1, np.pi / 2, True] - populations[-1, np.pi / 2, True],
            finite_difference_currents=[
                (populations[s, 0.15, True] - populations[s, 0, True]) / 0.30 for s in (1, -1)
            ],
            no_kick_population_hold_drift=[
                populations[s, np.pi / 2, False] - populations[s, 0, False] for s in (1, -1)
            ],
            no_kick_joint_trace_drift=[
                distance(states[s, np.pi / 2, False], states[s, 0, False]) for s in (1, -1)
            ],
        )
    duration = {
        name: timings(g)
        for name, g in [
            ("prepare_plus", prep(1)),
            ("prepare_minus", prep(-1)),
            ("evolution", evolution(np.pi / 2)),
            ("kick", local_gates(KICK, 0)),
        ]
    }
    return dict(
        ideal_checks=err,
        stage_resources=duration,
        models=observations,
        budgets=budgets(observations["illustrative"]),
        runtime=dict(
            python=sys.version,
            platform=platform.platform(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
            seed=None,
        ),
    )


if __name__ == "__main__":
    result = run()
    (OUT / "circuit_results.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    (OUT / "circuit_schedule.json").write_text(
        json.dumps(export_schedule(), separators=(",", ":")), encoding="utf8"
    )
    print(json.dumps([result["stage_resources"], result["models"]["illustrative"]], indent=2))
