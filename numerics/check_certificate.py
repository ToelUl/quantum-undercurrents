"""Calibrate the two specified preparation programs by backward propagation of
detector effects (SM S2 B and C). Synthetic counts use independent binomial cells
at angles pi/2 and 3*pi/2. The 0.210 allowance bounds their probability difference
for the specified reset input.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import sys
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import expm


def projector(vector):
    """Construct the density matrix of a normalized input probe.

    Args:
        vector: Complex probe amplitudes in hardware product order.

    Returns:
        Outer product of the probe with its adjoint.
    """
    return np.outer(vector, vector.conj())


N = 4
I4 = np.eye(N)
I16 = np.eye(N * N)
QUTRITS = np.array([4 * i + j for i in range(3) for j in range(3)])
DELAYS = (np.pi / 2, 3 * np.pi / 2)
LEVEL = np.kron(np.diag([0.0, 1.0, 0.0, 0.0]), I4)
X = np.array([2.0, -1.0, 0.0]) / np.sqrt(5)
V = np.array([1.0, 2.0, 3.0]) / np.sqrt(14)
Y = np.cross(V, X)


def load_circuit(path):
    """Load the selected local implementation of the gate model.

    Args:
        path: Path to the trusted circuit.py model.

    Returns:
        Module defining the gate sequences and their noise settings.
    """
    spec = importlib.util.spec_from_file_location("certificate_gate_input", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=16)
def decay_adjoint(site, time):
    """Propagate single-site effects backward through Lindblad relaxation.

    Args:
        site: 0 for A or 1 for B.
        time: Effective duration in microseconds.

    Returns:
        Heisenberg superoperator in the row-major matrix-unit basis.
    """
    t01, t12, t201, t212 = [(45.0, 33.0, 36.0, 10.0), (58.0, 28.0, 76.0, 18.0)][site]
    collapse = [
        np.outer(I4[0], I4[1]) / np.sqrt(t01),
        np.outer(I4[1], I4[2]) / np.sqrt(t12),
        np.diag([0.0, 1.0, 1.0, 1.0]) * np.sqrt(2 / t201 - 1 / t01),
        np.diag([0.0, 0.0, 1.0, 1.0]) * np.sqrt(2 / t212 - 1 / t01 - 1 / t12),
    ]
    columns = []
    for basis in np.eye(16):
        effect = basis.reshape(4, 4)
        result = np.zeros((4, 4))
        for jump in collapse:
            loss = jump.T @ jump
            result += jump.T @ effect @ jump - (loss @ effect + effect @ loss) / 2
        columns.append(result.ravel())
    return expm(time * np.column_stack(columns))


def local_adjoint(effect, transform, site):
    # Move the selected site's row and column to the leading pair of axes.
    """Apply a local adjoint channel to a two-site detector effect.

    Args:
        effect: 16 by 16 joint observable.
        transform: 16 by 16 single-site Heisenberg map.
        site: 0 for A or 1 for B.

    Returns:
        Joint effect before the channel.
    """
    axes = (site, site + 2, 1 - site, 3 - site)
    blocks = effect.reshape(4, 4, 4, 4).transpose(axes).reshape(16, 16)
    return (transform @ blocks).reshape(4, 4, 4, 4).transpose(np.argsort(axes)).reshape(16, 16)


def lift(local, site):
    """Extend a qutrit operation by the leakage identity and its spectator.

    Args:
        local: 3 by 3 logical unitary.
        site: Site 0 for A or 1 for B.

    Returns:
        16 by 16 joint unitary in four-level product order.
    """
    one = np.eye(4, dtype=complex)
    one[:3, :3] = local
    return np.kron(one, I4) if site == 0 else np.kron(I4, one)


def pull_gates(effect, gates, model):
    """Pull a final detector observable back through a noisy circuit.

    Args:
        effect: Joint observable after the sequence.
        gates: Chronological native gate tuples.
        model: Device settings for the channel adjoints.

    Returns:
        Observable acting on the input to the sequence.
    """
    for side, kind, gate in reversed(gates):
        if side == 2:
            unitary = np.eye(16, dtype=complex)
            unitary[np.ix_(QUTRITS, QUTRITS)] = gate
            unitary[10, 10] *= np.exp(-1j * model.phase)
            time = 0.580
        else:
            unitary = lift(gate, side)
            time = model.pulse_us if kind == "rotation" else 0.0
        for site in (1, 0):
            if side == 2 and model.leak:
                keep = np.diag([1.0, 1.0, np.sqrt(1 - model.leak), 1.0])
                lose = np.sqrt(model.leak) * np.outer(I4[3], I4[2])
                leak_adj = np.kron(keep, keep) + np.kron(lose.T, lose.T)
                effect = local_adjoint(effect, leak_adj, site)
            if time and model.time_scale:
                effect = local_adjoint(
                    effect, decay_adjoint(site, time * model.time_scale), site
                )
        effect = unitary.conj().T @ effect @ unitary
    return effect


def postprep_effects(gates, model):
    """Find both detection effects referred to the prepared state before the flip.

    Args:
        gates: Circuit module exposing the native operations.
        model: Transmon and detector model.

    Returns:
        Two effects ordered by delay, pi/2 followed by 3*pi/2.
    """
    effects = []
    xpair = np.diag(np.append(X, 0.0)).ravel()
    for delay in DELAYS:
        # A program-specific additive detector offset cancels exactly in the difference.
        effect = (1 - 2 * model.read_flip) * LEVEL + model.read_flip * I16
        effect = pull_gates(effect, gates.evolution(delay), model)
        split = I16 + np.expm1(-1j * model.split * delay) * projector(xpair)
        effect = split.conj().T @ effect @ split
        effects.append(pull_gates(effect, gates.local_gates(gates.KICK, 0), model))
    return effects


def prep_input_effect(effect, gates, program, model):
    """Pull a post-preparation observable back to the reset input.

    Args:
        effect: Joint effect at the preparation output.
        gates: Module providing the preparation gates.
        program: Preparation sign, +1 or -1.
        model: Transmon error settings.

    Returns:
        Effect at the input of the preparation circuit.
    """
    rot = lift(gates.adjacent_rotation(0, model.prep_angle), 0)
    return pull_gates(rot.conj().T @ effect @ rot, gates.prep(program), model)


def expectation(effect, state):
    """Evaluate the response of a pure calibration probe.

    Args:
        effect: Hermitian detector effect.
        state: Normalized pure-state amplitudes.

    Returns:
        Real expectation of the effect.
    """
    return float(np.vdot(state, effect @ state).real)


def eigen_range(hermitian):
    """Bound the expectation over all normalized inputs to a Hermitian effect.

    Args:
        hermitian: Hermitian matrix, optionally compressed to a selected subspace.

    Returns:
        Smallest and largest eigenvalues and operator norm.
    """
    np.testing.assert_allclose(hermitian, hermitian.conj().T, atol=3e-13, rtol=0)
    values = np.linalg.eigvalsh(hermitian)
    return dict(min=float(values[0]), max=float(values[-1]), norm=float(max(abs(values))))


def response_for_model(gates, model, ideal, baseline_effects):
    """Compare ideal and noisy endpoint differences on each reference probe.

    Args:
        gates: Circuit module.
        model: Settings under test.
        ideal: Ideal gates and detector settings.
        baseline_effects: Ideal post-preparation endpoint effects.

    Returns:
        Error spectra by subspace and signed reset reconstructions per program.
    """
    effects = postprep_effects(gates, model)
    err = (effects[0] - effects[1]) - (baseline_effects[0] - baseline_effects[1])
    dark = np.column_stack([np.diag(np.append(v, 0.0)).ravel() for v in (X, Y)])
    scope = dict(
        full_16=eigen_range(err),
        logical_9=eigen_range(err[np.ix_(QUTRITS, QUTRITS)]),
        paired_dark_2_postprep=eigen_range(dark.conj().T @ err @ dark),
    )
    vectors = dict(
        reset=I16[0],
        x_plus=(np.sqrt(3) * I16[0] + I16[1]) / 2,
        x_minus=(np.sqrt(3) * I16[0] - I16[1]) / 2,
        one=I16[1],
    )
    signed_sum = (
        2 * projector(vectors["x_plus"])
        + 2 * projector(vectors["x_minus"])
        - projector(vectors["one"])
    ) / 3
    np.testing.assert_allclose(signed_sum, projector(vectors["reset"]), atol=1e-15)
    results = {}
    for name, program in [("A", 1), ("B", -1)]:
        programmed = [
            prep_input_effect(e, gates, program, model) + program * model.arm_bias * I16
            for e in effects
        ]
        programmed_ideal = [
            prep_input_effect(e, gates, program, ideal) for e in baseline_effects
        ]
        probes = {}
        for tag, state in vectors.items():
            ps = [expectation(effect, state) for effect in programmed]
            qs = [expectation(effect, state) for effect in programmed_ideal]
            probes[tag] = dict(
                device_model=ps,
                gate_ideal=qs,
                D_model=ps[0] - ps[1],
                D_ideal=qs[0] - qs[1],
                difference_error=(ps[0] - ps[1]) - (qs[0] - qs[1]),
            )
        bias = (
            2 * probes["x_plus"]["difference_error"]
            + 2 * probes["x_minus"]["difference_error"]
            - probes["one"]["difference_error"]
        ) / 3
        np.testing.assert_allclose(
            bias, probes["reset"]["difference_error"], atol=2e-13, rtol=0
        )
        np.testing.assert_allclose(
            probes["reset"]["D_ideal"], program * 12 / (7 * np.sqrt(14)), atol=3e-13, rtol=0
        )
        forward_reset = [gates.simulate(program, u, True, model)[0] for u in DELAYS]
        np.testing.assert_allclose(
            forward_reset, probes["reset"]["device_model"], atol=3e-13, rtol=0
        )
        results[name] = dict(
            probes=probes,
            signed_reconstruction=bias,
            abs_reconstruction=abs(bias),
            max_reset_forward_discrepancy=float(
                np.max(np.abs(np.array(forward_reset) - probes["reset"]["device_model"]))
            ),
        )
    return dict(postprep_difference_error=scope, programs=results)


def design(bias):
    """Plan simultaneous counting allowances under the stated systematic cap.

    Args:
        bias: Worst nominal absolute difference bias across the two programs.

    Returns:
        Per-cell and total shot budgets, margins and failure allocations.
    """
    cap = 0.210
    delta_stat, delta_sys, systematic = 0.005, 0.005, 0.00025
    shots = 8_000_000
    # Squared weights sum to one. Each weight appears at two independent delays.
    a = np.log(4 / delta_stat)
    h = np.sqrt(a / shots)
    n_mean = math.floor(a / (cap - bias) ** 2) + 1
    n_joint = math.floor(4 * a / (cap - bias) ** 2) + 1
    n_with_sys = math.floor(4 * a / (cap - bias - 2 * systematic) ** 2) + 1
    return dict(
        cap=cap,
        joint_sampling_risk=delta_stat,
        joint_systematic_risk=delta_sys,
        assumed_total_systematic_radius=systematic,
        aux_shots_per_cell=shots,
        aux_cells=12,
        total_aux_shots=12 * shots,
        simultaneous_sampling_radius=h,
        predicted_upper_if_estimator_equals_bias=bias + h + systematic,
        adverse_upper_if_physical_bias_is_model_bias=bias + 2 * (h + systematic),
        n_per_cell_strict_mean_margin_no_systematics=n_mean,
        n_per_cell_strict_99pct_event_margin_no_systematics=n_joint,
        n_per_cell_strict_99pct_event_margin_with_systematics=n_with_sys,
        sign_shots_per_cell=20_000,
        sign_cells=4,
        sign_h=np.sqrt(np.log(100) / 20_000),
        sign_margin=12 / (7 * np.sqrt(14)) - 2 * (cap + np.sqrt(np.log(100) / 20_000)),
    )


def seeded_demonstration(model_results, plan, seed):
    """Sample the twelve auxiliary calibration cells and reconstruct reset bias.

    Args:
        model_results: Noisy and ideal probe expectations by preparation program.
        plan: Calibration plan with per-cell trial counts.
        seed: Integer PCG64 seed.

    Returns:
        Integer synthetic counts and upper endpoints for both preparations.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    counts = {}
    upper = {}
    shots = plan["aux_shots_per_cell"]
    for program in ("A", "B"):
        counts[program] = {}
        estimate = 0.0
        for key, weight in [("x_plus", 2 / 3), ("x_minus", 2 / 3), ("one", -1 / 3)]:
            record = model_results["programs"][program]["probes"][key]
            k1, k2 = (int(rng.binomial(shots, p)) for p in record["device_model"])
            counts[program][key] = [k1, k2]
            estimate += weight * ((k1 - k2) / shots - record["D_ideal"])
        bound = (
            abs(estimate)
            + plan["simultaneous_sampling_radius"]
            + plan["assumed_total_systematic_radius"]
        )
        upper[program] = dict(estimated_bias=estimate, upper=bound)
    return dict(
        sampling="synthetic PCG64 binomial; never device data",
        seed=seed,
        ordering="A, B; x_plus, x_minus, one; pi/2, 3pi/2",
        model_counts=counts,
        bounds=upper,
        both_upper_below_cap=all(row["upper"] <= plan["cap"] for row in upper.values()),
    )


def main():
    """Read the circuit path and emit the independently propagated certificate."""
    parser = argparse.ArgumentParser(description=__doc__)
    default_path = Path(__file__).resolve().parent / "circuit.py"
    parser.add_argument("--circuit", type=Path, default=default_path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    gates = load_circuit(args.circuit)
    model = gates.Model()
    ideal = gates.Model(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    ideal_effects = postprep_effects(gates, ideal)
    baseline = response_for_model(gates, model, ideal, ideal_effects)
    stress = response_for_model(gates, replace(model, time_scale=2.0), ideal, ideal_effects)
    worst = max(v["abs_reconstruction"] for v in baseline["programs"].values())
    assert worst < 0.210 and all(
        v["abs_reconstruction"] > 0.210 for v in stress["programs"].values()
    )
    assert baseline["postprep_difference_error"]["logical_9"]["norm"] > 0.210
    assert design(worst)["adverse_upper_if_physical_bias_is_model_bias"] < 0.210
    output = dict(
        data_class="deterministic model expectations and prospective resource design; no device shots",
        parameters=vars(model),
        synthetic_nominal=baseline,
        synthetic_double_decoherence=stress,
        design=design(worst),
        nominal_seeded_demonstration=seeded_demonstration(baseline, design(worst), 250021),
        seed_policy="deterministic operator results; synthetic nominal counts use PCG64 seed 250021",
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        circuit_sha256=hashlib.sha256(args.circuit.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    content = json.dumps(output, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(content + "\n", encoding="utf-8")
    else:
        print(content)


if __name__ == "__main__":
    main()
