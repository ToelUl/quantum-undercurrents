"""Independently recompute five Gibbs preparations from SM Table S4.

Compare the position score of Eq. (29) with the momentum edges and separately
grouped marginal projectors. Units are t_A=hbar=k_B=1 and r=(b-a) mod 3.
The positive loop runs from k1 to k0 to k2 to k1.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from support.statistics.generators.marginal_groups import TRIANGLE_TOLERANCE, weight_groups


FLUX_INTERACTION = (-8.0, -1.0, -0.5)
THERMAL_INTERACTION = (-8.0, 0.5, -0.5)
DEGENERACY_TOLERANCE = TRIANGLE_TOLERANCE
OPERATOR_TOLERANCE = 1e-12
ORIENTED_EDGES = ((0, 1), (2, 0), (1, 2))

# The key table_v_low_temperature predates the move of this row to SM Table S10.
PAPER_LOCATIONS = {
    "zero_flux_snapshot": "Sec. V, Eq. (29), zero flux. SM S2 F and Table S4",
    "one_radian_snapshot": "Sec. V, Eq. (29), one radian. SM S2 F and Table S4",
    "small_flux_splitting": "Sec. V, finite spectral resolution. SM S2 H and Table S4",
    "table_v_low_temperature": "Secs. IV C and V. SM S4 B, Tables S4 and S10",
    "same_hamiltonian_separable_thermal": "Sec. IV C and Appendix D 4. SM S4 B and Table S4",
}

# Rounding tolerances are one half of a last-place unit in the manuscript.
CASES = (
    (
        "zero_flux_snapshot",
        FLUX_INTERACTION,
        0.7,
        0.0,
        1.0,
        {
            "marginal_weights": ([0.56757, 0.21621, 0.21621], 5e-6),
            "current_0_from_1": (0.07959, 5e-6),
            "max_abs_complete_block_current": (0.0, OPERATOR_TOLERANCE),
        },
    ),
    (
        "one_radian_snapshot",
        FLUX_INTERACTION,
        0.7,
        1.0,
        1.0,
        {
            "marginal_weights": ([0.54971, 0.25742, 0.19287], 5e-6),
            "current_0_from_1": (0.08041, 5e-6),
            "max_abs_complete_block_current": (0.08041, 5e-6),
        },
    ),
    (
        "small_flux_splitting",
        FLUX_INTERACTION,
        0.7,
        0.02,
        1.0,
        {
            "min_pairwise_weight_gap": (0.00126, 5e-6),
        },
    ),
    (
        "table_v_low_temperature",
        THERMAL_INTERACTION,
        -1.0,
        0.0,
        0.5,
        {
            "current_0_from_1": (-0.1587, 5e-5),
            "pair_witness": (0.2671, 5e-5),
            "negativity": (0.2689, 5e-5),
            "slopes_after_k0_flip": ([0.0, -0.31742, 0.31742], 5e-6),
            "max_abs_complete_block_current": (0.0, OPERATOR_TOLERANCE),
        },
    ),
    (
        "same_hamiltonian_separable_thermal",
        THERMAL_INTERACTION,
        -1.0,
        0.0,
        12.74,
        {
            "current_0_from_1": (-0.01205, 5e-6),
            "max_abs_complete_block_current": (0.0, OPERATOR_TOLERANCE),
        },
    ),
)


def hopping(t, flux):
    """Build one species' nearest-neighbor hopping on the periodic trimer.

    Args:
        t: Signed hopping energy.
        flux: Total Peierls phase in radians.

    Returns:
        Hermitian 3 by 3 hopping matrix with phase flux/3 on a forward bond.
    """
    step = np.roll(np.eye(3), 1, axis=0)
    forward = -t * np.exp(1j * flux / 3) * step
    return forward + forward.conj().T


def ring_hamiltonian(interaction, t_b, phi_a, phi_b=0.0):
    """Build the site Hamiltonian for the uniform ring, with energies in units of t_A."""
    sites = np.arange(3)
    displacement = (sites[None, :] - sites[:, None]) % 3
    return (
        np.kron(hopping(1.0, phi_a), np.eye(3))
        + np.kron(np.eye(3), hopping(t_b, phi_b))
        + np.diag(np.asarray(interaction)[displacement].ravel())
    )


def momentum_groups(weights):
    """Group by marginal weight, then list modes and blocks in momentum-index order."""
    groups = weight_groups(weights, DEGENERACY_TOLERANCE)
    return sorted(sorted(group) for group in groups)


def compare(observed, expected, tolerance):
    """Check an observable against its printed precision or an operator identity.

    Args:
        observed: Computed scalar or array.
        expected: Comparison value; a scalar may apply to each component.
        tolerance: Maximum allowed absolute deviation.

    Returns:
        Expected value, tolerance, largest absolute error and pass flag.
    """
    error = float(np.max(np.abs(np.asarray(observed) - np.asarray(expected))))
    return {
        "expected": expected,
        "tolerance": tolerance,
        "max_abs_error": error,
        "passed": error <= tolerance,
    }


def check_case(case):
    """Compare the site, momentum and spectral-block readings on one thermal state.

    Args:
        case: Named entry of CASES specifying couplings, flux, temperature and targets.

    Returns:
        Parameters, measured observables and individual comparison results.
    """
    name, interaction, t_b, flux_a, temperature, rounded = case
    # |a,b> is stored at index 3*a+b. The marginal momentum labels are 0,1,2.
    eye = np.eye(3)
    sites = np.arange(3)
    displacement = (sites[None, :] - sites[:, None]) % 3
    v = np.asarray(interaction)
    h = ring_hamiltonian(v, t_b, flux_a)
    energy, vectors = np.linalg.eigh(h)
    population = np.exp(-(energy - energy.min()) / temperature)
    rho = (vectors * (population / population.sum())) @ vectors.conj().T

    waves = np.exp(2j * np.pi * np.outer(sites, sites) / 3) / np.sqrt(3)
    projectors = [np.kron(np.outer(wave, wave.conj()), eye) for wave in waves.T]
    p = np.array([np.trace(q @ rho).real for q in projectors])

    # J_{destination <- source} uses the original joint rho and H.
    def current(destination, source):
        """Evaluate the oriented current using the enclosing joint H and Gibbs state.

        Args:
            destination: Receiving projector on the joint space.
            source: Sending projector on the joint space.

        Returns:
            Twice the imaginary trace in energy units; divide by hbar for a rate.
        """
        return float(2 * np.trace(destination @ h @ source @ rho).imag)

    oriented = [current(projectors[dst], projectors[src]) for dst, src in ORIENTED_EDGES]
    group_indices = momentum_groups(p)
    blocks = [sum(projectors[idx] for idx in group) for group in group_indices]
    boundary_currents = [
        abs(current(b1, b2)) for i, b1 in enumerate(blocks) for b2 in blocks[:i]
    ]
    p_position = np.bincount(displacement.ravel(), weights=rho.diagonal().real)
    w = np.sqrt(3) * (np.roll(v, 1) - np.roll(v, -1)) / 9
    snapshot = float(w @ p_position)
    flip = np.eye(9) - 2 * projectors[0]
    after = flip @ rho @ flip
    time_derivative = -1j * (h @ after - after @ h)
    slopes = [float(np.trace(q @ time_derivative).real) for q in projectors]
    onsite = rho[np.ix_([0, 4, 8], [0, 4, 8])]
    witness = np.abs(np.triu(onsite, 1)).sum() - (1 - np.trace(onsite).real) / 2
    pt = rho.reshape(3, 3, 3, 3).transpose(0, 3, 2, 1).reshape(9, 9)
    negativity = np.maximum(-np.linalg.eigvalsh(pt), 0).sum()
    purity = float(np.trace(rho @ rho).real)
    observables = {
        "marginal_weights": p.tolist(),
        "min_pairwise_weight_gap": float(np.min(np.diff(np.sort(p)))),
        "current_0_from_1": oriented[0],
        "all_oriented_currents": oriented,
        "relative_position_probabilities": p_position.tolist(),
        "position_scores": w.tolist(),
        "snapshot_mean": snapshot,
        "slopes_after_k0_flip": slopes,
        "complete_block_momentum_indices": group_indices,
        "max_abs_complete_block_current": max(boundary_currents, default=0.0),
        "pair_witness": float(witness),
        "negativity": float(negativity),
        "joint_purity": purity,
    }
    checks = {
        key: compare(observables[key], target, tol) for key, (target, tol) in rounded.items()
    }
    checks["snapshot_matches_each_oriented_current"] = compare(
        oriented, snapshot, OPERATOR_TOLERANCE
    )
    if name == "same_hamiltonian_separable_thermal":
        checks["purity_certifies_separability"] = {
            "upper_bound": 1 / 8,
            "margin": 1 / 8 - purity,
            "passed": purity <= 1 / 8,
        }
    return {
        "case": name,
        "paper_location": PAPER_LOCATIONS[name],
        "parameters": {
            "V_by_displacement": interaction,
            "t_A": 1.0,
            "t_B": t_b,
            "phi_A": flux_a,
            "phi_B": 0.0,
            "temperature": temperature,
        },
        "observables": observables,
        "checks": checks,
        "passed": all(item["passed"] for item in checks.values()),
    }


def main():
    """Write a JSON record of the five cases and print the number that passed.

    Returns:
        Process status, zero when all checks meet their tolerances.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    source = Path(__file__).resolve()
    parser.add_argument("--output", type=Path, default=source.with_suffix(".json"))
    args = parser.parse_args()
    cases = [check_case(case) for case in CASES]
    result = {
        "scope": "Five three-site Gibbs preparations in Secs. IV C and V, Appendix D 4 and SM S4 B. Parameters in SM Table S4.",
        "units": "t = hbar = k_B = 1; all site energies zero.",
        "orientation": "k1 -> k0 -> k2 -> k1",
        "method": "Direct site-basis diagonalization, momentum-projector current, independent displacement readout.",
        "degeneracy_grouping_absolute_tolerance": DEGENERACY_TOLERANCE,
        "script_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cases": cases,
        "passed": all(case["passed"] for case in cases),
    }
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(f"{sum(case['passed'] for case in cases)}/{len(cases)} cases passed. {args.output}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
