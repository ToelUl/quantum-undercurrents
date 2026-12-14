"""Label the fixed momentum edges and the complete marginal blocks of the reported triangles.

Run with --output FILE to retain the companion used by the ordinary replay.
Momentum indices and matrix indices start at zero. Currents are in units of t.
"""

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np

import triangle_check as tri


# Use the independent calculation shipped under its historical filename.
ring = importlib.import_module("ring-crosscheck")
HERE = Path(__file__).resolve().parent
GEOMETRY_CASES = {
    "flux drift +0.02": "flux_drift_1p02",
    "nominal zero flux +0.02": "small_flux_splitting",
    "nonuniform bonds 0.01": "nonuniform_bonds",
    "twist +0.1 deg and xi +0.5pct": "geometry_corner",
}


def complex_matrix(matrix):
    """A matrix in the local A site basis; entries are real + i imaginary."""
    return {"real": matrix.real.tolist(), "imaginary": matrix.imag.tolist()}


def signed_edges(pairs, currents, blocks):
    """Identify the receiving and emitting modes and their complete matrix entry, if any."""
    membership = {}
    for index, block in enumerate(blocks):
        for k in block["momentum_members"] or []:
            membership[k] = index
    edges = []
    for (dst, src), value in zip(pairs, currents, strict=True):
        a, b = membership.get(dst), membership.get(src)
        entry = None
        if a is not None and b is not None and blocks[a]["rank"] == blocks[b]["rank"] == 1:
            entry = [a, b]
        edges.append(dict(source_k=src, destination_k=dst, current_over_t=float(value),
                          destination_block=a, source_block=b, single_edge_matrix_entry=entry))
    return edges


def spectral_record(h, rho, uniform, parameters):
    """Reconstruct actual eigenspace projectors; use momentum membership for uniform models."""
    a = np.einsum("abcb->ac", rho.reshape(3, 3, 3, 3))
    in_k = tri.F.conj().T @ a @ tri.F
    weights = in_k.diagonal().real
    eig, vec = np.linalg.eigh(a)
    order = np.argsort(weights)
    groups = tri.spectral_groups(eig)
    blocks, joint = [], []
    if uniform:
        tri.close(in_k, np.diag(weights))
        tri.close(weights[order], eig)
    for i, group in enumerate(groups):
        modes = sorted(order[group].tolist()) if uniform else None
        basis = vec[:, group]
        projector = basis @ basis.conj().T
        outside = np.delete(eig, group)
        external_gap = float(np.abs(eig[group, None] - outside).min()) if outside.size else None
        block = dict(matrix_index=i, rank=len(group), eigenvalues=eig[group].tolist(),
                     total_probability=float(eig[group].sum()), min_external_gap=external_gap,
                     momentum_members=modes)
        if modes is None:
            block["site_projector"] = complex_matrix(projector)
        joint.append(np.kron(projector, tri.EYE))
        blocks.append(block)

    matrix = np.array([[tri.current(rho, h, a, b) for b in joint] for a in joint])
    fixed = [tri.current(rho, h, tri.Q[a], tri.Q[b]) for a, b in tri.EDGES]
    tri.close(matrix, -matrix.T)
    tri.close(matrix.sum(axis=1), 0)
    if uniform:
        for i, a_block in enumerate(blocks):
            for j, b_block in enumerate(blocks):
                dst = sum(tri.Q[k] for k in a_block["momentum_members"])
                src = sum(tri.Q[k] for k in b_block["momentum_members"])
                tri.close(matrix[i, j], tri.current(rho, h, dst, src))
    result = dict(
        parameters=parameters, momentum_probabilities_k0_k1_k2=weights.tolist(),
        min_gap_between_momentum_probabilities=float(np.diff(np.sort(weights)).min()),
        min_gap_between_marginal_eigenvalues=float(np.diff(eig).min()),
        momentum_offdiagonal_norm=float(np.linalg.norm(in_k - np.diag(weights))),
        blocks_in_matrix_order=blocks, complete_currents_destination_by_source_over_t=matrix.tolist(),
        max_abs_complete_current_over_t=float(np.abs(matrix).max()),
        fixed_edges=signed_edges(tri.EDGES, fixed, blocks),
        fixed_group_current_k0_from_k1_k2_over_t=tri.current(rho, h, tri.Q[0], tri.Q[1] + tri.Q[2]),
        grouping_rule="triangle_check.spectral_groups",
        experimental_resolution="Model calculation; identifying separate modes in a preparation requires independent marginal data.",
    )
    tri.close(result["fixed_group_current_k0_from_k1_k2_over_t"], 0)
    if len(groups) == 2 and uniform and parameters["phi_A"] == parameters["phi_B"] == 0:
        tri.close(matrix, 0)
        result["zero_current_basis"] = (
            "Translation and time reversal give p1=p2 exactly. Stationary balance of two "
            "complementary blocks gives exactly zero external current; the matrix retains roundoff."
        )
    return result


def rotation_control(h, rho):
    """Rotate a doublet by a complex unitary and recompute its projector and signed external flow."""
    a = np.einsum("abcb->ac", rho.reshape(3, 3, 3, 3))
    eigenvalues, vec = np.linalg.eigh(a)
    doublet = next(g for g in tri.spectral_groups(eigenvalues) if len(g) == 2)
    basis = vec[:, doublet]
    rotation = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    rotated = basis @ rotation
    before = basis @ basis.conj().T
    after = rotated @ rotated.conj().T
    outside = tri.Q[0]
    flows = [tri.current(rho, h, outside, np.kron(p, tri.EYE)) for p in (before, after)]
    tri.close(rotation.conj().T @ rotation, np.eye(2))
    tri.close(np.kron(before, tri.EYE), tri.Q[1] + tri.Q[2])
    tri.close(before, after)
    tri.close(flows, 0)
    return dict(source_k_group=[1, 2], destination_k_group=[0], unitary=complex_matrix(rotation),
                site_projector_before=complex_matrix(before), site_projector_after=complex_matrix(after),
                projector_difference_norm=float(np.linalg.norm(before - after)),
                current_before_over_t=flows[0], current_after_over_t=flows[1])


def companion(archive):
    """Match every archived triangle row to its own preparation, parameters and producer ordering."""
    cases = {}

    def triangle_case(name, flux, temp, interaction, offset, locator, archived=None):
        h = tri.site(flux, interaction, offset)
        reading, rho = tri.physics(flux, temp, interaction, offset)
        parameters = dict(t_A=1.0, t_B=0.7, phi_A=flux, phi_B=0.0, temperature=temp,
                          V_by_displacement=np.asarray(interaction).tolist(), nonuniform_bonds=offset)
        item = spectral_record(h, rho, offset == 0, parameters)
        item["triangle_source"] = locator
        item["snapshot_over_t"] = reading["snapshot"]
        if archived is not None:
            tri.close(item["complete_currents_destination_by_source_over_t"], archived["complete_currents"])
            tri.close([e["current_over_t"] for e in item["fixed_edges"]], archived["Fourier_edges"])
            tri.close(item["snapshot_over_t"], archived["snapshot"])
            tri.close(item["momentum_probabilities_k0_k1_k2"], archived["p_k"])
        if name == "zero_flux_snapshot":
            item["doublet_rotation"] = rotation_control(h, rho)
        cases[name] = item

    names = ("zero_flux_snapshot", "one_radian_snapshot", "two_radians_ground_state")
    for i, (name, (flux, temp), row) in enumerate(zip(names, tri.PHYSICS_POINTS, archive["physics"], strict=True)):
        tri.close([flux, temp], [row["phi_A"], row["temperature"]])
        triangle_case(name, flux, temp, tri.V, 0, f"triangle-results.json / physics[{i}]", row)
    inputs = tri.geometry_inputs()[-1]
    for i, ((label, flux, v, offset), row) in enumerate(zip(inputs, archive["geometry"]["perturbations"], strict=True)):
        if label != row["case"]:
            raise ValueError(f"Geometry row {i}: expected {label}, found {row['case']}")
        triangle_case(GEOMETRY_CASES[label], flux, 1, v, offset,
                      f"triangle-results.json / geometry.perturbations[{i}] / {label}", row)
    triangle_case("minus_one_radian_snapshot", -1, 1, tri.V, 0, "Sign and ordering control for Sec. V, Eq. (29), with the twist reversed")

    def thermal_case(name, interaction, t_b, phi_a, phi_b, temp):
        h = ring.ring_hamiltonian(interaction, t_b, phi_a, phi_b)
        parameters = dict(t_A=1.0, t_B=t_b, phi_A=phi_a, phi_B=phi_b, temperature=temp,
                          V_by_displacement=list(interaction), nonuniform_bonds=0)
        cases[name] = spectral_record(h, tri.thermal(h, temp), True, parameters)

    for inputs in ring.CASES:
        independent = ring.check_case(inputs)
        name, interaction, t_b, phi, temp, _ = inputs
        if not independent["passed"]:
            raise ValueError(f"Independent Gibbs calculation failed for {name}")
        if name not in cases:
            thermal_case(name, interaction, t_b, phi, 0, temp)
        case = cases[name]
        for key, value in independent["parameters"].items():
            tri.close(case["parameters"][key], value)
        obs = independent["observables"]
        blocks = case["blocks_in_matrix_order"]
        groups = [b["momentum_members"] for b in blocks]
        tri.close(obs["marginal_weights"], case["momentum_probabilities_k0_k1_k2"])
        tri.close(obs["max_abs_complete_block_current"], case["max_abs_complete_current_over_t"])
        edges = signed_edges(ring.ORIENTED_EDGES, obs["all_oriented_currents"], blocks)
        by_pair = {(e["destination_k"], e["source_k"]): e["current_over_t"] for e in case["fixed_edges"]}
        for e in edges:
            tri.close(e["current_over_t"], by_pair[e["destination_k"], e["source_k"]])
        case["ring_crosscheck"] = dict(
            source=f"ring-crosscheck.py / {name}", grouping_rule="ring-crosscheck.momentum_groups",
            fixed_edges_in_all_oriented_currents_order=edges,
            momentum_groups_in_producer_order=obs["complete_block_momentum_indices"],
            spectral_matrix_index_for_each_group=[groups.index(sorted(g)) for g in obs["complete_block_momentum_indices"]],
            snapshot_over_t=obs["snapshot_mean"],
            snapshot_matches_each_oriented_current=independent["checks"]["snapshot_matches_each_oriented_current"],
        )
    thermal_case("ivc_small_phi_B", ring.THERMAL_INTERACTION, -1.0, 0.0, 1e-6, 0.5)
    cases["ivc_small_phi_B"]["triangle_source"] = "Sec. IV C and SM Table S4. Split partner of table_v_low_temperature (SM Table S10)"
    cases["ivc_small_phi_B"]["experimental_resolution"] = "Three exact blocks in the model. With the internal gap unresolved, the signed net current between the two complementary groups is exactly zero by stationarity."
    cases["nonuniform_bonds"]["experimental_resolution"] = "Momentum counts give only diagonal entries. The site projectors here come from the full marginal of the perturbed preparation."
    cases["small_flux_splitting"]["experimental_resolution"] = "The ideal design in SM S2 H estimates about 2.4e7 independent momentum samples for the stated error probabilities. No sample supplied here."
    cases["one_radian_snapshot"]["synthetic_gap_lower_bound"] = archive["protocol"]["minimum_gap_lower"]
    cases["one_radian_snapshot"]["experimental_resolution"] = "triangle-results.json / protocol: synthetic independent marginal counts with the stated calibration. Positive minimum_gap_lower separates all three weights in that example."

    for name, expected in (("one_radian_snapshot", [0, 1]), ("minus_one_radian_snapshot", [0, 2])):
        edge = cases[name]["fixed_edges"][0]
        if [edge["destination_k"], edge["source_k"]] != [0, 1] or edge["single_edge_matrix_entry"] != expected or edge["current_over_t"] <= 0:
            raise ValueError(f"{name}: cannot recover the positive k1 to k0 edge")

    tol = tri.DEGENERACY_TOLERANCE
    trial = 1 / 3 + np.array([-0.75, 0, 0.75]) * tol
    spectral = sorted(sorted(g.tolist()) for g in tri.spectral_groups(trial))
    momentum = ring.momentum_groups(trial)
    if spectral != [[0, 1], [2]] or momentum != spectral:
        raise ValueError("Near-threshold grouping control failed")
    # Preserve the historical adjacent-gap comparison for readers of the r3 example.
    cuts = np.flatnonzero(np.diff(trial) > tol) + 1
    adjacent = [g.tolist() for g in np.split(np.arange(len(trial)), cuts)]
    sources = ("triangle_check.py", "ring-crosscheck.py", "block_labels.py",
               "support/statistics/generators/marginal_groups.py")
    rule = "Sort by ascending weight. Each group starts at the smallest unassigned weight and includes weights within the absolute tolerance of that minimum, including equality."
    return dict(
        edition="v029-r5", source_sha256={n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in sources},
        units="Energies and currents in t, twists in radians, probabilities dimensionless.",
        convention="Matrix [destination, source]; indices start at 0. k_m(site a)=exp(2 pi i a m/3)/sqrt(3).",
        projector_key="Sum Fourier projectors for momentum_members; otherwise use the complex site_projector. A single_edge_matrix_entry exists only for two single-mode blocks.",
        grouping={
            "triangle_check.spectral_groups": {"absolute_tolerance": tol,
                "rule": rule, "output_order": "Descending block weight."},
            "ring-crosscheck.momentum_groups": {"absolute_tolerance": ring.DEGENERACY_TOLERANCE,
                "rule": rule, "output_order": "Ascending momentum indices within blocks and smallest momentum index first among blocks."},
            "support/statistics/generators/a1_common.py:block_currents": {"default_absolute_tolerance": 1e-9,
                "rule": rule, "output_order": "Ascending block weight."},
        },
        interpretation="Numerical grouping tolerances act on model weights. Independent experimental intervals and systematic errors determine observable splittings.",
        threshold_example=dict(momentum_weights=trial.tolist(), adjacent_groups=adjacent,
                               representative_groups=momentum, spectral_groups=spectral, momentum_groups=momentum,
                               interpretation="Both triangle entry points produce the same partition (shown by mode index). adjacent_groups illustrates the historical adjacent-gap rule only."),
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save the endpoint companion JSON.")
    args = parser.parse_args()
    history = json.loads((HERE / "triangle-results.json").read_text(encoding="utf-8-sig"))
    encoded = json.dumps(companion(history), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
