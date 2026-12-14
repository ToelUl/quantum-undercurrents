"""Replay the finite calculations behind v029 and check their stored results.
Recomputations use an isolated working directory. Continuous values use the
published regression tolerances, counts are compared exactly, and source
identities are checked against the actual scripts. Larger ensembles are
reaggregated from archived summaries.
"""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import scipy
from archive_checks import verify as verify_archives


HERE = Path(__file__).resolve().parent
ENV_KEYS = {"python", "numpy", "scipy", "platform", "system"}


def read_json(path):
    """Read a numerical reference or generated record.

    Args:
        path: Path to a UTF-8 JSON file, optionally with BOM.

    Returns:
        Decoded JSON data.
    """
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    """Compute the file identity used by the supplement manifest.

    Args:
        path: Path to a file read as raw bytes.

    Returns:
        Lowercase SHA-256 hexadecimal digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(expected, actual, label):
    """Compare a nested numerical record to its frozen reference.

    Args:
        expected: Archived reference object.
        actual: Recomputed object with the same structure.
        label: Locator used to identify mismatches.
    """
    if isinstance(expected, dict):
        assert isinstance(actual, dict), label
        assert expected.keys() == actual.keys(), label
        for key in expected:
            if key not in ENV_KEYS:
                compare(expected[key], actual[key], f"{label}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), label
        assert len(expected) == len(actual), label
        for i, (a, b) in enumerate(zip(expected, actual)):
            compare(a, b, f"{label}[{i}]")
    elif isinstance(expected, float):
        assert type(actual) in (int, float), label
        assert math.isclose(expected, actual, rel_tol=1e-9, abs_tol=2e-10), (
            label,
            expected,
            actual,
        )
    else:
        assert type(actual) is type(expected) and expected == actual, (label, expected, actual)


def verify_certificate(result):
    """Independently reconstruct both conditional calibration bounds from counts.

    Args:
        result: Recomputed record from check_certificate.py.
    """
    design = read_json(HERE / "calibration-design.json")
    plan = result["design"]
    sample = result["nominal_seeded_demonstration"]
    n = design["n_per_cell"]
    h = math.sqrt(math.log(4 / design["counting_failure"]) / n)
    compare(design["synthetic_seed"], sample["seed"], "seed")
    compare(n, plan["aux_shots_per_cell"], "trials per cell")
    compare(h, plan["simultaneous_sampling_radius"], "simultaneous sampling radius")
    compare(design["systematic_failure"], plan["joint_systematic_risk"], "systematic risk")
    compare(
        design["systematic_budget"],
        plan["assumed_total_systematic_radius"],
        "external calibration budget",
    )
    compare(design["calibration_cap"], plan["cap"], "decision threshold")
    for arm in ("A", "B"):
        differences = []
        for probe in ("x_plus", "x_minus", "one"):
            first, second = sample["model_counts"][arm][probe]
            assert isinstance(first, int) and isinstance(second, int)
            assert 0 <= first <= n and 0 <= second <= n
            ideal = result["synthetic_nominal"]["programs"][arm]["probes"][probe]["D_ideal"]
            differences.append((first - second) / n - ideal)
        estimate = sum(w * d for w, d in zip(design["weights"], differences, strict=True))
        upper = abs(estimate) + h + design["systematic_budget"]
        compare(estimate, sample["bounds"][arm]["estimated_bias"], f"{arm} count estimate")
        compare(upper, sample["bounds"][arm]["upper"], f"{arm} certificate upper")
        assert upper <= design["calibration_cap"]
    logical = result["synthetic_nominal"]["postprep_difference_error"]["logical_9"]
    assert round(logical["norm"], 6) == 0.393247


def compare_record(filename, actual, folder):
    """Verify current source identities, then compare the archived observables.

    Args:
        filename: Archived reference record name.
        actual: Record emitted by the current scripts.
        folder: Isolated directory containing the executed scripts.

    Raises:
        AssertionError: A source digest or scientific field differs.
    """
    expected = read_json(HERE / filename)
    bindings = {
        "circuit_results.json": [(("runtime", "script_sha256"), "circuit.py")],
        "triangle-results.json": [(("source_sha256",), "triangle_check.py")],
        "probe.json": [(("model_copy_sha256",), "circuit.py")],
        "round2-circuit-replay.json": [(("model_copy_sha256",), "circuit.py")],
        "checks-replayed.json": [(("script_sha256",), "verify_science.py")],
        "round2-expected.json": [(("script",), "round2_check.py")],
        "certificate-results.json": [
            (("script_sha256",), "check_certificate.py"),
            (("circuit_sha256",), "circuit.py"),
        ],
    }
    for keys, source in bindings.get(filename, []):
        ref_node, actual_node = expected, actual
        for key in keys[:-1]:
            ref_node, actual_node = ref_node[key], actual_node[key]
        observed = actual_node[keys[-1]]
        assert observed == digest(folder / source) == digest(HERE / source), source
        # Only this in-memory copy is adjusted. Scientific fields and archived
        # input-data digests still undergo the ordinary strict comparison.
        ref_node[keys[-1]] = observed
    compare(expected, actual, filename)


def replay(workspace=None):
    """Run the portable calculation suite and verify its scientific outputs.

    Args:
        workspace: Optional empty directory for retained generated results; otherwise use a
            temporary directory.

    Returns:
        Reference comparisons, archive counts, tolerances and runtime identity.
    """
    if not __debug__:
        raise RuntimeError("Replay requires enabled Python assertions.")
    manifest = read_json(HERE / "manifest-sha256.json")
    for name, sha in manifest.items():
        assert digest(HERE / name) == sha, f"File differs from release: {name}"
    checked = []
    if workspace is not None:
        workspace.mkdir(parents=True, exist_ok=True)
        if any(workspace.iterdir()):
            raise ValueError("Provide an empty replay workspace.")
    context = (
        nullcontext(workspace)
        if workspace
        else tempfile.TemporaryDirectory(prefix="quantum-undercurrents-")
    )
    with context as work:
        folder = Path(work)
        for file in HERE.glob("*.py"):
            shutil.copyfile(file, folder / file.name)
        group_module = Path("support/statistics/generators/marginal_groups.py")
        (folder / group_module.parent).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / group_module, folder / group_module)
        for name in ("probe.json", "geometry.json", "dark_readout_curves.csv"):
            shutil.copyfile(HERE / name, folder / name)

        def run(script, *arguments):
            """Run a single supplement calculation in the isolated replay directory.

            Args:
                script: Bundled script filename.

            Returns:
                Captured standard output for comparison with the reference.
            """
            env = dict(
                os.environ,
                PYTHONOPTIMIZE="0",
                PYTHONUTF8="1",
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
            )
            child = subprocess.run(
                [sys.executable, "-B", script, *arguments],
                cwd=folder,
                capture_output=True,
                encoding="utf-8",
                env=env,
            )
            if child.returncode or child.stderr.strip():
                raise RuntimeError(f"{script}\n{child.stderr}\n{child.stdout[-1000:]}")
            return child.stdout

        run("circuit.py")
        for name in ("circuit_results.json", "circuit_schedule.json"):
            compare_record(name, read_json(folder / name), folder)
            checked.append(name)
        run("triangle_check.py")
        name = "triangle-results.json"
        compare_record(name, read_json(folder / name), folder)
        checked.append(name)
        for script, reference in [
            ("geometry_check.py", "geometry.json"),
            ("probe.py", "probe.json"),
            ("verify_science.py", "checks-replayed.json"),
            ("round2_check.py", "round2-expected.json"),
            ("isometry_check.py", "isometry-expected.json"),
            ("edge_checks.py", "edge-expected.json"),
            ("direct_circuit.py", "direct-circuit-expected.json"),
        ]:
            actual = json.loads(run(script))
            if script == "probe.py":
                compare_record("round2-circuit-replay.json", actual, folder)
                checked.append("round2-circuit-replay.json")
            compare_record(reference, actual, folder)
            checked.append(reference)
        lines = run("linresp_check.py").strip().splitlines()
        expected_lines = (
            (HERE / "linresp_check.txt").read_text(encoding="utf-8-sig").strip().splitlines()
        )
        dimensions = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
        assert len(expected_lines) == len(lines) == 5
        for a, b in zip(expected_lines, lines):
            assert dimensions.sub("#", a) == dimensions.sub("#", b)
            compare(
                [float(x) for x in dimensions.findall(a)],
                [float(x) for x in dimensions.findall(b)],
                "sector response",
            )
        checked.append("linresp_check.txt")
        for script, reference in (
            ("check_certificate.py", "certificate-results.json"),
            ("xy_check.py", "xy-expected.json"),
        ):
            output = run(script)
            (folder / reference).write_text(output, encoding="utf-8")
            result = json.loads(output)
            compare_record(reference, result, folder)
            if script == "check_certificate.py":
                verify_certificate(result)
            checked.append(reference)
        table_i = json.loads(run("edge_checks.py", "--table-i"))
        block_labels = json.loads(run("block_labels.py"))
        compare(read_json(HERE / "block-labels.json"), block_labels, "block-labels.json")
    return dict(
        status="passed",
        numerical_supplement="v0.29-r5",
        table_I_source_sha256=digest(HERE / "edge_checks.py"),
        table_I=table_i,
        momentum_block_labels=dict(
            file="block-labels.json",
            cases_verified=list(block_labels["cases"]),
            grouping_rules_verified=True,
        ),
        archive_checks=verify_archives(HERE / "support"),
        python=sys.version,
        platform=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        files_verified=len(manifest),
        result_comparisons=checked,
        csv_verified_by="isometry_check.py, all four columns at 401 angles",
        numeric_relative_tolerance=1e-9,
        numeric_absolute_tolerance=2e-10,
        stderr=[],
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without the -O option so that all comparisons execute.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--workdir", type=Path, help="Keep all generated files in this empty directory."
    )
    args = parser.parse_args()
    output = json.dumps(replay(args.workdir), indent=2) + "\n"
    if args.report:
        args.report.write_text(output, encoding="utf-8")
    print(output, end="")
