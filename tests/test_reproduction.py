"""Checkout and reader-facing regression tests for the r5 supplement."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from textwrap import dedent
import unittest


ROOT = Path(__file__).resolve().parents[1]
NUMERICS = ROOT / "numerics"
MANIFEST_HASH = "2ee3d18aa581ab69cc94236d6df8f6c50eabcce65f5757bae8a340a759871eed"


class ReproductionTests(unittest.TestCase):
    def test_standalone_license_and_citation(self):
        for name in ("LICENSE", "CITATION.cff", "requirements.txt"):
            with self.subTest(file=name):
                self.assertEqual((ROOT / name).read_bytes(), (NUMERICS / name).read_bytes())
        notice = (NUMERICS / "LICENSE").read_text(encoding="utf-8")
        self.assertEqual(notice.splitlines()[0], "MIT License")
        self.assertEqual([line for line in notice.splitlines() if line.startswith("Copyright")],
                         ["Copyright (c) 2026 Qian-Rui Lee"])
        terms = (NUMERICS / "LICENSE-DATA.md").read_text(encoding="utf-8")
        for item in ("CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/",
                     "SM-validation-record.txt", "Third-party material"):
            self.assertIn(item, terms)
        citation = (NUMERICS / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("license: MIT", citation.splitlines())
        self.assertIn("CC BY 4.0", citation)
        guide = (NUMERICS / "README.md").read_text(encoding="utf-8")
        for name in ("LICENSE", "LICENSE-DATA.md", "CITATION.cff"):
            self.assertIn(f"]({name})", guide)

    def test_paper_cross_references(self):
        version = "v0.29-r5"
        self.assertIn(f'version: "{version}"', (ROOT / "CITATION.cff").read_text("utf-8"))
        for guide in (ROOT / "README.md", NUMERICS / "README.md"):
            text = guide.read_text("utf-8")
            for locator in (version, "Sec. III A", "Sec. III B", "Fig. 5(a)", "Eq. (26)", "Eq. (29)", "Table S6",
                            "Eq. (S23)", "Table S10", "Fig. S1", "table_v_low_temperature"):
                self.assertIn(locator, text, guide.name)
        example = json.loads((NUMERICS / "example-replay-report.json").read_bytes())
        manifest = json.loads((NUMERICS / "manifest-sha256.json").read_bytes())
        self.assertEqual(example["files_verified"], len(manifest))
        self.assertTrue({"LICENSE", "LICENSE-DATA.md", "CITATION.cff", "requirements.txt"} <= manifest.keys())
        labels = json.loads((NUMERICS / "block-labels.json").read_bytes())
        self.assertEqual(example["numerical_supplement"], version)
        self.assertEqual(labels["edition"], version.replace(".", ""))
        self.assertEqual(example["momentum_block_labels"]["cases_verified"], list(labels["cases"]))
        self.assertIn("SM S2 H", labels["cases"]["small_flux_splitting"]["experimental_resolution"])
        for name, sha in labels["source_sha256"].items():
            self.assertEqual(sha, hashlib.sha256((NUMERICS / name).read_bytes()).hexdigest(), name)

    def test_supplement_manifest(self):
        path = NUMERICS / "manifest-sha256.json"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), MANIFEST_HASH)
        manifest = json.loads(path.read_bytes())
        self.assertEqual(len(manifest), 105)
        for name, digest in manifest.items():
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((NUMERICS / name).read_bytes()).hexdigest(), digest)

    def test_paper_replay(self):
        with tempfile.TemporaryDirectory() as work:
            report = Path(work) / "replay.json"
            subprocess.run(
                [sys.executable, "-B", NUMERICS / "replay.py", "--report", report],
                cwd=work, stdout=subprocess.DEVNULL, check=True,
            )
            result = json.loads(report.read_bytes())
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["numerical_supplement"], "v0.29-r5")
        self.assertEqual(result["files_verified"], 105)
        self.assertEqual(len(result["result_comparisons"]), 14)
        self.assertEqual(len(result["momentum_block_labels"]["cases_verified"]), 11)
        currents = {
            row["preparation"]: row["J_1_from_2_over_Delta"] for row in result["table_I"]["rows"]
        }
        self.assertEqual(set(currents), {"uncoupled_12_23", "paired_plus", "paired_minus"})
        self.assertAlmostEqual(currents["uncoupled_12_23"], 0.0)
        self.assertAlmostEqual(currents["paired_plus"], 0.004581621289927275)
        self.assertAlmostEqual(currents["paired_minus"], -0.004581621289927275)

    def test_five_gibbs_cases(self):
        with tempfile.TemporaryDirectory() as work:
            report = Path(work) / "gibbs.json"
            subprocess.run(
                [sys.executable, "-B", NUMERICS / "ring-crosscheck.py", "--output", report],
                cwd=work, stdout=subprocess.DEVNULL, check=True,
            )
            result = json.loads(report.read_bytes())
        expected_locations = {
            "zero_flux_snapshot": ("Eq. (29)", "SM S2 F"),
            "one_radian_snapshot": ("Eq. (29)", "SM S2 F"),
            "small_flux_splitting": ("Sec. V", "SM S2 H"),
            "table_v_low_temperature": ("IV C", "SM S4 B", "S10"),
            "same_hamiltonian_separable_thermal": ("Appendix D 4", "SM S4 B"),
        }
        self.assertCountEqual([case["case"] for case in result["cases"]], expected_locations.keys())
        for case in result["cases"]:
            with self.subTest(case=case["case"]):
                self.assertTrue(case["passed"])
                for location in expected_locations[case["case"]]:
                    self.assertIn(location, case["paper_location"])

    def test_measurement_modules(self):
        examples = {
            "a1_j_readout": """
                from numerics.support.statistics.generators.a1_j_readout import (
                    J_from_coherences, measure, prepare_states,
                )
                rho, H, _ = prepare_states()["gibbs"]
                sectors = [0, 1, 2]
                coherences, _ = measure(rho, sectors)
                measured = J_from_coherences(coherences, H, sectors)
                assert math.isclose(measured, -0.15870820030554, rel_tol=0, abs_tol=1e-12)
            """,
            "a1_w_protocol": """
                from numerics.support.statistics.generators.a1_w_protocol import W_lower
                measured = W_lower([0.16, 0.12, 0.10], q=0.10, M=2100)
                assert math.isclose(measured, 0.07918026427186903, rel_tol=0, abs_tol=1e-12)
            """,
        }
        for module, example in examples.items():
            with self.subTest(module=module), tempfile.TemporaryDirectory() as work:
                code = "import math, sys\nsys.path.insert(0, sys.argv[1])\n" + dedent(example)
                child = subprocess.run(
                    [sys.executable, "-I", "-B", "-c", code, ROOT],
                    cwd=work, capture_output=True, text=True,
                )
                self.assertEqual(child.returncode, 0, child.stderr)
                self.assertEqual(child.stdout, "")
                self.assertEqual(child.stderr, "")
                self.assertEqual(list(Path(work).iterdir()), [])
