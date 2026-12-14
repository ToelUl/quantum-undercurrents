"""Recount the published SM S1 symmetry classes and pool the 20 archived SM S2 I seed
summaries. Integer detection and coverage counts are bound to the reference
tables; the reported records are synthetic trials.
"""

import json
import math
import re


def read(file):
    """Read a UTF-8 JSON reference record including a possible byte-order mark.

    Args:
        file: Path to the stored data file.

    Returns:
        Decoded JSON object.
    """
    return json.loads(file.read_text(encoding="utf-8-sig"))


def verify(directory):
    """Reconstruct pooled counts, bias sums and squared-error sums from all seeds.

    Args:
        directory: Directory containing scan/ and statistics/.

    Returns:
        Numbers of verified symmetry classes, eligible states, seeds, conditions and
        trials.
    """
    scan = directory / "scan"
    stats = directory / "statistics"
    raw = (scan / "class-output.txt").read_text(encoding="utf8")
    counts = read(scan / "class-counts.json")
    for cls in counts["classes"]:
        assert cls["raw"] in raw
        groups = re.search(
            r"valid=\s*(\d+) \| invariant:\s*(\d+).*non-invariant:\s*(\d+)", cls["raw"]
        )
        assert tuple(map(int, groups.groups())) == (
            cls["tested"],
            cls["protected"],
            cls["unprotected"],
        )
    assert len(counts["classes"]) == 12 and sum(x["tested"] for x in counts["classes"]) == 27046
    pooled = {}
    metrics = ("n", "coverage_count", "detection_count", "sum_error", "sum_error2")

    def key(script, row):
        """Index an aggregate row without mixing different protocol settings.

        Args:
            script: Generator script name.
            row: Archived row with part and condition fields.

        Returns:
            Tuple identifying the generator, protocol part and serialized condition.
        """
        return script, row["part"], json.dumps(row["condition"])

    for seed in range(20):
        for script in ("a1_w_protocol", "a1_j_readout"):
            data = read(stats / f"seed-{seed:02d}" / f"{script}-summary.json")
            assert int(data["seed_index"]) == seed
            assert sum(row["n"] for row in data["conditions"]) == data["trial_count"]
            for row in data["conditions"]:
                values = pooled.setdefault(key(script, row), dict.fromkeys(metrics, 0))
                for name in metrics:
                    values[name] += row[name]
    table = read(stats / "aggregate.json")
    assert len(pooled) == len(table["conditions"]) == 309
    assert {key(row["script"], row) for row in table["conditions"]} == pooled.keys()
    for row in table["conditions"]:
        values = pooled[key(row["script"], row)]
        assert all(
            math.isclose(values[name], row[name], abs_tol=1e-12, rel_tol=1e-12)
            for name in metrics
        )
    assert sum(row["n"] for row in pooled.values()) == table["trial_count"] == 1787040
    return dict(
        scan_classes=12,
        scan_states=27046,
        seed_count=20,
        pooled_conditions=309,
        pooled_trials=1787040,
    )
