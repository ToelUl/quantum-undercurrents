"""Compare a fresh statistics run with the two archived seed-0 reference summaries."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys


NUMERICS = Path(__file__).resolve().parents[1] / "numerics"
sys.path.insert(0, str(NUMERICS))
from replay import compare


def check_seed_zero(output, exact_required=False):
    if not __debug__:
        raise RuntimeError("Run without -O to enable the supplement's comparison checks.")
    for driver, trials, conditions in (
        ("a1_j_readout", 38116, 145),
        ("a1_w_protocol", 51236, 164),
    ):
        name = driver + "-summary.json"
        reference = json.loads((NUMERICS / "support/statistics/seed-00" / name).read_bytes())
        measured = json.loads((output / "records" / name).read_bytes())
        for key in ("schema", "script", "seed_index", "trial_count", "conditions"):
            compare(reference[key], measured[key], f"{driver}.{key}")
        rows = measured["conditions"]
        assert len(rows) == conditions and sum(row["n"] for row in rows) == trials, driver
        raw = output / "records" / (driver + "-trials.jsonl.gz")
        with raw.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == measured["trial_sha256"], raw
        with gzip.open(raw, "rb") as stream:
            assert sum(1 for _ in stream) == trials == measured["trial_count"], driver
        exact = sum(a == b for a, b in zip(reference["conditions"], rows, strict=True))
        print(f"{driver}: {trials:,} trials, {conditions} conditions passed, {exact} exactly equal.")
        if exact_required and exact != conditions:
            raise AssertionError(f"{driver}: {conditions - exact} condition summaries differ from the archived reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output of regenerate.py statistics --seed 0.")
    parser.add_argument("--exact", action="store_true", help="Require exact equality of every condition field.")
    args = parser.parse_args()
    check_seed_zero(args.output, exact_required=args.exact)
