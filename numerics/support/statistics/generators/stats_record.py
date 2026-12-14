"""Archive synthetic trials for SM S2 I. Summaries pool signed errors, counts and
squared errors by experimental condition. Detection is positivity of a lower bound
for W or exclusion of zero by a two-sided interval for signed current.
"""

import atexit, gzip, hashlib, json, os
from pathlib import Path
import numpy as np
from scipy.stats import beta


def interval(k, n):
    """Compute a two-sided 95 percent Clopper-Pearson interval.

    Args:
        k: Number of successes from zero through n.
        n: Positive number of independent Bernoulli trials.

    Returns:
        Lower and upper endpoints, including exact boundary cases.
    """
    return [
        0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)),
        1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)),
    ]


class Recorder:
    """Write individual synthetic trials and accumulate per-condition statistics."""

    def __init__(self, name, *, condition_guide=None):
        """Open a compressed trial stream and initialize summaries.

        Args:
            name: Script name used in the filenames under LINEA_COMPLETION_RECORDS.
            condition_guide: Physical meaning of the archived preparation and interaction keys.
        """
        self.name = name
        self.condition_guide = condition_guide
        self.root = Path(os.environ["LINEA_COMPLETION_RECORDS"])
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / (name + "-trials.jsonl.gz")
        self.out = gzip.open(self.path, "wt", encoding="utf-8")
        self.rows = {}
        self.count = 0
        atexit.register(self.save)

    def record(self, part, condition, estimate, truth, lower=None, halfwidth=None, **extra):
        """Accumulate one trial with its declared interval convention.

        Args:
            part: Protocol or validation stage.
            condition: JSON-serializable experimental settings for this trial.
            estimate: Measured witness or signed current.
            truth: Model value on the same scale.
            lower: Optional one-sided lower endpoint for W.
            halfwidth: Optional symmetric half-width for current.
            **extra: Additional per-trial diagnostics stored alongside the observation.
        """
        estimate = float(estimate)
        truth = float(truth)
        err = estimate - truth
        if not np.isfinite([estimate, truth, err]).all():
            raise ValueError("Nonfinite statistical observation")
        key = json.dumps([part, condition], separators=(",", ":"))
        r = self.rows.setdefault(
            key,
            dict(
                part=part,
                condition=condition,
                n=0,
                sum_error=0.0,
                sum_error2=0.0,
                min_error=float("inf"),
                max_error=-float("inf"),
                coverage_count=0,
                detection_count=0,
                has_interval=False,
                truth_min=truth,
                truth_max=truth,
            ),
        )
        r["n"] += 1
        r["sum_error"] += err
        r["sum_error2"] += err * err
        r["min_error"] = min(r["min_error"], err)
        r["max_error"] = max(r["max_error"], err)
        r["truth_min"] = min(r["truth_min"], truth)
        r["truth_max"] = max(r["truth_max"], truth)
        trial = dict(
            part=part, condition=condition, estimate=estimate, truth=truth, error=err, **extra
        )
        if lower is not None:
            cov = float(lower) <= truth + 1e-12
            det = float(lower) > 0
            trial["lower"] = float(lower)
        elif halfwidth is not None:
            cov = abs(err) <= float(halfwidth)
            det = abs(estimate) > float(halfwidth)
            trial["halfwidth"] = float(halfwidth)
        else:
            cov = det = None
        if cov is not None:
            r["has_interval"] = True
            r["coverage_count"] += int(cov)
            r["detection_count"] += int(det)
            trial.update(covered=bool(cov), detected=bool(det))
        self.out.write(json.dumps(trial, separators=(",", ":")) + "\n")
        self.count += 1

    def save(self):
        """Close the trial stream and write counts, bias, RMSE and descriptive intervals."""
        if self.out.closed:
            return
        self.out.close()
        rows = []
        for r in self.rows.values():
            n = r["n"]
            r["bias"] = r["sum_error"] / n
            r["rmse"] = float(np.sqrt(r["sum_error2"] / n))
            if r["has_interval"]:
                for name in ["coverage", "detection"]:
                    k = r[name + "_count"]
                    r[name] = k / n
                    r[name + "_95ci"] = interval(k, n)
                r["detection_interpretation"] = (
                    "false-positive rate"
                    if max(abs(r["truth_min"]), abs(r["truth_max"])) < 1e-10
                    else "power"
                )
            rows.append(r)
        doc = {
            "schema": "lineA-exact-statistics/1",
            "script": self.name,
            "seed_index": os.environ.get("LINEA_COMPLETION_SEED_INDEX", "original"),
            "trial_count": self.count,
            "trial_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "conditions": rows,
            "interval_policy": "Exact Clopper-Pearson marginal 95% intervals; descriptive, not simultaneous certification",
            "noisy_coverage_policy": "Nominal ideal measurement intervals evaluated under specified error models; no asserted hardware guarantee",
        }
        if self.condition_guide is not None:
            doc["condition_guide"] = self.condition_guide
        (self.root / (self.name + "-summary.json")).write_text(
            json.dumps(doc, indent=2), encoding="utf-8"
        )
