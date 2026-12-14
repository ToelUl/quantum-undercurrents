"""Evaluate the two simulated detector arms at both hold angles for Sec. III and SM
S2 C. Writes ideal, nominal and stressed endpoint probabilities and the circuit
digest to stdout.
"""

from pathlib import Path
import json, math, sys, platform, hashlib, warnings
import circuit as c
from dataclasses import replace

u1, u2 = math.pi / 2, 3 * math.pi / 2
out = {
    "model_copy_sha256": hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest(),
    "python": sys.version,
    "platform": platform.platform(),
    "numpy": c.np.__version__,
    "scipy": c.scipy.__version__,
    "sampling": "deterministic density operators, no shots or RNG",
    "angles": [u1, u2],
    "cases": [],
}
with warnings.catch_warnings(record=True) as ws:
    for label, model in [
        ("nominal", c.Model()),
        ("double decoherence", replace(c.Model(), time_scale=2)),
        ("ideal", c.Model(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
    ]:
        for sign in [1, -1]:
            a, b = [float(c.simulate(sign, u, True, model)[0]) for u in (u1, u2)]
            j = sign * 3 / (7 * math.sqrt(14))
            out["cases"].append(
                dict(
                    model=label,
                    parameters=vars(model),
                    state=sign,
                    report=[a, b],
                    difference=a - b,
                    estimate=(a - b) / 4,
                    target=j,
                    absolute_difference_bias=abs(a - b - 4 * j),
                )
            )
    out["warnings"] = [str(w.message) for w in ws]
out["eta_sep"] = 1 / (1 + 9 * math.sqrt(130) / 28)
print(json.dumps(out, indent=2))
