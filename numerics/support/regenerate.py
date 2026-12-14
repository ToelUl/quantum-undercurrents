"""Regenerate the SM S1 symmetry scan or one SM S2 I statistical seed in a new
directory. The statistics job runs both witness and signed-current protocols and
saves their raw trials, conditioned RNG records and per-seed summaries.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

source = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("job", choices=("scan", "statistics"))
parser.add_argument("output", type=Path)
parser.add_argument("--seed", type=int, choices=range(20))
args = parser.parse_args()
if args.job == "statistics" and args.seed is None:
    parser.error("The statistics job requires a seed index between 0 and 19.")
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
env = dict(
    os.environ,
    PYTHONUTF8="1",
    PYTHONDONTWRITEBYTECODE="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
)
if args.job == "statistics":
    env.update(
        LINEA_RNG_MODE="conditioned",
        LINEA_PROVENANCE_DIR=str(out / "rng"),
        LINEA_COMPLETION_RECORDS=str(out / "records"),
        LINEA_COMPLETION_EXTRA="1",
        LINEA_COMPLETION_SEED_INDEX=str(args.seed),
    )
    scripts = [
        source / "statistics/generators" / name
        for name in ("a1_w_protocol.py", "a1_j_readout.py")
    ]
else:
    scripts = [source / "scan/run_va2.py"]
for script in scripts:
    with (out / (script.stem + ".txt")).open("w", encoding="utf8") as log:
        subprocess.run(
            [sys.executable, "-B", str(script)], cwd=out, env=env, stdout=log, check=True
        )
