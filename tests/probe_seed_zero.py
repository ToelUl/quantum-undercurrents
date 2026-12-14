"""Check the first r5 seed-0 condition on the Windows runner's actual BLAS kernels."""

import argparse
import atexit
from contextlib import redirect_stdout
import ctypes
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import winreg


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "numerics/support/statistics/seed-00/a1_j_readout-summary.json"
FLAGS = ("AVX2", "FMA3", "AVX512F", "AVX512CD", "AVX512BW", "AVX512DQ", "AVX512VL")


def loaded_core(package, symbol):
    """Identify the OpenBLAS DLL already loaded by the pinned Windows wheel."""
    folder = Path(package.__file__).resolve().parent.parent / (package.__name__ + ".libs")
    dll, = folder.glob("*openblas*.dll")
    module = ctypes.windll.kernel32.GetModuleHandleW
    module.argtypes = [ctypes.c_wchar_p]
    module.restype = ctypes.c_void_p
    handle = module(str(dll))
    if not handle:
        raise RuntimeError(f"{dll.name} is not loaded")
    query = getattr(ctypes.CDLL(str(dll), handle=handle), symbol)
    query.restype = ctypes.c_char_p
    return query().decode("ascii")


def measure_condition():
    import numpy
    from numpy._core._multiarray_umath import __cpu_features__
    import scipy

    sys.path.insert(0, str(ROOT))
    from numerics.support.statistics.generators import a1_j_readout as driver

    expected, = (row for row in json.loads(REFERENCE.read_bytes())["conditions"]
                 if row["part"] == "C-MC" and row["condition"] == ["chiral+", 708])

    class ConditionFinished(Exception):
        pass

    class FirstCondition(driver.Recorder):
        def record(self, part, condition, *args, **kwargs):
            if part != expected["part"] or condition != expected["condition"]:
                raise ValueError(f"Unexpected first condition: {part}, {condition}")
            super().record(part, condition, *args, **kwargs)
            if self.count == expected["n"]:
                raise ConditionFinished

    with tempfile.TemporaryDirectory() as work:
        os.environ["LINEA_COMPLETION_RECORDS"] = work
        rng = driver.StreamBook("a1_j_readout", 611, mode="conditioned", output=work)
        recorder = FirstCondition("a1_j_readout")
        atexit.unregister(rng.save)
        atexit.unregister(recorder.save)
        try:
            with redirect_stdout(io.StringIO()):
                driver.shot_budgets(driver.prepare_states(), rng, recorder)
        except ConditionFinished:
            pass
        finally:
            recorder.save()
        row, = json.loads((Path(work) / "a1_j_readout-summary.json").read_bytes())["conditions"]

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu, _ = winreg.QueryValueEx(key, "ProcessorNameString")
    fields = ("n", "detection_count", "sum_error")
    return {
        "cpu": cpu.strip(),
        "isa": {flag: bool(__cpu_features__[flag]) for flag in FLAGS},
        "numpy_core": loaded_core(numpy, "scipy_openblas_get_corename64_"),
        "scipy_core": loaded_core(scipy, "scipy_openblas_get_corename"),
        "observed": {key: row[key] for key in fields},
        "reference": {key: expected[key] for key in fields},
        "matched": all(row[key] == expected[key] for key in fields),
    }


def probe(core=None):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", LINEA_COMPLETION_SEED_INDEX="0")
    if core:
        env["OPENBLAS_CORETYPE"] = core
    child = subprocess.run([sys.executable, "-B", __file__, "--worker"], env=env,
                           stdout=subprocess.PIPE, text=True, check=True)
    result = json.loads(child.stdout)
    print(f"{core or 'Default'}: {json.dumps(result, sort_keys=True)}", flush=True)
    return result


def select_core():
    native = probe()
    if native["matched"]:
        return
    if not all(native["isa"].values()):
        raise SystemExit("Short check failed. The runner lacks CPU/OS support for the reference SkylakeX kernel.")
    if native["numpy_core"] == native["scipy_core"] == "SkylakeX":
        raise SystemExit("Short check failed with both libraries already using SkylakeX.")
    selected = probe("SkylakeX")
    if not (selected["matched"] and selected["numpy_core"] == selected["scipy_core"] == "SkylakeX"):
        raise SystemExit("Short check failed on the requested SkylakeX kernel.")
    if "GITHUB_ENV" in os.environ:
        with Path(os.environ["GITHUB_ENV"]).open("a", encoding="utf-8") as env:
            env.write("OPENBLAS_CORETYPE=SkylakeX\n")
    print("Run the full seed-0 regeneration with OPENBLAS_CORETYPE=SkylakeX.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    if parser.parse_args().worker:
        print(json.dumps(measure_condition()))
    else:
        select_core()
