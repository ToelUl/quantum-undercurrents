"""Reconstruct the modeled cold-atom interaction geometry, snapshot count budget and
two-qutrit endpoint bias (Secs. III B and V, SM S2 C and F). Reads geometry.json and
probe.json and prints deterministic checks; accepted position shots and
calibration trials have different denominators.
"""

import hashlib, json, math, platform, sys
from pathlib import Path
import numpy as np

data = Path(__file__).resolve().parent
geom = data / "geometry.json"
probe = data / "probe.json"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
v = np.array(json.loads(geom.read_text())["target"]["V_over_t"])
# Site-product model, +j_avg member of the ground doublet.
T = np.roll(np.eye(3), 1, axis=0)
I = np.eye(3)
A = np.kron(T, I)
B = np.kron(I, T)
diag = np.array([v[(b - a) % 3] for a in range(3) for b in range(3)])
H = -(A + A.T) + (B + B.T) + np.diag(diag)
e, X = np.linalg.eigh(H)
G = X[:, np.isclose(e, e[0], rtol=0, atol=1e-10)]
current = 1j * (A - A.T - B + B.T) / 6
assert G.shape == (9, 2)
jphys, P = np.linalg.eigh(G.conj().T @ current @ G)
psi = G @ P[:, -1]
M = psi.reshape(3, 3)
p, U = np.linalg.eigh(M @ M.conj().T)
states = [np.kron(np.outer(u, u.conj()), I) @ psi for u in U.T]
edges = np.array([[2 * np.vdot(a, H @ b).imag for b in states] for a in states])
neg = ((np.sqrt(p).sum()) ** 2 - 1) / 2
rel = np.array([sum(abs(M[a, (a + r) % 3]) ** 2 for a in range(3)) for r in range(3)])
w = np.sqrt(3) / 9 * np.array([v[2] - v[1], v[0] - v[2], v[1] - v[0]])
signal = float(w @ rel)
assert abs(abs(signal) - abs(edges).max()) < 1e-12
# count for two-sided 95% Hoeffding half-width < |J|/2, per iid accepted shot.
N = math.floor(2 * np.ptp(w) ** 2 * math.log(40) / signal**2) + 1
cases = json.loads(probe.read_text(encoding="utf-8-sig"))["cases"]
A0 = 12 / (7 * math.sqrt(14))
h = math.sqrt(math.log(100) / 20000)
results = {}
for m in ("nominal", "double decoherence"):
    dp, dm = [x["difference"] for x in cases if x["model"] == m]
    results[m] = dict(
        gain=(dp - dm) / (2 * A0), offset=(dp + dm) / 2, biasmax=max(A0 - dp, A0 + dm)
    )
ts = 20 * 1.7 / 4.2
output = dict(
    python=sys.version,
    numpy=np.__version__,
    system=platform.platform(),
    seed=None,
    inputs={p.name: sha(p) for p in (probe, geom)},
    script=sha(Path(__file__)),
    gate_model="arithmetic from release output",
    ideal_difference=A0,
    h=h,
    capmax=A0 / 2 - h,
    margin=A0 - 2 * (0.210 + h),
    fit=results,
    tau_in_hopping_units_if_scales_combined=ts,
    ramp_survival_if_pair_lifetime_exponential=math.exp(-5 / ts),
    tau_for_one_percent_loss=-5 / math.log(0.99),
    branch="positive eigenvalue of projected physical current, tA=1,tB=-1, zero flux, ground energy",
    v=v.tolist(),
    weights=sorted(p.tolist(), reverse=True),
    negativity=neg,
    largest_J=float(abs(edges).max()),
    relative_position_probabilities=rel.tolist(),
    scores=w.tolist(),
    snapshot_mean=signal,
    count=N,
    shot_assumptions="ideal independent calibrated relative-position outcomes, two-sided 95% width below half signal; excludes loss and all auxiliary settings",
)
print(json.dumps(output, indent=2))
