"""Run the seeded finite symmetry scan reported in SM S1, Table S1. Twelve parameter
classes cover clean rings, disorder, reflected interactions and particle
statistics. The scan labels use historical names; eligibility excludes unresolved
multiplets and degenerate occupied weights.
"""

import numpy as np
from va2_scan import Vring, ring_hops, run_instance, summarise

rng = np.random.default_rng(20261105)
U = 8.0
out_lines = []


def uniform(N, t, Phi):
    """Distribute a total twist equally over forward hopping bonds.

    Args:
        N: Ring size.
        t: Common signed hopping coefficient.
        Phi: Total flux in radians.

    Returns:
        Forward bond triples for ring_hops().
    """
    return ring_hops(N, [t] * N, [Phi / N] * N)


# ---------------- Class 1/2: translation-invariant rings, n = 1 ----------------
fluxes = [(0.0, np.pi), (0.3, np.pi), (0.3, 0.7), (1.1, 2.3), (0.0, 0.0)]
for label, (v1, v2) in [
    ("C1 ring n=1, V symmetric (V0, V+-1=0.7)", (0.7, 0.7)),
    ("C1b ring n=1, onsite only", (0.0, 0.0)),
    ("C2 ring n=1, V_odd (V+1=0.7, V-1=-0.3)", (0.7, -0.3)),
]:
    allres = []
    for N in range(3, 9):
        for pA, pB in fluxes:
            res, _ = run_instance(
                N,
                1,
                uniform(N, 1, pA),
                uniform(N, 1, pB),
                [0] * N,
                [0] * N,
                Vring(N, -U, v1, v2),
                "F",
                True,
            )
            allres += res
    line, *_ = summarise(label, allres)
    out_lines.append(line)


# ---------------- Class 3: reflection-symmetric, NOT translation-invariant, random ----------------
def random_reflection_symmetric(N, flux=True):
    # mirror a -> -a mod N ; bond (a,a+1) <-> bond (-a-1,-a)
    """Sample bonds and on-site energies respecting the reflection a to -a.

    Args:
        N: Ring size.
        flux: Whether to draw nonzero bond phases.

    Returns:
        Bond strengths, phases and site energies from the declared scan RNG.
    """
    t = np.zeros(N)
    th = np.zeros(N)
    for a in range(N):
        b = (-a - 1) % N
        if b < a:
            continue
        t[a] = t[b] = rng.uniform(0.5, 1.5)
        th[a] = th[b] = rng.uniform(-np.pi, np.pi) if flux else 0.0
    eps = np.zeros(N)
    for a in range(N):
        b = (-a) % N
        if b < a:
            continue
        eps[a] = eps[b] = rng.normal(0, 0.5)
    return t, th, eps


def random_V_reflection(N):
    """Draw a density interaction invariant under simultaneous reflection.

    Args:
        N: Ring size.

    Returns:
        Symmetric-under-reflection interaction matrix with an on-site attraction.
    """
    V = np.zeros((N, N))
    for a in range(N):
        for b in range(N):
            a2, b2 = (-a) % N, (-b) % N
            if (a2, b2) < (a, b):
                continue
            val = rng.normal(0, 1.0) + (-U if a == b else 0.0)
            V[a, b] = V[a2, b2] = val
    return V


allres = []
for trial in range(150):
    N = int(rng.integers(3, 8))
    tA, thA, eA = random_reflection_symmetric(N)
    tB, thB, eB = random_reflection_symmetric(N)
    res, th = run_instance(
        N,
        1,
        ring_hops(N, tA, thA),
        ring_hops(N, tB, thB),
        eA,
        eB,
        random_V_reflection(N),
        "F",
        False,
    )
    allres += res
line, valid3, pz3, pn3 = summarise("C3 random mirror-symmetric, flux, no transl.", allres)
out_lines.append(line)

# ---------------- Class 4: generic random (no symmetry), with and without flux ----------------
for label, flux in [
    ("C4a generic random, complex phases", True),
    ("C4b generic random, real H", False),
]:
    allres = []
    for trial in range(150):
        N = int(rng.integers(3, 8))
        tA, tB = rng.uniform(0.5, 1.5, N), rng.uniform(0.5, 1.5, N)
        thA = rng.uniform(-np.pi, np.pi, N) if flux else np.zeros(N)
        thB = rng.uniform(-np.pi, np.pi, N) if flux else np.zeros(N)
        V = rng.normal(0, 1.0, (N, N)) - U * np.eye(N)
        res, _ = run_instance(
            N,
            1,
            ring_hops(N, tA, thA),
            ring_hops(N, tB, thB),
            rng.normal(0, 0.5, N),
            rng.normal(0, 0.5, N),
            V,
            "F",
            False,
        )
        allres += res
    line, *_ = summarise(label, allres)
    out_lines.append(line)

# ---------------- Class 5: n = 2 per species (fermions, hard-core bosons) ----------------
for stat in ["F", "B"]:
    for label, (v1, v2) in [
        (f"C5 ring n=2 [{stat}], V symmetric", (0.7, 0.7)),
        (f"C5 ring n=2 [{stat}], V_odd", (0.7, -0.3)),
    ]:
        allres = []
        for N in range(4, 8):
            for pA, pB in [(0.0, np.pi), (0.3, 0.7), (1.1, 2.3)]:
                res, _ = run_instance(
                    N,
                    2,
                    uniform(N, 1, pA),
                    uniform(N, 1, pB),
                    [0] * N,
                    [0] * N,
                    Vring(N, -U, v1, v2),
                    stat,
                    True,
                )
                allres += res
        line, *_ = summarise(label, allres)
        out_lines.append(line)

# n = 2 random mirror-symmetric (fermions), no translation
allres = []
for trial in range(25):
    N = int(rng.integers(4, 7))
    tA, thA, eA = random_reflection_symmetric(N)
    tB, thB, eB = random_reflection_symmetric(N)
    res, _ = run_instance(
        N,
        2,
        ring_hops(N, tA, thA),
        ring_hops(N, tB, thB),
        eA,
        eB,
        random_V_reflection(N),
        "F",
        False,
    )
    allres += res
line, *_ = summarise("C5c n=2 [F] random mirror-symmetric, flux", allres)
out_lines.append(line)

print("\n".join(out_lines))

# ---------------- Detail table: frustrated pair flux (phi_A=0, phi_B=pi), n=1, ground doublet ----------------
print("\nGround chiral doublet, phi_A=0, phi_B=pi, U=8, n=1")
print(" N | V        | deg | J_S true | N_neg  | W      | W/N    | D_A    | invariant")
for N in range(3, 9):
    for vlab, (v1, v2) in [("sym 0.7", (0.7, 0.7)), ("odd .7/-.3", (0.7, -0.3))]:
        res, th = run_instance(
            N,
            1,
            uniform(N, 1, 0.0),
            uniform(N, 1, np.pi),
            [0] * N,
            [0] * N,
            Vring(N, -U, v1, v2),
            "F",
            True,
            nstates=2,
        )
        x = res[0]
        print(
            f" {N} | {vlab:<9s}| {str(bool(x['deg'])):<4s}| {x['J']:.2e} | {x['N']:.4f} | {x['W']:.4f} | {x['W'] / x['N']:.4f} | {x['DA']:.4f} | {x['inv']:.3f}"
        )

# ---------------- v0.2: shifted-mirror class V(r) = V(1 - r) (V_odd about 0 nonzero), needs c_A != c_B ----------------
rng2 = np.random.default_rng(20261106)


def Vshift(N):
    """Sample a shifted-center mirror potential with V(r)=V(1-r).

    Args:
        N: Ring size.

    Returns:
        Interaction matrix indexed by A and B sites; r=(b-a) modulo N.
    """
    f = np.zeros(N)
    for r in range(N):
        s = (1 - r) % N
        if s < r:
            continue
        f[r] = f[s] = rng2.normal(0, 1.0)
    f[0] = f[1] = -U
    return np.array([[f[(b - a) % N] for b in range(N)] for a in range(N)])


allres = []
for N in range(3, 9):
    for pA, pB in fluxes:
        res, _ = run_instance(
            N, 1, uniform(N, 1, pA), uniform(N, 0.7, pB), [0] * N, [0] * N, Vshift(N), "F", True
        )
        allres += res
line, *_ = summarise("C2b ring n=1, shifted mirror V(r)=V(1-r)", allres)
print(line)
