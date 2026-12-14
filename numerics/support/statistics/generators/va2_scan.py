"""Build finite rings or graphs and test the product-antiunitary selection rule of
Sec. IV B and SM S1. The scan looks for occupation-basis conjugation, reflections
and compatible gauges. A single Schmidt-vector edge is basis dependent at
degeneracy. The published class counts include only resolved rank-three-or-higher
states satisfying the eligibility filter in summarise().
"""

import itertools
import numpy as np

TOL_DEG = 1e-8  # eigenvalue degeneracy
TOL_SCH = 1e-7  # Schmidt-value degeneracy / zero
TOL_INV = 1e-8  # antiunitary invariance


def basis(N, n):
    """Enumerate site occupations in fixed-particle-number order.

    Args:
        N: Number of sites.
        n: Particle number of one species.

    Returns:
        Lexicographically ordered tuples of occupied sites.
    """
    return [tuple(c) for c in itertools.combinations(range(N), n)]


def perm_sign(lst):
    """Compute the fermionic sign from reordering occupied sites.

    Args:
        lst: Sequence of mapped site indices.

    Returns:
        +1 for even, -1 for odd inversion count.
    """
    s = 1
    for i in range(len(lst)):
        for j in range(i + 1, len(lst)):
            if lst[i] > lst[j]:
                s = -s
    return s


def species_H(N, n, hops, eps, stat):
    """Assemble a one-species fixed-number Hamiltonian.

    Args:
        N: Number of sites.
        n: Particle number.
        hops: Directed triples (i,j,amplitude) multiplying creation at j and annihilation at
            i; the adjoint is added.
        eps: On-site energies by site.
        stat: 'F' for fermions or 'B' for hard-core bosons.

    Returns:
        Hermitian matrix and the ordered occupation basis.
    """
    B = basis(N, n)
    idx = {s: k for k, s in enumerate(B)}
    H = np.zeros((len(B), len(B)), complex)
    for k, S in enumerate(B):
        H[k, k] += sum(eps[a] for a in S)
        for i, j, amp in hops:
            for ii, jj, aa in ((i, j, amp), (j, i, np.conj(amp))):
                if ii in S and jj not in S:
                    L = list(S)
                    sg = 1
                    if stat == "F":
                        sg *= (-1) ** sum(1 for x in L if x < ii)
                    L.remove(ii)
                    if stat == "F":
                        sg *= (-1) ** sum(1 for x in L if x < jj)
                    L.append(jj)
                    H[idx[tuple(sorted(L))], k] += aa * sg
    return H, B


def site_map_op(B, f, stat):
    """Represent a site permutation on fixed-number configurations.

    Args:
        B: Ordered occupation basis.
        f: Map taking a site to its image.
        stat: 'F' includes the fermionic permutation sign; 'B' uses positive signs.

    Returns:
        Matrix taking each configuration to the mapped configuration.
    """
    idx = {s: k for k, s in enumerate(B)}
    U = np.zeros((len(B), len(B)))
    for k, S in enumerate(B):
        mapped = [f(a) for a in S]
        sg = perm_sign(mapped) if stat == "F" else 1
        U[idx[tuple(sorted(mapped))], k] = sg
    return U


def build(N, n, hopsA, hopsB, epsA, epsB, Vab, stat="F"):
    """Combine two distinguishable species and their density interaction.

    Args:
        N: Number of sites.
        n: Particle number per species.
        hopsA: Hopping triples for A.
        hopsB: Hopping triples for B.
        epsA: On-site energies for A.
        epsB: On-site energies for B.
        Vab: Interaction energy matrix indexed by A site, then B site.
        stat: Particle statistics within each species, 'F' or 'B'.

    Returns:
        Joint Hamiltonian in A-major order and the common local occupation basis.
    """
    HA, B = species_H(N, n, hopsA, epsA, stat)
    HB, _ = species_H(N, n, hopsB, epsB, stat)
    d = len(B)
    diag = np.array([sum(Vab[a, b] for a in SA for b in SB) for SA in B for SB in B])
    H = np.kron(HA, np.eye(d)) + np.kron(np.eye(d), HB) + np.diag(diag)
    return H, B


def ring_hops(N, t, phi):
    """Generate forward bonds with the uniform orientation of Eq. (19).

    Args:
        N: Number of ring sites.
        t: Hopping coefficients indexed by source site.
        phi: Peierls angles per bond in radians, whose sum is the total flux.

    Returns:
        List of forward hopping triples including the minus sign.
    """
    return [(a, (a + 1) % N, -t[a] * np.exp(1j * phi[a])) for a in range(N)]


def gauge_op(B, chi):
    """Lift local phase changes to the occupation basis.

    Args:
        B: Fixed-number configurations.
        chi: Gauge angles by site in radians.

    Returns:
        Diagonal occupation-space unitary.
    """
    return np.diag([np.exp(1j * sum(chi[a] for a in S)) for S in B])


def conj_gauge(phases):
    """Integrate the phase difference needed to restore conjugated hopping.

    Args:
        phases: Forward bond phases in cyclic site order, in radians.

    Returns:
        Site angles anchored at zero; the closing bond is checked against H.
    """
    chi = [0.0]
    for th in phases[:-1]:
        chi.append(chi[-1] + 2 * th)
    return chi


def _monomial(U):
    """Read the permutation and phases of a monomial unitary.

    Args:
        U: Unitary with one nonzero entry per row and column.

    Returns:
        Source column and complex phase indexed by destination row.
    """
    sig = np.argmax(np.abs(U), axis=1)
    ph = U[np.arange(U.shape[0]), sig]
    return sig, ph


CROSS_CENTERS = (
    True  # v0.2: also enumerate species-dependent mirror centers (P_cA K) x (P_cB K)
)


def antiunitaries(H, N, B, stat, phA=None, phB=None):
    """Find candidate product conjugations that leave H invariant.

    Args:
        H: Joint Hamiltonian in the occupation basis.
        N: Number of sites.
        B: Ordered occupation configurations.
        stat: Fermion or hard-core-boson convention.
        phA: Optional forward bond phases for A.
        phB: Optional forward bond phases for B.

    Returns:
        Pairs (name,U) passing the residual test for U H* U-adjoint = H.
    """
    if not CROSS_CENTERS:
        return _antiunitaries_same(H, N, B, stat, phA, phB)
    bases = [("K", np.eye(len(B)))]
    for c in range(N):
        bases.append((f"P{c}K", site_map_op(B, lambda a, c=c: (c - a) % N, stat)))
    gA = gauge_op(B, conj_gauge(phA)) if phA is not None else None
    gB = gauge_op(B, conj_gauge(phB)) if phB is not None else None
    sideA, sideB = [], []
    for name, u in bases:
        sideA.append((name, u))
        sideB.append((name, u))
        if gA is not None:
            sideA.append(("G" + name, gA @ u))
        if gB is not None:
            sideB.append(("G" + name, gB @ u))
    monoA = [(nm, _monomial(u)) for nm, u in sideA]
    monoB = [(nm, _monomial(u)) for nm, u in sideB]
    d = len(B)
    Hc = H.conj()
    out = []
    for na, (sa, pa) in monoA:
        for nb, (sb, pb) in monoB:
            sig = (sa[:, None] * d + sb[None, :]).ravel()
            ph = (pa[:, None] * pb[None, :]).ravel()
            Y = ph[:, None] * Hc[np.ix_(sig, sig)] * ph.conj()[None, :]
            if np.linalg.norm(Y - H) < 1e-9:
                U = np.zeros((d * d, d * d), complex)
                U[np.arange(d * d), sig] = ph
                out.append((f"{na}|{nb}", U))
    return out


def _antiunitaries_same(H, N, B, stat, phA=None, phB=None):
    """Check the historical common-reflection-center candidate family.

    Args:
        H: Joint Hamiltonian.
        N: Number of sites.
        B: Occupation basis.
        stat: Particle statistics.
        phA: Optional gauge phases for A.
        phB: Optional gauge phases for B.

    Returns:
        Accepted common-center names and joint unitaries.
    """
    out = []
    bases = [("K", np.eye(len(B)))]
    for c in range(N):
        bases.append((f"P{c}K", site_map_op(B, lambda a, c=c: (c - a) % N, stat)))
    gA = gauge_op(B, conj_gauge(phA)) if phA is not None else None
    gB = gauge_op(B, conj_gauge(phB)) if phB is not None else None
    for name, u in bases:
        cands = [(name, np.kron(u, u))]
        if gA is not None or gB is not None:
            ua = u if gA is None else gA @ u
            ub = u if gB is None else gB @ u
            cands.append(("G" + name, np.kron(ua, ub)))
        for nm, U in cands:
            if np.linalg.norm(U @ H.conj() @ U.conj().T - H) < 1e-9:
                out.append((nm, U))
    return out


def translation(N, B, stat):
    """Represent simultaneous translation by one site modulo N.

    Args:
        N: Number of ring sites.
        B: Fixed-number basis.
        stat: Particle statistics for permutation signs.

    Returns:
        Unitary on the A-B product space.
    """
    t = site_map_op(B, lambda a: (a + 1) % N, stat)
    return np.kron(t, t)


def eigenstates(H, T=None):
    """Resolve energy multiplets by translation when available.

    Args:
        H: Hermitian joint Hamiltonian.
        T: Optional commuting joint translation.

    Returns:
        Triples of energy, normalized vector and unresolved-degeneracy flag.
    """
    e, v = np.linalg.eigh(H)
    out, i = [], 0
    while i < len(e):
        j = i
        while j + 1 < len(e) and abs(e[j + 1] - e[i]) < TOL_DEG:
            j += 1
        D = v[:, i : j + 1]
        if D.shape[1] == 1:
            out.append((e[i], D[:, 0], False))
        elif T is not None:
            m = D.conj().T @ T @ D
            w, u = np.linalg.eig(m)
            # resolve; flag if momentum still degenerate
            for k in range(len(w)):
                same = np.sum(np.abs(w - w[k]) < 1e-7)
                vec = D @ u[:, k]
                out.append((e[i], vec / np.linalg.norm(vec), same > 1))
        else:
            for k in range(D.shape[1]):
                out.append((e[i], D[:, k], True))
        i = j + 1
    return out


def analyse(psi, H, d, thetas):
    """Measure the largest SVD-channel current and test symmetry on a pure state.

    Args:
        psi: Normalized vector with A as the leading tensor index.
        H: Joint Hamiltonian.
        d: Local Hilbert-space dimension.
        thetas: Candidate (name,U) pairs implementing U times conjugation.

    Returns:
        Rank, weight-resolution flag, maximum edge magnitude, negativity, witness,
        marginal imaginarity diagnostic and maximum symmetry overlap. At repeated
        weights this edge value alone cannot identify a complete-block current.
    """
    M = psi.reshape(d, d)
    Uu, s, Vh = np.linalg.svd(M)
    r = int(np.sum(s > TOL_SCH))
    p = s[:r] ** 2
    sch_nondeg = r <= 1 or np.min(np.diff(np.sort(p))) > TOL_SCH
    if r >= 2:
        P = np.array([np.kron(Uu[:, k], Vh[k, :]) for k in range(r)]).T
        Hs = P.conj().T @ H @ P
        J = 2 * np.imag(np.outer(s[:r], s[:r]) * Hs)
        Jmax = float(np.abs(J).max())
    else:
        Jmax = 0.0
    Nneg = (s.sum() ** 2 - 1) / 2
    W = (np.sum(np.abs(np.diag(M))) ** 2 - 1) / 2
    rA = M @ M.conj().T
    DA = 0.5 * np.sum(np.abs(np.linalg.eigvalsh(rA - rA.conj())))
    inv = max([abs(np.vdot(psi, U @ psi.conj())) for _, U in thetas], default=0.0)
    return dict(r=r, sch_nondeg=sch_nondeg, J=Jmax, N=Nneg, W=W, DA=DA, inv=inv)


def run_instance(N, n, hopsA, hopsB, epsA, epsB, Vab, stat, use_T, nstates=None):
    """Evaluate each selected energy eigenstate of a finite model.

    Args:
        N: Number of sites.
        n: Particle number per species.
        hopsA: Hopping triples for A.
        hopsB: Hopping triples for B.
        epsA: On-site energies for A.
        epsB: On-site energies for B.
        Vab: Pair interaction by occupied sites.
        stat: Fermion or hard-core-boson statistics.
        use_T: Whether to try resolving energy degeneracy by translation.
        nstates: Optional positive limit on energy-ordered states.

    Returns:
        State diagnostics and the accepted product antiunitary labels.
    """
    H, B = build(N, n, hopsA, hopsB, epsA, epsB, Vab, stat)
    d = len(B)
    phA = [np.angle(-h[2]) for h in hopsA] if len(hopsA) == N else None
    phB = [np.angle(-h[2]) for h in hopsB] if len(hopsB) == N else None
    thetas = antiunitaries(H, N, B, stat, phA, phB)
    T = translation(N, B, stat) if use_T else None
    if T is not None and np.linalg.norm(T @ H - H @ T) > 1e-9:
        T = None
    res = []
    states = eigenstates(H, T)
    if nstates:
        states = states[:nstates]
    for E, psi, deg in states:
        a = analyse(psi, H, d, thetas)
        a.update(E=E, deg=deg)
        res.append(a)
    return res, [nm for nm, _ in thetas]


def Vring(N, onsite, v1=0.0, v2=0.0):
    """Assign diagonal and neighboring displacement interactions.

    Args:
        N: Ring size.
        onsite: Energy for coincident sites.
        v1: Energy contribution for B one step ahead of A.
        v2: Energy contribution for B one step behind A.

    Returns:
        A-site/B-site matrix; coincident displacement classes add on short rings.
    """
    V = np.zeros((N, N))
    for a in range(N):
        V[a, a] += onsite
        V[a, (a + 1) % N] += v1  # B one step ccw of A
        V[a, (a - 1) % N] += v2  # B one step cw of A
    return V


def summarise(label, allres):
    """Count the eligible states entering the SM symmetry scan.

    Args:
        label: Parameter-class name for the printed row.
        allres: Per-state dictionaries from run_instance().

    Returns:
        Text row, eligible states, invariant subset and remaining subset.
    """
    valid = [x for x in allres if (not x["deg"]) and x["sch_nondeg"] and x["r"] >= 3]
    pz = [x for x in valid if x["inv"] > 1 - TOL_INV]
    pn = [x for x in valid if x["inv"] <= 1 - TOL_INV]
    line = f"{label:<46s} valid={len(valid):5d} | invariant: {len(pz):5d}, max J={max([x['J'] for x in pz], default=0):.1e}"
    if pn:
        Js = np.array([x["J"] for x in pn])
        line += f" | non-invariant: {len(pn):5d}, J>1e-6: {np.mean(Js > 1e-6) * 100:5.1f}%, median J={np.median(Js):.2e}"
    else:
        line += " | non-invariant:     0"
    return line, valid, pz, pn
