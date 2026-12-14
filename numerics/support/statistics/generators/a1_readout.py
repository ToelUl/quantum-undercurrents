"""Model the 13-setting witness (SM S2 G, S4 A) and momentum readout (SM S2 H).
In the order (a,b),
use sigma-plus = ket(b)bra(a) and Y = -i(sigma-plus - its adjoint). This sign
fixes the reconstruction of bra(aa) rho ket(bb). The momentum pre-rotation reuses
the same local measurement settings.
"""

import numpy as np
from scipy.linalg import expm
if __package__:
    from . import a1_common as C
else:
    import a1_common as C

N = 3
ALPHA = 0.05
PAIRS = [(0, 1), (0, 2), (1, 2)]
M_SET = 4 * len(PAIRS) + 1
LOGF = np.log(2 * M_SET / ALPHA)
SETTINGS = [
    (a, b, kA, kB)
    for (a, b) in PAIRS
    for (kA, kB) in [("X", "X"), ("Y", "Y"), ("X", "Y"), ("Y", "X")]
]


def gen(a, b, phi):
    """Construct a single resonant bond generator.

    Args:
        a: First label in the addressed pair.
        b: Second label in the pair.
        phi: Phase of the hopping in radians.

    Returns:
        Hermitian generator with element [a,b]=exp(-i*phi).
    """
    G = np.zeros((N, N), complex)
    G[a, b] = np.exp(-1j * phi)
    G[b, a] = np.exp(1j * phi)
    return G


def target(a, b, kind):
    """Build the signed quadrature associated with a paired-label readout.

    Args:
        a: First label.
        b: Second label.
        kind: Quadrature 'X' or 'Y' in the module convention.

    Returns:
        3 by 3 observable, zero on the spectator level.
    """
    sp = np.zeros((N, N), complex)
    sp[b, a] = 1  # sigma_+ = |b><a|
    return sp + sp.conj().T if kind == "X" else -1j * (sp - sp.conj().T)


def Zab(a, b):
    """Construct the signed site-label contrast.

    Args:
        a: Label scored +1.
        b: Label scored -1.

    Returns:
        3 by 3 diagonal observable.
    """
    Z = np.zeros((N, N))
    Z[a, a] = 1
    Z[b, b] = -1
    return Z


PHI = {}
for a, b in PAIRS:
    for kind in "XY":
        for phi in np.arange(4) * np.pi / 2:
            Uq = expm(-1j * np.pi / 4 * gen(a, b, phi))
            if np.allclose(Uq.conj().T @ Zab(a, b) @ Uq, target(a, b, kind), atol=1e-12):
                PHI[(a, b, kind)] = phi
                break
assert len(PHI) == 6, PHI

DINT = np.diag([-1.0 if x // N == x % N else 0.0 for x in range(N * N)])


def fixed(x, y):
    """Specify fixed error offsets for the two species.

    Args:
        x: Offset for A.
        y: Offset for B in the same units.

    Returns:
        Zero-argument callable returning the two offsets on each setting.
    """
    return lambda: (x, y)


def gauss(s, rng):
    """Make a per-setting Gaussian error sampler.

    Args:
        s: Standard deviation in the error parameter's units.
        rng: Generator for independent A and B draws.

    Returns:
        Zero-argument sampler marked as random.
    """

    def draw():
        """Draw independent zero-mean errors for A and B for one setting.

        Returns:
            Two offsets in the units of the enclosing Gaussian model.
        """
        return tuple(rng.normal(0, s, 2))

    draw.random = True
    return draw


def is_random(err):
    """Identify settings with stochastic area or phase error.

    Args:
        err: Measurement error dictionary.

    Returns:
        True if either of the two error samplers is marked random.
    """
    return any(getattr(err[x], "random", False) for x in ["eta", "dphi"])


IDEAL = dict(eta=fixed(0, 0), dphi=fixed(0, 0))


def pulse(a, b, kA, kB, eA, eB, dA, dB, kappa):
    """Construct the two-site quadrature readout pulse for an addressed pair.

    Args:
        a: First addressed label.
        b: Second addressed label.
        kA: A quadrature, X or Y.
        kB: B quadrature, X or Y.
        eA: Fractional area error on A.
        eB: Fractional area error on B.
        dA: Phase offset on A in radians.
        dB: Phase offset on B in radians.
        kappa: Residual on-site attraction in readout-hopping units.

    Returns:
        9 by 9 joint pulse unitary.
    """
    GA = (1 + eA) * gen(a, b, PHI[(a, b, kA)] + dA)
    GB = (1 + eB) * gen(a, b, PHI[(a, b, kB)] + dB)
    Hp = np.kron(GA, np.eye(N)) + np.kron(np.eye(N), GB) + kappa * DINT
    return expm(-1j * np.pi / 4 * Hp)


def confusion(r, loss):
    """Compute conditional site-detection probabilities including loss.

    Args:
        r: Probability of a wrong label conditional on survival.
        loss: Independent single-atom loss probability.

    Returns:
        4 by 3 column-stochastic matrix; row 3 denotes loss.
    """
    Cm = np.zeros((N + 1, N))
    for i in range(N):
        for j in range(N):
            Cm[j, i] = (1 - loss) * ((1 - r) if i == j else r / 2)
        Cm[N, i] = loss
    return Cm


def outcome_values(a, b):
    """Assign the signed local detector score to each outcome.

    Args:
        a: Label scored +1.
        b: Label scored -1.

    Returns:
        Scores by native label, including zero for a spectator or loss.
    """
    o = np.zeros(N + 1)
    o[a] = 1
    o[b] = -1
    return o


def setting_distributions(rho, err, U_pre=None):
    """Predict all joint labeling probabilities after the pulses.

    Args:
        rho: 9 by 9 site-basis state.
        err: Pulse, loss and label-confusion settings.
        U_pre: Optional 9 by 9 rotation applied before measurement.

    Returns:
        Thirteen 4 by 4 outcome distributions; the last uses no readout pulse.
    """
    if U_pre is not None:
        rho = U_pre @ rho @ U_pre.conj().T
    Cm = confusion(err.get("r", 0.0), err.get("loss", 0.0))
    dists = []
    for a, b, kA, kB in SETTINGS:
        eA, eB = err["eta"]()
        dA, dB = err["dphi"]()
        Up = pulse(a, b, kA, kB, eA, eB, dA, dB, err.get("kappa", 0.0))
        P = np.real(np.diag(Up @ rho @ Up.conj().T)).clip(0).reshape(N, N)
        dists.append(Cm @ P @ Cm.T)
    P = np.real(np.diag(rho)).clip(0).reshape(N, N)
    dists.append(Cm @ P @ Cm.T)
    return dists


def estimates(dists, M=None, rng=None):
    """Recover paired coherences and label populations from the 13 settings.

    Args:
        dists: Outcome distributions in SETTINGS order followed by the population setting.
        M: Trials per setting; None uses exact expectations.
        rng: Multinomial generator required for finite M.

    Returns:
        Three complex bra(aa) rho ket(bb) values, full detected populations and the four
        real correlators per pair.
    """
    vals = []
    for s, (a, b, kA, kB) in enumerate(SETTINGS):
        o = outcome_values(a, b)
        Ov = np.outer(o, o)
        P = dists[s]
        if M is None:
            vals.append(np.sum(P * Ov))
        else:
            if not np.isfinite(P).all() or np.any(P < 0) or P.sum() <= 0:
                raise ValueError("Invalid readout distribution")
            cnt = rng.multinomial(M, (P / P.sum()).ravel()).reshape(N + 1, N + 1)
            vals.append(np.sum(cnt * Ov) / M)
    vals = np.array(vals).reshape(len(PAIRS), 4)
    c = 0.25 * (vals[:, 0] - vals[:, 1] + 1j * vals[:, 2] + 1j * vals[:, 3])
    if not np.isfinite(dists[-1]).all() or np.any(dists[-1] < 0) or dists[-1].sum() <= 0:
        raise ValueError("Invalid population distribution")
    Pq = dists[-1] / dists[-1].sum()
    if M is not None:
        Pq = rng.multinomial(M, Pq.ravel()).reshape(N + 1, N + 1) / M
    return c, Pq, vals


def single_shot_sd(dists):
    """Compute each correlator's single-copy standard deviation.

    Args:
        dists: Detector probability tables for the 13 settings.

    Returns:
        3 by 4 array indexed by pair and quadrature combination.
    """
    sd = []
    for s, (a, b, kA, kB) in enumerate(SETTINGS):
        o = outcome_values(a, b)
        Ov = np.outer(o, o)
        P = dists[s] / dists[s].sum()
        m1 = np.sum(P * Ov)
        m2 = np.sum(P * Ov**2)
        sd.append(np.sqrt(max(m2 - m1**2, 0)))
    return np.array(sd).reshape(len(PAIRS), 4)


# ---------------------------------------------------------------- momentum-pair readout of J^(T) (restricted family)
Qm = C.momentum_states()
QPROJ = [np.kron(np.outer(Qm[:, q], Qm[:, q].conj()), np.eye(N)) for q in range(N)]
EDGES = [(0, 1), (1, 2), (2, 0)]


def JT_obs(rho, H):
    """Evaluate the fixed momentum-projector currents of Eq. (22).

    Args:
        rho: Joint density operator.
        H: Hamiltonian in the same basis.

    Returns:
        3 by 3 signed matrix J[destination,source]. Comparison with a quantum
        undercurrent requires the complete marginal blocks.
    """
    return np.array(
        [
            [2 * np.imag(np.trace(rho @ QPROJ[a] @ H @ QPROJ[b])) for b in range(N)]
            for a in range(N)
        ]
    )


def circ(J):
    """Average the three oriented momentum edges in Eq. (29).

    Args:
        J: 3 by 3 destination-first current matrix.

    Returns:
        Signed mean around 1 to 0 to 2 to 1 using zero-based momentum labels.
    """
    return np.mean([J[q, qp] for q, qp in EDGES])


def U_pre(K, phA=None, phB=None, Uerr=None):
    """Rotate a selected momentum-pair sector to matched site labels.

    Args:
        K: Total momentum index modulo three.
        phA: Optional three A output phases in radians.
        phB: Optional three B output phases in radians.
        Uerr: Optional additional joint unitary acting after the nominal rotations.

    Returns:
        Joint pre-rotation mapping (q,K-q) to (q,q) up to the selected errors.
    """
    UA = Qm.conj().T.copy()  # rows: <q|
    UB = np.array([Qm[:, (K - q) % N].conj() for q in range(N)])
    if phA is not None:
        UA = np.diag(np.exp(1j * np.asarray(phA))) @ UA
    if phB is not None:
        UB = np.diag(np.exp(1j * np.asarray(phB))) @ UB
    U = np.kron(UA, UB)
    if Uerr is not None:
        U = Uerr @ U
    return U


def sector_H(H, K):
    """Restrict the site Hamiltonian to a momentum-pair sector.

    Args:
        H: Joint Hamiltonian.
        K: Total momentum index modulo three.

    Returns:
        3 by 3 compression in the pair basis.
    """
    P = C.pair_basis(K)
    return P.conj().T @ H @ P


def _sector_edges(coherences, h_sector):
    """Reconstruct the three directed terms of Eq. (22) in one sector.

    Args:
        coherences: Unnormalized rho[0,1], rho[0,2], rho[1,2] in pair order.
        h_sector: Three-dimensional Hamiltonian in that same momentum basis.

    Returns:
        Energies on edges (0 from 1), (1 from 2), (2 from 0).
    """
    c01, c02, c12 = coherences
    # Each H[destination,source] multiplies rho[source,destination].
    return 2 * np.imag(
        [h_sector[0, 1] * np.conj(c01), h_sector[1, 2] * np.conj(c12), h_sector[2, 0] * c02]
    )


def J_from_coherences(cK, Hcal, sectors):
    """Reconstruct the signed circulation using measured paired coherences.

    Args:
        cK: Dictionary of unnormalized sector coherences in PAIRS order.
        Hcal: Calibrated site-basis Hamiltonian.
        sectors: Total-momentum sector indices to include.

    Returns:
        Sector-summed oriented mean in the same energy units as Hcal.
    """
    return sum(np.mean(_sector_edges(cK[K], sector_H(Hcal, K))) for K in sectors)


def edge_spread(cK, Hcal, sectors):
    """Measure how far the three reconstructed edge currents differ.

    Args:
        cK: Sector coherences in PAIRS order.
        Hcal: Calibrated Hamiltonian.
        sectors: Sector indices included in the reconstruction.

    Returns:
        Maximum minus minimum of the three signed, sector-summed edges.
    """
    Je = np.zeros(3)
    for K in sectors:
        Je += _sector_edges(cK[K], sector_H(Hcal, K))
    return Je.max() - Je.min()


def measure(rho, sectors, err=None, M=None, dft=None, rng=None):
    """Simulate the momentum-pair measurements for selected sectors.

    Args:
        rho: Joint site-basis state.
        sectors: Sector indices to read.
        err: Optional pulse and detector error settings.
        M: Shots per setting, or None for exact probabilities.
        dft: Optional dictionary of pre-rotations indexed by sector.
        rng: Random generator for finite sampling.

    Returns:
        Two dictionaries indexed by sector: complex coherences and unnormalized paired
        populations.
    """
    err = IDEAL if err is None else err
    cK, pK = {}, {}
    for K in sectors:
        Up = U_pre(K) if dft is None else dft[K]
        c, Pq, _ = estimates(setting_distributions(rho, err, Up), M, rng)
        cK[K] = c
        pK[K] = np.array([Pq[q, q] for q in range(N)])
    return cK, pK


def linear_weights(Hcal, sectors):
    """Express the oriented mean as a linear combination of measured correlators.

    Args:
        Hcal: Calibrated Hamiltonian.
        sectors: Ordered collection of momentum sectors.

    Returns:
        Flat weight vector with 12 quadrature coefficients per sector.
    """
    w = []
    for K in sectors:
        for s in range(12):
            e = np.zeros(12)
            e[s] = 1
            v = e.reshape(3, 4)
            c = 0.25 * (v[:, 0] - v[:, 1] + 1j * v[:, 2] + 1j * v[:, 3])
            w.append(J_from_coherences({K: c}, Hcal, [K]))
    return np.array(w)
