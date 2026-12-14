"""Construct the two-species triangle of Secs. IV and V and the states used in SM
S2-S4. State index 3*a+b denotes A on a and B on b. Forward hopping is -t_X
exp(i*pX/3), displacement is (b-a) mod 3, and energies use the reference hopping
scale.
"""

import numpy as np
if __package__:
    from . import va2_scan as O
    from .marginal_groups import weight_groups
else:
    import va2_scan as O
    from marginal_groups import weight_groups

N = 3


def build(U=8.0, v1=0.0, v2=0.0, tA=1.0, tB=-1.0, pA=0.0, pB=0.0, epsA=None, epsB=None, V=None):
    """Assemble the full site-basis Hamiltonian of Eq. (19).

    Args:
        U: Attraction depth, so V(0)=-U.
        v1: Neighbor energy for B one site ahead.
        v2: Neighbor energy for B one site behind.
        tA: Signed A hopping.
        tB: Signed B hopping.
        pA: Total flux on A in radians.
        pB: Total flux on B in radians.
        epsA: Optional three A-site energies.
        epsB: Optional three B-site energies.
        V: Optional three displacement energies overriding U, v1 and v2.

    Returns:
        9 by 9 Hermitian Hamiltonian.
    """
    hA = O.ring_hops(N, [tA] * N, [pA / N] * N)
    hB = O.ring_hops(N, [tB] * N, [pB / N] * N)
    Vm = (
        O.Vring(N, -U, v1, v2)
        if V is None
        else np.array([[V[(b - a) % N] for b in range(N)] for a in range(N)])
    )
    eA = [0.0] * N if epsA is None else list(epsA)
    eB = [0.0] * N if epsB is None else list(epsB)
    return O.build(N, 1, hA, hB, eA, eB, Vm, "F")[0]


def current_ops(dphi=1e-6, **kw):
    """Compute the two physical flux-current operators by central difference.

    Args:
        dphi: Symmetric step in total flux, in radians.
        **kw: Keyword arguments forwarded to build(), including central twists.

    Returns:
        Operators -dH/dpA and -dH/dpB, in energy units.
    """
    pA, pB = kw.pop("pA", 0.0), kw.pop("pB", 0.0)
    IA = -(build(pA=pA + dphi, pB=pB, **kw) - build(pA=pA - dphi, pB=pB, **kw)) / (2 * dphi)
    IB = -(build(pA=pA, pB=pB + dphi, **kw) - build(pA=pA, pB=pB - dphi, **kw)) / (2 * dphi)
    return IA, IB


def chiral_branch(H, IA, IB, sign=+1):
    """Resolve the isolated ground doublet by balanced particle current.

    Args:
        H: Joint Hamiltonian with an isolated lowest doublet.
        IA: A flux-current operator.
        IB: B flux-current operator.
        sign: Positive selects the larger eigenvalue of (IA+IB)/2; negative the smaller.

    Returns:
        Ground energy and normalized selected joint vector.
    """
    e, v = np.linalg.eigh(H)
    assert abs(e[1] - e[0]) < 1e-9 and e[2] - e[1] > 1e-6, e[:3]
    D = v[:, :2]
    w, u = np.linalg.eigh(D.conj().T @ ((IA + IB) / 2) @ D)
    return e[0], D @ u[:, 1 if sign > 0 else 0]


def ptrace_B(rho):
    """Trace out B in the triangle product basis.

    Args:
        rho: 9 by 9 joint density matrix.

    Returns:
        3 by 3 marginal of A.
    """
    return np.einsum("ijkj->ik", rho.reshape(N, N, N, N))


def ptrace_A(rho):
    """Trace out A in the triangle product basis.

    Args:
        rho: 9 by 9 joint density matrix.

    Returns:
        3 by 3 marginal of B.
    """
    return np.einsum("ijil->jl", rho.reshape(N, N, N, N))


def block_currents(rho, H, tol=1e-9):
    """Construct complete A-marginal eigenspace projectors before computing flow.

    Args:
        rho: 9 by 9 joint density matrix.
        H: Joint Hamiltonian in the same basis.
        tol: Maximum span of weights in a group, including equality. Statistical
            protocols retain their original default of 1e-9.

    Returns:
        One representative eigenvalue per block and signed J[receiving,sending] in
        energy units. Block probability also includes the block rank.
    """
    p, U = np.linalg.eigh(ptrace_B(rho))
    blocks = []
    for group in weight_groups(p, tol):
        # eigh returns ascending weights, so the group's columns are contiguous.
        basis = U[:, group[0] : group[-1] + 1]
        P = basis @ basis.conj().T
        blocks.append((p[group[0]], np.kron(P, np.eye(N))))
    J = np.array(
        [[2 * np.imag(np.trace(rho @ Pa @ H @ Pb)) for _, Pb in blocks] for _, Pa in blocks]
    )
    return np.array([x for x, _ in blocks]), J


def negativity(rho):
    """Compute entanglement negativity by partial transposition on B.

    Args:
        rho: Joint density matrix in the site product basis.

    Returns:
        Sum of absolute negative eigenvalues of the partial transpose.
    """
    R = rho.reshape(N, N, N, N).transpose(0, 3, 2, 1).reshape(N * N, N * N)
    ev = np.linalg.eigvalsh(R)
    return -ev[ev < 0].sum()


def witness(rho):
    """Evaluate the pair-coherence witness W of SM S4 A, Eq. (S23).

    Args:
        rho: Joint state in the site basis.

    Returns:
        Sum of off-diagonal paired coherence magnitudes minus half the unpaired
        probability.
    """
    c = lambda a, b: rho[a * N + a, b * N + b]
    q = 1 - sum(np.real(c(a, a)) for a in range(N))
    return sum(abs(c(a, b)) for a in range(N) for b in range(a + 1, N)) - q / 2


def JS(rho, H):
    """Summarize the current across complete marginal blocks.

    Args:
        rho: Joint state.
        H: Joint Hamiltonian.

    Returns:
        Largest absolute current, distinct marginal weights and signed current matrix.
    """
    p, J = block_currents(rho, H)
    return (np.abs(J).max() if len(p) > 1 else 0.0), p, J


def gibbs(H, T):
    """Compute the positive-temperature Gibbs state using shifted energies.

    Args:
        H: Hermitian Hamiltonian.
        T: Positive temperature in energy units, k_B=1.

    Returns:
        Normalized Gibbs density matrix in the input basis.
    """
    if not np.isfinite(T) or T <= 0:
        raise ValueError("gibbs() requires a positive finite temperature.")
    e, v = np.linalg.eigh(H)
    w = np.exp(-(e - e[0]) / T)
    w /= w.sum()
    return (v * w) @ v.conj().T


def momentum_states():
    """Construct the local Fourier kets used to label translation modes.

    Returns:
        Unitary whose j-th column has amplitudes exp(2*pi*i*j*x/3)/sqrt(3).
    """
    return np.column_stack(
        [np.exp(2j * np.pi * j * np.arange(N) / N) / np.sqrt(N) for j in range(N)]
    )


def pair_basis(K):
    """Embed a fixed total-momentum sector in the site product basis.

    Args:
        K: Total momentum index modulo three.

    Returns:
        9 by 3 isometry with column q equal to the pair (q,K-q).
    """
    Q = momentum_states()
    return np.column_stack([np.kron(Q[:, q], Q[:, (K - q) % N]) for q in range(N)])


def Vtwist(alpha, U=8.0, xi=0.6):
    """Sample the Gaussian angular interaction on the three displacements.

    Args:
        alpha: Relative twist angle in radians.
        U: Positive well depth in hopping units.
        xi: Interaction range divided by the ring radius.

    Returns:
        Energies in displacement order 0, +1, -1.
    """
    f = lambda th: -U * np.exp(-(2 - 2 * np.cos(th)) / xi**2)
    return [f(2 * np.pi * r / 3 + alpha) for r in range(3)]
