"""Check both terms of Eq. (26) in Sec. IV C and Appendix D 1.
Fig. 5(a) uses Vs=0. On the trimer r=2 represents -1. The potentials are
V(+1)=Vs+lam and V(-1)=Vs-lam. The two sector ground branches are treated separately.
"""

import numpy as np

N, U, t = 3, 8.0, 1.0
qs = [0, 2 * np.pi / 3, -2 * np.pi / 3]


def HK(K, lam, Vs=0.0):
    """Build the momentum-pair Hamiltonian at given total momentum.

    Args:
        K: Sector momentum in radians.
        lam: Reflection-odd energy shift in units of t.
        Vs: Mean of the two neighboring interaction energies in units of t.

    Returns:
        3 by 3 Hamiltonian in q = (0, 2*pi/3, -2*pi/3) order.
    """
    eA = lambda q: -2 * t * np.cos(q)
    eB = lambda p: 2 * t * np.cos(p)
    H = np.zeros((3, 3), complex)
    V = {0: -U, 1: Vs + lam, -1: Vs - lam}
    for i, q in enumerate(qs):
        H[i, i] += eA(q) + eB(K - q)
        for j, qp in enumerate(qs):
            H[j, i] += sum(V[r] * np.exp(1j * (qp - q) * r) for r in V) / N
    return H


def J_exact(K, lam, Vs=0.0):
    """Evaluate the directed lowest-branch current without perturbation theory.

    Args:
        K: Sector momentum in radians.
        lam: Reflection-odd part of the interaction in units of t.
        Vs: Even neighboring energy in units of t.

    Returns:
        Current from the second momentum mode to the first in hopping units.
    """
    H = HK(K, lam, Vs)
    e, v = np.linalg.eigh(H)
    c = v[:, 0]
    return 2 * np.imag(np.conj(c[0]) * H[0, 1] * c[1])


for K in [2 * np.pi / 3, -2 * np.pi / 3]:
    for Vs in [0.0, 0.7]:
        H0 = np.real(HK(K, 0, Vs))
        e0, v0 = np.linalg.eigh(H0)
        c0 = v0[:, 0]
        A = np.imag(HK(K, 1.0, Vs) - HK(K, 0, Vs))
        R = sum(np.outer(v0[:, n], v0[:, n]) / (e0[n] - e0[0]) for n in range(1, 3))
        x = R @ A @ c0
        Jlin = 2 * c0[0] * c0[1] * A[0, 1] + 2 * H0[0, 1] * (x[0] * c0[1] - c0[0] * x[1])
        lam = 1e-5
        print(
            f"K={K:+.3f} Vs={Vs}: J_exact/lam = {J_exact(K, lam, Vs) / lam:+.8f}   two-term formula = {Jlin:+.8f}"
            f"   first term only = {2 * c0[0] * c0[1] * A[0, 1]:+.8f}"
        )
print("lam = 0.5: exact |J| =", abs(J_exact(2 * np.pi / 3, 0.5)))
