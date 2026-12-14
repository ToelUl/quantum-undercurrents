"""Simulate the momentum-current readout of Secs. IV A and V and SM S2 H-I and S3 B.
The signed cycle runs from mode 1 to 0 to 2 to 1. The three sector coherences are
combined with the calibrated Hamiltonian. In a disordered preparation the
fixed-mode estimator retains its measurement definition; the complete blocks must
be found from the actual marginal.
"""


import os

import numpy as np
from scipy.linalg import expm
from scipy.stats import norm

if __package__:
    from . import a1_common as C
    from . import a1_readout as R
    from .a1_readout import EDGES, JT_obs, J_from_coherences, U_pre, circ, edge_spread, linear_weights, measure
    from .reproducibility import StreamBook
    from .stats_record import Recorder
else:
    import a1_common as C
    import a1_readout as R
    from a1_readout import EDGES, JT_obs, J_from_coherences, U_pre, circ, edge_spread, linear_weights, measure
    from reproducibility import StreamBook
    from stats_record import Recorder


N = 3
kw_b = dict(U=8.0, v1=0.5, v2=-0.5)
kw_c = dict(U=8.0)

# These keys identify archived conditions and determine the conditioned random streams.
MODEL_LABELS = {
    "no mirror": "asymmetric interaction V/t=(-8,+0.5,-0.5)",
    "contact": "contact interaction V/t=(-8,0,0)",
}
PREPARATIONS = {
    "chiral+": "asymmetric interaction, positive chiral branch",
    "chiral-": "asymmetric interaction, negative chiral branch",
    "mix": "asymmetric interaction, equal chiral mixture",
    "gibbs": "asymmetric interaction, Gibbs T=0.5t",
    "c-chiral": "contact interaction, positive chiral branch",
    "c-gibbs": "contact interaction, Gibbs T=0.5t",
}
CONDITION_GUIDE = {
    "observable": "Signed fixed-momentum current J^(T), positive cycle k1 -> k0 -> k2 -> k1",
    "paper": "Secs. IV A, IV C and V, Eqs. (22) and (29). SM S2 H-I, Tables S8-S9 and S3 B",
    "hopping": "t_A=t, t_B=-t",
    "interactions": MODEL_LABELS,
    "preparations": PREPARATIONS,
    "calibration_scale": "The archived symbol U denotes the well depth |V_0|=8t.",
    "reflection": "The asymmetric interaction has no center c with V_r=V_(c-r) for all r modulo 3.",
}

SECT = {
    "chiral+": [2],
    "chiral-": [1],
    "mix": [0, 1, 2],
    "gibbs": [0, 1, 2],
    "c-chiral": [2],
    "c-gibbs": [0, 1, 2],
}


def sector_weights(rho):
    """Measure the population of each joint translation sector.

    Args:
        rho: Joint site-basis state.

    Returns:
        Three real probabilities ordered by total momentum.
    """
    return np.array(
        [np.real(np.trace(C.pair_basis(K).conj().T @ rho @ C.pair_basis(K))) for K in range(N)]
    )


def prepare_states():
    """Construct the two interactions and their six reference preparations."""
    Hb = C.build(**kw_b)
    Hc = C.build(**kw_c)
    IA, IB = C.current_ops(**kw_b)
    _, pp = C.chiral_branch(Hb, IA, IB, +1)
    _, pm = C.chiral_branch(Hb, IA, IB, -1)
    rp, rm = np.outer(pp, pp.conj()), np.outer(pm, pm.conj())
    IAc, IBc = C.current_ops(**kw_c)
    _, pc = C.chiral_branch(Hc, IAc, IBc, +1)
    return {
        "chiral+": (rp, Hb, PREPARATIONS["chiral+"]),
        "chiral-": (rm, Hb, PREPARATIONS["chiral-"]),
        "mix": (0.5 * (rp + rm), Hb, PREPARATIONS["mix"]),
        "gibbs": (C.gibbs(Hb, 0.5), Hb, PREPARATIONS["gibbs"]),
        "c-chiral": (np.outer(pc, pc.conj()), Hc, PREPARATIONS["c-chiral"]),
        "c-gibbs": (C.gibbs(Hc, 0.5), Hc, PREPARATIONS["c-gibbs"]),
    }


def report_exact(states):
    """Print the exact current and marginal comparisons."""
    Hb = states["gibbs"][1]
    Hc = states["c-gibbs"][1]
    print("Signed momentum-edge current J^(T) (Secs. IV A, IV C and V, Eqs. (22) and (29). SM S2 H-I, Tables S8-S9 and S3 B).")
    print("t_A=t, t_B=-t. Asymmetric interaction V/t=(-8,+0.5,-0.5); contact interaction V/t=(-8,0,0).")
    print("For the asymmetric interaction, no reflection center c satisfies V_r=V_(c-r) for every r.")
    print(
        "\n(A) exact values: sector weights w_K, Schmidt weights, block |J|, momentum-resolved circulation J^(T)"
    )
    for k, (rho, H, lab) in states.items():
        JS, p, J = C.JS(rho, H)
        Jt = JT_obs(rho, H)
        asym = np.max(np.abs([Jt[q, qp] - circ(Jt) for q, qp in EDGES]))
        print(
            f"    {lab:<34s} w_K = {np.round(sector_weights(rho), 4)}  p = {np.round(np.sort(p)[::-1], 4)}  "
            f"|J| = {JS:.4f}  J^(T) = {circ(Jt):+.6f} (edges equal to {asym:.0e})"
        )
    print("    Both chiral branches and every incoherent mixture have the same fixed-momentum edge current.")
    print("    At zero applied flux the equal mixture is time-reversal invariant: p_1 = p_2.")
    print("    Its marginal has two complete blocks, so the stationary net current between them vanishes.")
    print("    Gibbs states of the asymmetric interaction: momentum-edge circulation versus T.")
    for T in [0.1, 0.5, 1.0, 2.0, 2.47, 4.0]:
        g = C.gibbs(Hb, T)
        gc = C.gibbs(Hc, T)
        print(
            f"      T = {T:4.2f}t: J^(T) = {circ(JT_obs(g, Hb)):+.5f}t, W = {C.witness(g):+.4f};  contact: J^(T) = {abs(circ(JT_obs(gc, Hc))):.0e}"
        )
    print(
        "    discontinuity of the block current at the Schmidt degeneracy (Gibbs T = 0.5t, extra flux phi_B on species B):"
    )
    for pB in [0.0, 1e-6, 1e-3, 0.1, 0.3]:
        for kw, name in [(kw_b, "no mirror"), (kw_c, "contact")]:
            Hf = C.build(pB=pB, **kw)
            g = C.gibbs(Hf, 0.5)
            JS, p, J = C.JS(g, Hf)
            print(
                f"      phi_B = {pB:<6g} {MODEL_LABELS[name]}: Schmidt p = {np.round(np.sort(p)[::-1], 6)}, block |J| = {JS:.5f}, J^(T) = {circ(JT_obs(g, Hf)):+.5f}"
            )


def report_ideal(states):
    """Compare ideal quadrature readout with the exact oriented current."""
    print("\n(B) Ideal protocol with exact DFT and interaction calibration: readout versus exact J^(T)")
    for k, (rho, H, lab) in states.items():
        cK, pK = measure(rho, SECT[k])
        print(
            f"    {lab:<34s} sectors {SECT[k]}: J_readout = {J_from_coherences(cK, H, SECT[k]):+.9f}, exact {circ(JT_obs(rho, H)):+.9f}"
            + (f"; p_q = {np.round(pK[SECT[k][0]], 4)}" if len(SECT[k]) == 1 else "")
        )


def shot_budgets(states, rng, record):
    """Compute shot budgets and sample the three ideal counting controls."""
    # ---------------------------------------------------------------- (C) shot budgets
    print(
        "\n(C) shots per setting to exclude J^(T) = 0 at 95% (two-sided). Hoeffding for the linear estimator"
    )
    print(
        "    J_circ = sum_s w_s <o o>_s: delta = sqrt(2 sum w_s^2 ln(2/alpha) / M); Gaussian: z sqrt(sum w_s^2 sigma_s^2 / M)."
    )
    za = norm.ppf(0.975)
    budgets = {}
    for k in ["chiral+", "gibbs"]:
        rho, H, lab = states[k]
        secs = SECT[k]
        w = linear_weights(H, secs)
        J0 = circ(JT_obs(rho, H))
        sig = np.concatenate(
            [
                R.single_shot_sd(R.setting_distributions(rho, R.IDEAL, U_pre(K))).ravel()
                for K in secs
            ]
        )
        hw = np.sqrt(2 * np.sum(w**2) * np.log(2 / R.ALPHA))  # Hoeffding half-width x sqrt(M)
        sw = np.sqrt(np.sum(w**2 * sig**2))  # sd of J_hat x sqrt(M)
        Mh = int(np.ceil(hw**2 / J0**2))  # mean data just reject J = 0 (power ~ 1/2)
        Mh90 = int(np.ceil((hw + norm.ppf(0.9) * sw) ** 2 / J0**2))  # power 0.9
        Mg90 = int(np.ceil(((za + norm.ppf(0.9)) * sw) ** 2 / J0**2))
        nset = 12 * len(secs)
        budgets[k] = (Mh, Mh90, Mg90, nset)
        print(
            f"    {lab:<34s} |J| = {abs(J0):.4f}t, {nset} settings, sum w^2 = {np.sum(w**2):.3f}, sd(J_hat) = {sw:.3f}/sqrt(M):"
        )
        print(
            f"      Hoeffding, power 1/2: {Mh} per setting ({nset * Mh} total); power 0.9: {Mh90} ({nset * Mh90} total);"
            f" Gaussian, power 0.9: {Mg90} ({nset * Mg90} total)"
        )
    rho, H, lab = states["chiral+"]
    p = np.sort(np.real(np.diag(C.pair_basis(2).conj().T @ rho @ C.pair_basis(2))))[::-1]
    gap = np.min(np.abs(np.diff(p)))
    Mgap = int(np.ceil(2 * np.log(2 * 3 / R.ALPHA) / gap**2))
    print(
        f"    Schmidt-gap test for the chiral state (block J = J^(T) needs p_q distinct): smallest gap {gap:.4f};"
    )
    print(
        f"    Hoeffding on the three populations resolves it with {Mgap} shots of the population setting."
    )
    print(
        "    Monte Carlo check (400 repetitions at the Hoeffding M for power 0.9): P(|J_hat| > delta) and P(|J_hat - J| <= delta)"
    )
    for k in ["chiral+", "gibbs", "c-gibbs"]:
        rho, H, lab = states[k]
        kk = "gibbs" if k == "c-gibbs" else k
        Mh = budgets[kk][1]
        rng.set_context("C-MC", k, Mh)
        w = linear_weights(H, SECT[k])
        d = np.sqrt(2 * np.sum(w**2) * np.log(2 / R.ALPHA) / Mh)
        J0 = circ(JT_obs(rho, H))
        dists = {K: R.setting_distributions(rho, R.IDEAL, U_pre(K)) for K in SECT[k]}
        hits, cov = 0, 0
        for _ in range(400):
            cK = {K: R.estimates(dists[K], Mh, rng)[0] for K in SECT[k]}
            Jh = J_from_coherences(cK, H, SECT[k])
            record.record("C-MC", [k, Mh], Jh, J0, halfwidth=d)
            hits += abs(Jh) > d
            cov += abs(Jh - J0) <= d
        print(
            f"      {lab:<34s} M = {Mh}: delta = {d:.4f}t, P(reject J=0) = {hits / 400:.3f}, coverage = {cov / 400:.3f}"
        )
    return budgets


def calib(s, rng, contact_hamiltonian):
    """Create a readout with independent calibration errors in each V(r).

    Args:
        s: Gaussian error scale in units of the on-site well depth.
        rng: Generator for calibration errors and any finite sampling.
        contact_hamiltonian: Contact-control Hamiltonian used in this experiment.

    Returns:
        Callable reconstructing circulation and edge spread.
    """

    def fn(rho, H, secs, M=None):
        """Apply the enclosing systematic error model to a selected preparation.

        Args:
            rho: Input density matrix.
            H: Hamiltonian used to define the comparison or calibration.
            secs: Sector indices visible to this measurement.
            M: Shots per setting, or None for exact outcome probabilities.

        Returns:
            Reconstructed circulation and largest minus smallest oriented edge.
        """
        kw = kw_c if H is contact_hamiltonian else kw_b
        V = [-kw["U"], kw.get("v1", 0.0), kw.get("v2", 0.0)]
        Vc = [
            v + s * kw["U"] * rng.normal() for v in V
        ]  # absolute error s * |V(0)| on each V(r)
        Hcal = C.build(V=Vc)
        cK, _ = measure(rho, secs, M=M, rng=rng)
        return J_from_coherences(cK, Hcal, secs), edge_spread(cK, Hcal, secs)

    return fn


def dft_phase(s, rng):
    """Perturb output phases of both momentum pre-rotations.

    Args:
        s: Per-label Gaussian phase standard deviation in radians.
        rng: Generator for phase errors and any finite sampling.

    Returns:
        Callable simulating that measurement and returning its two diagnostics.
    """

    def fn(rho, H, secs, M=None):
        """Apply the enclosing systematic error model to a selected preparation.

        Args:
            rho: Input density matrix.
            H: Hamiltonian used to define the comparison or calibration.
            secs: Sector indices visible to this measurement.
            M: Shots per setting, or None for exact outcome probabilities.

        Returns:
            Reconstructed circulation and largest minus smallest oriented edge.
        """
        dft = {K: U_pre(K, rng.normal(0, s, N), rng.normal(0, s, N)) for K in secs}
        cK, _ = measure(rho, secs, M=M, dft=dft, rng=rng)
        return J_from_coherences(cK, H, secs), edge_spread(cK, H, secs)

    return fn


def dft_unitary(s, rng):
    """Apply independent local coherent errors after the Fourier transform.

    Args:
        s: Rotation strength multiplying a random unit-norm Hermitian generator.
        rng: Generator for coherent errors and any finite sampling.

    Returns:
        Callable reconstructing signed circulation and edge spread.
    """

    def fn(rho, H, secs, M=None):
        """Apply the enclosing systematic error model to a selected preparation.

        Args:
            rho: Input density matrix.
            H: Hamiltonian used to define the comparison or calibration.
            secs: Sector indices visible to this measurement.
            M: Shots per setting, or None for exact outcome probabilities.

        Returns:
            Reconstructed circulation and largest minus smallest oriented edge.
        """
        dft = {}
        for K in secs:
            GA = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
            GA = (GA + GA.conj().T) / 2
            GB = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
            GB = (GB + GB.conj().T) / 2
            dft[K] = np.kron(
                expm(-1j * s * GA / np.linalg.norm(GA, 2)),
                expm(-1j * s * GB / np.linalg.norm(GB, 2)),
            ) @ U_pre(K)
        cK, _ = measure(rho, secs, M=M, dft=dft, rng=rng)
        return J_from_coherences(cK, H, secs), edge_spread(cK, H, secs)

    return fn


def pulses(err, rng):
    """Configure systematic errors in the pair-readout pulses and detector.

    Args:
        err: Error dictionary accepted by a1_readout.setting_distributions().
        rng: Generator for finite sampling.

    Returns:
        Callable simulating that protocol on selected states and sectors.
    """

    def fn(rho, H, secs, M=None):
        """Apply the enclosing systematic error model to a selected preparation.

        Args:
            rho: Input density matrix.
            H: Hamiltonian used to define the comparison or calibration.
            secs: Sector indices visible to this measurement.
            M: Shots per setting, or None for exact outcome probabilities.

        Returns:
            Reconstructed circulation and largest minus smallest oriented edge.
        """
        cK, _ = measure(rho, secs, err=err, M=M, rng=rng)
        return J_from_coherences(cK, H, secs), edge_spread(cK, H, secs)

    return fn


def report_systematics(states, budgets, rng, record, extra):
    """Sample calibration, pulse and detector errors at the declared budgets."""
    Hc = states["c-gibbs"][1]
    ND = 300
    print(
        f"\n(D) systematic errors, infinite shots, {ND} random draws each: mean and rms of (J_readout - J^(T)) in units of t;"
    )
    print(
        "    for the mirror-symmetric control the exact value is 0, so the entry is a false signal."
    )
    cases = ["chiral+", "gibbs", "c-gibbs"]
    print(
        f"    {'error':<44s}"
        + "".join(f"{states[k][2][:30]:>32s}" for k in cases)
        + "   edge spread (asymmetric, positive chiral branch)"
    )


    def report(name, fn):
        """Record bias and RMS errors for the selected systematic perturbation.

        Args:
            name: Human-readable condition name used in the RNG key.
            fn: Callable returning circulation and edge spread for a state, H and sector list.
        """
        row, spread = [], []
        for k in cases:
            rng.set_context("D-systematic", name, k)
            rho, H, lab = states[k]
            J0 = circ(JT_obs(rho, H))
            b = []
            for _ in range(ND):
                Jr, sp = fn(rho, H, SECT[k])
                b.append(Jr - J0)
                record.record("D-systematic", [name, k], Jr, J0, edge_spread=float(sp))
                if k == "chiral+":
                    spread.append(sp)
            b = np.array(b)
            row.append(f"{b.mean():+.4f} / {np.sqrt(np.mean(b**2)):.4f}")
        displayed_name = name.replace(" x U", " x |V_0|")
        print(
            f"    {displayed_name:<44s}"
            + "".join(f"{x:>32s}" for x in row)
            + f"   {np.sqrt(np.mean(np.array(spread) ** 2)):.4f}"
        )
        if extra:
            for k in cases:
                rho, H, lab = states[k]
                M = budgets["gibbs" if k == "c-gibbs" else k][1]
                w = linear_weights(H, SECT[k])
                halfwidth = np.sqrt(2 * np.sum(w * w) * np.log(2 / R.ALPHA) / M)
                truth = circ(JT_obs(rho, H))
                rng.set_context("D-finite", name, k, M)
                for _ in range(400):
                    estimate, sp = fn(rho, H, SECT[k], M=M)
                    record.record(
                        "D-finite",
                        [name, k, M],
                        estimate,
                        truth,
                        halfwidth=halfwidth,
                        edge_spread=float(sp),
                        interval_role="nominal ideal interval under specified errors",
                    )


    for s in [0.003, 0.01]:
        report(f"calibration: each V(r) off by N(0, {s}) x U", calib(s, rng, Hc))
    for s in [0.02, 0.05]:
        report(f"DFT output phases N(0, {s} rad) per label", dft_phase(s, rng))
    for s in [0.02, 0.05]:
        report(f"DFT unitary error exp(-i {s} G), ||G|| = 1", dft_unitary(s, rng))
    report(
        "readout pulses: common phase offset 0.02 rad",
        pulses(dict(eta=R.fixed(0, 0), dphi=R.fixed(0.02, 0.0)), rng),
    )
    report(
        "readout pulses: phase drift 0.01 rad rms",
        pulses(dict(eta=R.fixed(0, 0), dphi=R.gauss(0.01, rng)), rng),
    )
    report(
        "readout pulses: pulse area 3% rms",
        pulses(dict(eta=R.gauss(0.03, rng), dphi=R.fixed(0, 0)), rng),
    )
    report(
        "readout: misassignment 1%, loss 2%",
        pulses(dict(eta=R.fixed(0, 0), dphi=R.fixed(0, 0), r=0.01, loss=0.02), rng),
    )
    comb = dict(eta=R.gauss(0.03, rng), dphi=R.gauss(0.05, rng), r=0.01, loss=0.02, kappa=0.05)
    report("readout pulses: combined model of a1_w_protocol", pulses(comb, rng))
    comb2 = dict(eta=R.gauss(0.01, rng), dphi=R.gauss(0.01, rng), r=0.01, loss=0.02, kappa=0.02)
    report("readout pulses: 'phase-stable' model**", pulses(comb2, rng))
    print("    ** pulse area 1% rms, phase drift 0.01 rad rms, r = 1%, loss 2%, kappa = 0.02")
    print(
        "    A pure gauge error of the DFT (output phases) leaves sum_{q'} J_{q<-q'} = 0 violated: the edge spread"
    )
    print(
        "    detects it. Calibration errors of V enter at first order, J_err ~ 2 |c| delta V; a mirror-even error gives no"
    )
    print("    false signal on the mirror-symmetric control (the coherences are real there).")
    for s in [0.01]:

        def even_calib(rho, H, secs, M=None, s=s):
            """Perturb both neighbor energies equally in the interaction calibration.

            Args:
                rho: Input state.
                H: Reference site Hamiltonian.
                secs: Observed momentum sectors.
                s: Relative Gaussian error amplitude in units of the on-site depth.

            Returns:
                Reconstructed circulation and edge spread under reflection-even error.
            """
            kw = kw_c if H is Hc else kw_b
            V = [-kw["U"], kw.get("v1", 0.0), kw.get("v2", 0.0)]
            e0, e1 = rng.normal(0, s * kw["U"], 2)
            Hcal = C.build(V=[V[0] + e0, V[1] + e1, V[2] + e1])  # mirror-even error, center 0
            cK, _ = measure(rho, secs, M=M, rng=rng)
            return J_from_coherences(cK, Hcal, secs), edge_spread(cK, Hcal, secs)

        report(f"calibration, mirror-even error N(0, {s}) x U", even_calib)


def report_disorder(budgets, rng, record, extra):
    """Measure a fixed momentum edge in clean and disordered preparations."""
    # ---------------------------------------------------------------- (E) C3-breaking disorder
    print(
        "\n(E) site-energy disorder eps_X,a ~ N(0, sigma) on both species (breaks translations and the mirrors)."
    )
    print(
        "    Ground state of the disordered Hamiltonian (no flux / extra flux phi_B = 0.3) and Gibbs state at T = 0.5t;"
    )
    print(
        "    readout with the clean sector matrices. Entries: mean of |block J|, mean +- sd of J_readout over 200 draws."
    )
    for sig in [0.0, 0.01, 0.03, 0.1]:
        out = []
        for kw, name in [(kw_b, "no mirror"), (kw_c, "contact")]:
            for pB in [0.0, 0.3]:
                rng.set_context("E-disorder", sig, name, pB)
                bj, jr, jg = [], [], []
                ndraw = 1 if sig == 0 else 200
                for _ in range(ndraw):
                    eA, eB = rng.normal(0, sig, N), rng.normal(0, sig, N)
                    Hd = C.build(pB=pB, epsA=eA, epsB=eB, **kw)
                    Hclean = C.build(pB=pB, **kw)
                    e, v = np.linalg.eigh(Hd)
                    if sig == 0 and pB == 0:
                        IAx, IBx = C.current_ops(**kw)
                        _, g0 = C.chiral_branch(Hd, IAx, IBx, +1)
                    else:
                        g0 = v[:, 0]
                    r0 = np.outer(g0, g0.conj())
                    bj.append(C.JS(r0, Hd)[0])
                    cK, _ = measure(r0, [0, 1, 2])
                    jr.append(J_from_coherences(cK, Hclean, [0, 1, 2]))
                    cK, _ = measure(C.gibbs(Hd, 0.5), [0, 1, 2])
                    jg.append(J_from_coherences(cK, Hclean, [0, 1, 2]))
                    thermal_rho = C.gibbs(Hd, 0.5)
                    for label, rhot, observed in [
                        ("ground", r0, jr[-1]),
                        ("Gibbs", thermal_rho, jg[-1]),
                    ]:
                        truth = circ(JT_obs(rhot, Hclean))
                        record.record(
                            "E-disorder",
                            [sig, name, pB, label],
                            observed,
                            truth,
                            block_J=float(C.JS(rhot, Hd)[0]),
                            target="Fourier clean-H reconstruction; not true block current",
                        )
                        if extra:
                            M = budgets["gibbs"][1]
                            rng.set_context("E-finite", sig, name, pB, label, M)
                            ck, _ = measure(rhot, [0, 1, 2], M=M, rng=rng)
                            estimate = J_from_coherences(ck, Hclean, [0, 1, 2])
                            ww = linear_weights(Hclean, [0, 1, 2])
                            halfwidth = np.sqrt(2 * np.sum(ww * ww) * np.log(2 / R.ALPHA) / M)
                            record.record(
                                "E-finite",
                                [sig, name, pB, label, M],
                                estimate,
                                truth,
                                halfwidth=halfwidth,
                                block_J=float(C.JS(rhot, Hd)[0]),
                                target="Fourier clean-H reconstruction; not true block current",
                            )
                    rng.set_context("E-disorder", sig, name, pB)

                out.append(
                    f"{MODEL_LABELS[name]}, phi_B={pB}: |J|={np.mean(bj):.4f} J_rd={np.mean(jr):+.4f}±{np.std(jr):.4f} J_rd(T)={np.mean(jg):+.4f}±{np.std(jg):.4f}"
                )
        print(f"    sigma = {sig:<5g}t")
        for o in out:
            print("      " + o)


def main():
    """Run the signed-current experiment with the requested seed and record paths."""
    rng = StreamBook("a1_j_readout", 611)
    record = Recorder("a1_j_readout", condition_guide=CONDITION_GUIDE)
    extra = os.environ.get("LINEA_COMPLETION_EXTRA", "0") == "1"
    states = prepare_states()
    report_exact(states)
    report_ideal(states)
    budgets = shot_budgets(states, rng, record)
    report_systematics(states, budgets, rng, record, extra)
    report_disorder(budgets, rng, record, extra)


if __name__ == "__main__":
    main()
