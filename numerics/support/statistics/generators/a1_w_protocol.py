"""Sample the 13-setting position-pair witness in SM S2 G, S2 I, S3 A and S4 A-B.
The three paired coherences contribute by magnitude; half the off-pair population
is subtracted. Each nondetection is included in the unconditional outcome record.
Synthetic Hoeffding certificates and Gaussian power projections have distinct
assumptions.
"""


import numpy as np
from scipy.stats import norm

if __package__:
    from . import a1_common as C
    from . import a1_readout as R
    from .a1_readout import LOGF, N, PAIRS, PHI, fixed, setting_distributions, single_shot_sd
    from .reproducibility import StreamBook
    from .stats_record import Recorder
else:
    import a1_common as C
    import a1_readout as R
    from a1_readout import LOGF, N, PAIRS, PHI, fixed, setting_distributions, single_shot_sd
    from reproducibility import StreamBook
    from stats_record import Recorder


LABEL = {
    "contact": "contact V/t=(-8,0,0), chiral +",
    "broken": "asymmetric V/t=(-8,+0.5,-0.5), chiral +",
    "mix": "asymmetric, equal chiral mixture",
    "gibbs": "asymmetric, Gibbs T=0.5t",
    "U0": "zero interaction, product state",
    "prod01": "|+>|+> product state",
}
CONDITION_GUIDE = {
    "observable": "13-setting position-pair entanglement witness W",
    "paper": "SM S4 A-B, Eq. (S23), Table S10 and Fig. S1. See also S2 G, S2 I, Table S7 and S3 A",
    "hopping": "t_A=t, t_B=-t",
    "asymmetric_interaction": "V/t=(-8,+0.5,-0.5) has no displacement-reflection center.",
    "preparations": LABEL,
}


def fig1_states():
    """Build the six model preparations for the witness protocol.

    Returns:
        Density matrices keyed by branch, mixture, Gibbs state or separable control.
    """
    out = {}
    for key, kw in [
        ("U0", dict(U=0.0)),
        ("contact", dict(U=8.0)),
        ("broken", dict(U=8.0, v1=0.5, v2=-0.5)),
    ]:
        H = C.build(**kw)
        IA, IB = C.current_ops(**kw)
        E, psi = C.chiral_branch(H, IA, IB, +1)
        out[key] = np.outer(psi, psi.conj())
        if key == "broken":
            E2, psi2 = C.chiral_branch(H, IA, IB, -1)
            out["mix"] = 0.5 * (out[key] + np.outer(psi2, psi2.conj()))
            out["gibbs"] = C.gibbs(H, 0.5)
    plus = np.zeros(N, complex)
    plus[0] = plus[1] = 1 / np.sqrt(2)
    v = np.kron(plus, plus)
    out["prod01"] = np.outer(v, v.conj())
    return out


def estimates(dists, M=None, rng=None):
    """Recover the quantities entering the pair-coherence witness.

    Args:
        dists: Thirteen joint outcome distributions.
        M: Shots per setting, or None for exact expectations.
        rng: Multinomial generator when sampling a finite number of shots.

    Returns:
        Three coherence magnitudes, off-pair probability and measured correlators.
    """
    if M is not None and rng is None:
        raise ValueError("Pass a random generator for finite-shot estimates.")
    c, Pq, vals = R.estimates(dists, M, rng)
    return np.abs(c), 1 - sum(Pq[j, j] for j in range(N)), vals


def W_lower(absc, q, M):
    """Construct the simultaneous Hoeffding lower endpoint for W.

    Args:
        absc: Estimated paired coherence magnitudes.
        q: Estimated probability outside detected equal-label pairs.
        M: Independent trials per setting.

    Returns:
        One-sided lower endpoint; a positive value certifies entanglement under the
        assumed readout.
    """
    d = np.sqrt(2 * LOGF / M)
    dq = np.sqrt(LOGF / (2 * M))
    return np.sum(np.maximum(0, np.asarray(absc) - d)) - 0.5 * min(1.0, q + dq)


def error_models(rng):
    """Build the specified deterministic and random pulse/detector models."""
    return [
        ("ideal", dict(eta=fixed(0, 0), dphi=fixed(0, 0))),
        ("pulse area +5% (common)", dict(eta=fixed(0.05, 0.05), dphi=fixed(0, 0))),
        ("pulse area 5% rms (random)", dict(eta=R.gauss(0.05, rng), dphi=fixed(0, 0))),
        ("phase offset 0.2/-0.1 rad (common)", dict(eta=fixed(0, 0), dphi=fixed(0.2, -0.1))),
        ("phase 0.1 rad rms (random)", dict(eta=fixed(0, 0), dphi=R.gauss(0.1, rng))),
        ("misassignment r = 3%", dict(eta=fixed(0, 0), dphi=fixed(0, 0), r=0.03)),
        ("atom loss 5%", dict(eta=fixed(0, 0), dphi=fixed(0, 0), loss=0.05)),
        ("residual interaction kappa=0.2", dict(eta=fixed(0, 0), dphi=fixed(0, 0), kappa=0.2)),
        ("combined*", dict(eta=R.gauss(0.03, rng), dphi=R.gauss(0.05, rng), r=0.01, loss=0.02, kappa=0.05)),
    ]


def hoeffding_M(W):
    """Find the first tested per-setting budget with positive nominal Hoeffding margin.

    Args:
        W: Positive model value of W.

    Returns:
        Smallest qualifying trial count in the declared search range, or None.
    """
    for M in range(10, 10**7):
        if W - len(PAIRS) * np.sqrt(2 * LOGF / M) - 0.5 * np.sqrt(LOGF / (2 * M)) > 0:
            return M


def clt_M(rho):
    """Find the first tested positive Gaussian witness margin.

    Args:
        rho: Joint density matrix under ideal measurement.

    Returns:
        Per-setting budget using exact single-shot variances and Bonferroni allocation,
        or None.
    """
    z = norm.ppf(1 - R.ALPHA / (2 * R.M_SET))
    dists = setting_distributions(rho, R.IDEAL)
    absc, q, vals = estimates(dists)
    sig = single_shot_sd(dists)
    sq = np.sqrt(q * (1 - q))
    W = np.sum(absc) - q / 2
    for M in range(10, 10**7):
        w = z * sig / np.sqrt(M)
        dab = np.sqrt(((w[:, 0] + w[:, 1]) / 4) ** 2 + ((w[:, 2] + w[:, 3]) / 4) ** 2)
        if W - dab.sum() - 0.5 * z * sq / np.sqrt(M) > 0:
            return M


def power90(rho):
    """Estimate the per-setting budget for 90 percent detection power.

    Args:
        rho: Joint state with positive model witness.

    Returns:
        Approximate Hoeffding and Gaussian budget projections and the delta-method noise
        coefficient.
    """
    z90 = norm.ppf(0.9)
    z = norm.ppf(1 - R.ALPHA / (2 * R.M_SET))
    dists = setting_distributions(rho, R.IDEAL)
    c, Pq, vals = R.estimates(dists)
    q = 1 - sum(Pq[j, j] for j in range(N))
    sig = single_shot_sd(dists)
    W = np.sum(np.abs(c)) - q / 2
    var = 0.0
    for i, cab in enumerate(c):
        u = cab / abs(cab) if abs(cab) > 1e-14 else 1.0
        var += (
            np.real(u) ** 2 * (sig[i, 0] ** 2 + sig[i, 1] ** 2)
            + np.imag(u) ** 2 * (sig[i, 2] ** 2 + sig[i, 3] ** 2)
        ) / 16
    sdW = np.sqrt(var + q * (1 - q) / 4)
    coefH = len(PAIRS) * np.sqrt(2 * LOGF) + 0.5 * np.sqrt(LOGF / 2)
    w = z * sig
    coefG = np.sum(
        np.sqrt(((w[:, 0] + w[:, 1]) / 4) ** 2 + ((w[:, 2] + w[:, 3]) / 4) ** 2)
    ) + 0.5 * z * np.sqrt(q * (1 - q))
    return (
        int(np.ceil(((coefH + z90 * sdW) / W) ** 2)),
        int(np.ceil(((coefG + z90 * sdW) / W) ** 2)),
        sdW,
    )


def report_budgets(states, Wtrue, rng, record):
    """Project shot budgets and check detection power on the two benchmark states."""
    print(
        "\n    shots per setting (total = 13 x) for W_lower > 0. 'power 1/2': the mean data just certify;"
    )
    print("    'power 0.9': certified in 90% of runs (sd of W_hat from the single-shot variances).")
    print(
        f"    {'state':<24s} {'W':>7s} {'Hoeffding 1/2':>14s} {'Hoeffding 0.9':>14s} {'Gaussian 1/2':>13s} {'Gaussian 0.9':>13s}   sd(W_hat)"
    )
    budget = {}
    for k in ["contact", "broken", "mix", "gibbs"]:
        Mh = hoeffding_M(Wtrue[k])
        Mc = clt_M(states[k])
        Mh9, Mc9, sdW = power90(states[k])
        budget[k] = (Mh, Mh9)
        print(
            f"    {LABEL[k]:<24s} {Wtrue[k]:7.4f} {Mh:6d} ({13 * Mh:6d}) {Mh9:6d} ({13 * Mh9:6d}) {Mc:5d} ({13 * Mc:6d}) {Mc9:5d} ({13 * Mc9:6d})   {sdW:.3f}/sqrt(M)"
        )


    def power_sample(d, M, k):
        """Record one simulated witness-detection trial.

        Args:
            d: Ideal measurement distributions.
            M: Independent shots per setting.
            k: Preparation label used to look up the true witness.

        Returns:
            True if the simulated lower endpoint is positive.
        """
        absc, q, _ = estimates(d, M, rng)
        wl = W_lower(absc, q, M)
        record.record("A-power", [k, M], np.sum(absc) - q / 2, Wtrue[k], lower=wl)
        return wl > 0


    print(
        "    Monte Carlo check of the Hoeffding power-0.9 numbers (ideal readout, 400 repetitions):"
    )
    for k in ["mix", "gibbs"]:
        M = budget[k][1]
        rng.set_context("A-power", k, M)
        d = setting_distributions(states[k], R.IDEAL)
        pw = np.mean([power_sample(d, M, k) for _ in range(400)])
        print(f"      {LABEL[k]:<24s} M = {M}: P(W_lower > 0) = {pw:.3f}")


def report_bias(states, order, Wtrue, models, rng, record):
    """Evaluate systematic bias and save the per-condition estimates."""
    NDRAW = 400
    print(
        f"\n(B) systematic bias of the infinite-shot estimate W_sys - W (random models: mean +- sd over {NDRAW} draws)"
    )
    print(f"    {'error model':<36s}" + "".join(f"{LABEL[k]:>40s}" for k in order))
    bias = {}
    for name, err in models:
        row = []
        for k in order:
            rng.set_context("B-systematic", name, k)
            ndr = NDRAW if R.is_random(err) else 1
            ws = []
            for _ in range(ndr):
                absc, q, _ = estimates(setting_distributions(states[k], err))
                ws.append(np.sum(absc) - q / 2 - Wtrue[k])
                record.record("B-systematic", [name, k], np.sum(absc) - q / 2, Wtrue[k])
            ws = np.array(ws)
            bias[(name, k)] = (ws.mean(), ws.std(), ws.max())
            row.append(f"{ws.mean():+8.4f}" + (f"±{ws.std():.4f}" if ndr > 1 else " " * 7))
        print(f"    {name:<36s}" + "".join(f"{x:>40s}" for x in row))
    print("    * combined: pulse area 3% rms, phase 0.05 rad rms, r = 1%, loss 2%, kappa = 0.05")
    print(
        "    'random' errors are drawn once per setting (slow drift between settings); shot-to-shot phase noise of rms s"
    )
    print("    instead multiplies every |c_ab| by exp(-s_A^2/2 - s_B^2/2) and is conservative.")
    print("    Hoeffding shots per setting with the mean combined-model bias (W_sys = W + bias):")
    for k in ["contact", "broken", "mix", "gibbs"]:
        Ws = Wtrue[k] + bias[("combined*", k)][0]
        print(
            f"      {LABEL[k]:<24s} W_sys = {Ws:.4f}: {hoeffding_M(Ws)} per setting, {13 * hoeffding_M(Ws)} total"
        )
    return bias


def report_coverage(states, order, Wtrue, models, rng, record):
    """Evaluate the finite-shot detection and coverage rates."""
    NREP = 400
    print(
        f"\n(C) Monte Carlo, {NREP} repetitions per entry. Entries: P(W_lower > 0) / P(W_lower <= W)."
    )
    print("    For the two separable states P(W_lower > 0) is the false-positive rate.")
    for M in [500, 2000]:
        print(f"    M = {M} shots per setting ({13 * M} in total):")
        print(f"    {'error model':<36s}" + "".join(f"{LABEL[k]:>40s}" for k in order))
        for name, err in models:
            row = []
            for k in order:
                rng.set_context("C-MC", M, name, k)
                pos, cov = 0, 0
                for _ in range(NREP):
                    absc, q, _ = estimates(setting_distributions(states[k], err), M, rng)
                    wl = W_lower(absc, q, M)
                    record.record("C-MC", [M, name, k], np.sum(absc) - q / 2, Wtrue[k], lower=wl)
                    pos += wl > 0
                    cov += wl <= Wtrue[k] + 1e-12
                row.append(f"{pos / NREP:5.3f}/{cov / NREP:5.3f}")
            print(f"    {name:<36s}" + "".join(f"{x:>40s}" for x in row))


def report_boundaries(bias, models):
    """Report the largest upward bias on the separable boundary controls."""
    # ---------------------------------------------------------------- (D) worst case for the separable boundary states
    print(
        "\n(D) largest upward bias on the separable boundary states (W = 0) over all models and draws:"
    )
    for k in ["U0", "prod01"]:
        mx = max(bias[(name, k)][2] for name, _ in models)
        sd = max(bias[(name, k)][1] for name, _ in models)
        print(
            f"    {LABEL[k]:<24s} max (W_sys - W) = {mx:+.4f} (largest sd {sd:.4f}); Hoeffding margin at M = 2000: "
            f"{len(PAIRS) * np.sqrt(2 * LOGF / 2000) + 0.5 * np.sqrt(LOGF / 4000):.3f}"
        )
    margin_coef = len(PAIRS) * np.sqrt(2 * LOGF) + 0.5 * np.sqrt(LOGF / 2)
    mx = max(bias[(name, k)][2] for name, _ in models for k in ["U0", "prod01"])
    print(
        f"    the Hoeffding margin {margin_coef:.2f}/sqrt(M) exceeds this largest bias for M < {int((margin_coef / mx) ** 2)} per setting"
    )


def main():
    """Run the 13-setting witness experiment and record its synthetic trials."""
    rng = StreamBook("a1_w_protocol", 20261106)
    record = Recorder("a1_w_protocol", condition_guide=CONDITION_GUIDE)
    models = error_models(rng)
    states = fig1_states()
    order = ["contact", "broken", "mix", "gibbs", "U0", "prod01"]
    Wtrue = {k: C.witness(states[k]) for k in order}
    Ntrue = {k: C.negativity(states[k]) for k in order}

    print(
        "Position-pair entanglement witness W (SM S4 A-B, Eq. (S23), Table S10 and Fig. S1. See also S2 G, S2 I, Table S7 and S3 A): 13 settings (12 joint correlators + double occupancy), Hoeffding union bound, alpha = 0.05"
    )
    print(
        "pulse phases phi/pi for X and Y on every bond:",
        sorted({(k[2], float(v / np.pi)) for k, v in PHI.items()}),
    )
    print("\nstates:", "  ".join(f"{LABEL[k]}: W={Wtrue[k]:+.4f}, N={Ntrue[k]:.4f}" for k in order))

    # ---------------------------------------------------------------- (A) ideal identity and shot budgets
    err0 = R.IDEAL
    dev = 0.0
    for k in order:
        absc, q, _ = estimates(setting_distributions(states[k], err0))
        dev = max(dev, abs(np.sum(absc) - q / 2 - Wtrue[k]))
    print(f"\n(A) ideal protocol reproduces W exactly: max |W_protocol - W| = {dev:.1e}")
    report_budgets(states, Wtrue, rng, record)
    bias = report_bias(states, order, Wtrue, models, rng, record)
    report_coverage(states, order, Wtrue, models, rng, record)
    report_boundaries(bias, models)


if __name__ == "__main__":
    main()
