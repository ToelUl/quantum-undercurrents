# Quantum Undercurrents

Code and reference data for [*Quantum Undercurrents: Hidden Schmidt Circulation in Stationary States*](https://arxiv.org/abs/2612.28408) by Qian-Rui Lee and Daw-Wei Wang.

[arXiv:2612.28408v1 (PDF)](https://arxiv.org/pdf/2612.28408v1) · [Numerical supplement v0.29-r5](https://github.com/ToelUl/quantum-undercurrents/releases/tag/v0.29-r5) · [Find a calculation](#from-a-question-to-the-calculation) · [How to cite](#license-and-citation)

**Can stationary states with identical marginals carry opposite currents?** [Table I](https://arxiv.org/pdf/2612.28408v1#page=7) shows what happens when three separable stationary states share both marginals, the Hamiltonian and the one-sided discord on A. The current from block 2 to block 1 is zero for one state and has opposite signs for the other two.

Each block is a full eigenspace of the reduced state on A. Flip the phase of block 1 and resume evolution under the original Hamiltonian. The initial slope of the block-2 population reveals the sign of the pre-flip current. [Compare the three rows](numerics/example-replay-report.json#L26-L60) without installing anything.

## Reproduce Table I

Run these commands from the repository root in a Python **3.12.13** virtual environment.

```shell
python -m pip install -r requirements.txt
python -B numerics/edge_checks.py --table-i
```

For the **standalone ZIP**, follow the [setup instructions](numerics/README.md#standalone-zip) and run `python -B edge_checks.py --table-i` from the extracted directory.

In `rows`, compare `J_1_from_2_over_Delta` with `level2_initial_slope_in_Delta_over_hbar`. By [Eq. (15)](https://arxiv.org/pdf/2612.28408v1#page=7), the slope is twice the current in these units. Round each column separately to match the printed table.

## Replay the archived results

The commands below use the repository root. For the ZIP, see the [standalone replay commands](numerics/README.md#reproduce-the-archived-numerical-records). The [numerical supplement](numerics/README.md) includes model inputs, synthetic counts and reference outputs. The replay and measurement functions run offline after installation.

```shell
python -c "from pathlib import Path; Path('results').mkdir(exist_ok=True)"
python -B numerics/replay.py --report results/replay.json
python -B numerics/ring-crosscheck.py --output results/gibbs.json
```

The replay verifies 105 file digests and recomputes 14 reference records. For the large sampling study it pools the archived summaries of 1,787,040 trials across 20 seeds. It draws no new trials for that study. To test the sampling code itself, [regenerate seed 0](#regenerate-seed-0).

### From a question to the calculation

The references below follow the [arXiv v1 PDF](https://arxiv.org/pdf/2612.28408v1). The [Supplemental Material (SM)](https://arxiv.org/pdf/2612.28408v1#page=36) begins on page 36.

| Question | Paper location | Entry point or result |
| --- | --- | --- |
| Can the current reverse at fixed marginals? | Secs. II–III, [Table I and Eq. (15)](https://arxiv.org/pdf/2612.28408v1#page=7), Appendix A 4 e | [edge_checks.py](numerics/edge_checks.py) builds the three states. Compare each current and post-flip slope in `results/replay.json` → `table_I.rows`. The optimized discord proof is in SM S5. |
| What do 512 trials per input measure? | Sec. III A (contrast), Fig. 2(b) (ideal curves), Sec. III B (circuit model), SM S2 C and [Table S6](https://arxiv.org/pdf/2612.28408v1#page=44) (budget) | [circuit.py](numerics/circuit.py) models the one-delay preparation contrast. [check_certificate.py](numerics/check_certificate.py) tests the separate two-delay sign calibration. |
| Which current does the ring model resolve? | Eqs. (3), (22), [Fig. 3](https://arxiv.org/pdf/2612.28408v1#page=11), Tables II–III, SM Table S2 | [a1_common.py](numerics/support/statistics/generators/a1_common.py) groups complete blocks. [a1_readout.py](numerics/support/statistics/generators/a1_readout.py) evaluates fixed momentum edges. |
| How does breaking a mirror change the current? | Fig. 4, [Fig. 5(a)](https://arxiv.org/pdf/2612.28408v1#page=16), Eq. (26), Appendix D 1 | [geometry_check.py](numerics/geometry_check.py) evaluates the twisted geometry. [linresp_check.py](numerics/linresp_check.py) compares both response terms with a finite difference. |
| What can a position image tell us? | Sec. V, [Eq. (29)](https://arxiv.org/pdf/2612.28408v1#page=18), Appendix D 5, SM S2 E–F | [triangle_check.py](numerics/triangle_check.py) computes the displacement scores. [Compare the first two cases](numerics/triangle-results.json#L8-L102) to see how similar momentum circulations can give different block currents. [ring-crosscheck.py](numerics/ring-crosscheck.py) gives five Gibbs cases in `results/gibbs.json`. |
| When do two momenta share one block? | Secs. IV C and V, SM [Table S4](https://arxiv.org/pdf/2612.28408v1#page=40) and S2 H | [block_labels.py](numerics/block_labels.py) assigns the modes at [11 parameter points](numerics/block-labels.json). See `momentum_block_labels.cases_verified` in the replay. |
| Can entanglement survive at zero block current? | SM S4 A–B, Eq. (S23), [Table S10 and Fig. S1](https://arxiv.org/pdf/2612.28408v1#page=55) | Compare `witness` and `negativity` in [a1_common.py](numerics/support/statistics/generators/a1_common.py). The case key `table_v_low_temperature` identifies the Gibbs row of SM Table S10. |
| How many independent measurements are needed? | SM S2 G–I, [Table S7](https://arxiv.org/pdf/2612.28408v1#page=50) and [Tables S8–S9](https://arxiv.org/pdf/2612.28408v1#page=52) | [regenerate.py](numerics/support/regenerate.py) runs the witness and signed-current simulations. The marginal-gap test uses independent momentum data. |

## Regenerate seed 0

**Reference environment.** All 309 condition summaries matched exactly on Windows 11 (AMD Ryzen 9 9950X) and Windows Server 2022 (Intel Xeon Platinum 8573C). Both runs used Python 3.12.13, NumPy 2.5.4 and SciPy 1.18.1. Both libraries used the single-threaded OpenBLAS `SkylakeX` kernel during sampling.

On Windows, first run `python -B tests/probe_seed_zero.py`. It reports the two kernels and checks 400 trials of the first signed-current condition. If it explicitly recommends `SkylakeX` after testing that kernel, set `$env:OPENBLAS_CORETYPE = 'SkylakeX'` in the same PowerShell session before regeneration. If the probe fails, record its output and check the environment before attempting an exact comparison. Never force a kernel that the CPU or operating system cannot run.

Use a new output directory. The following commands draw 38,116 signed-current trials and 51,236 witness trials, then check all 309 summaries.

```shell
python -B numerics/support/regenerate.py statistics results/seed-00 --seed 0
python -B tests/check_seed_zero.py results/seed-00
```

The default check requires exact counts and uses `math.isclose` with relative tolerance `1e-9` and absolute tolerance `2e-10` for continuous statistics. For the stricter check used in CI, run `python -B tests/check_seed_zero.py results/seed-00 --exact`. It requires equality of every field in all 309 condition summaries.

**Why a fixed seed can give different counts.** Different processors can select different OpenBLAS kernels. Small rounding differences in the input probabilities can change the sampled counts and subsequent random draws. On the same Ryzen system, switching to `Haswell` gave 366 detections in the first 400 trials (reference 363). In the full seed-0 run, 49 of 309 summaries failed even the default check. See the [sampling comparison](numerics/README.md#sampling-across-processors) for details.

## Use your own measurements

Run this example from the repository root. For the 13-setting position-pair witness, replace the three illustrative coherence magnitudes, the off-pair probability `q` and the independent trials per setting `M` with your measurements. A positive lower endpoint certifies entanglement under the readout assumptions of SM S2 G, Eq. (S17). The witness is defined in SM S4 A, Eq. (S23).

```python
from numerics.support.statistics.generators.a1_w_protocol import W_lower

lower = W_lower([0.16, 0.12, 0.10], q=0.10, M=2100)
print(lower)  # approximately 0.07918
```

For the signed momentum circulation, the example below generates ideal coherences for the supplied Gibbs preparation. For experimental data, pass your measured coherences and calibrated site-basis Hamiltonian directly to `J_from_coherences`. Each sector supplies three complex, unnormalized matrix elements in pair order `(0,1), (0,2), (1,2)`. Sector populations are already included in those elements.

```python
from numerics.support.statistics.generators.a1_j_readout import (
    J_from_coherences, measure, prepare_states,
)

rho, H, _ = prepare_states()["gibbs"]
sectors = [0, 1, 2]
coherences, _ = measure(rho, sectors)
current = J_from_coherences(coherences, H, sectors)
print(current)  # approximately -0.15871 in the model's energy units
```

The positive orientation is `k1 -> k0 -> k2 -> k1`. In this zero-flux example two modes share a marginal block. The momentum circulation is finite while the current between the two complete blocks vanishes (Sec. V and SM Table S10). Interpreting a mode current as a quantum undercurrent requires resolved complete marginal blocks.

## Verify the checkout and standalone ZIP

`python -B -m unittest discover -s tests -v` checks the [supplement manifest](numerics/manifest-sha256.json), replay, Gibbs cross-check and both measurement imports. Run the separate seed-0 commands above to test fresh sampling.

The [standalone ZIP](https://github.com/ToelUl/quantum-undercurrents/releases/tag/v0.29-r5) `Quantum-Undercurrents-numerics-v029-r5.zip` contains the 106 files in `numerics/`, including the manifest. Compare the ZIP’s SHA-256 with the separate `.sha256` file before extraction. On Windows use `Get-FileHash -Algorithm SHA256 Quantum-Undercurrents-numerics-v029-r5.zip`. On Linux use `sha256sum -c Quantum-Undercurrents-numerics-v029-r5.zip.sha256`. GitHub’s automatic source archives contain the full repository and have different checksums.

## License and citation

For the physics, cite Qian-Rui Lee and Daw-Wei Wang, [*Quantum Undercurrents: Hidden Schmidt Circulation in Stationary States*](https://arxiv.org/abs/2612.28408), arXiv:2612.28408 [quant-ph] (2026).

<details>
<summary>BibTeX for the preprint</summary>

```bibtex
@misc{LeeWang2026QuantumUndercurrents,
  author        = {Lee, Qian-Rui and Wang, Daw-Wei},
  title         = {{Quantum Undercurrents: Hidden Schmidt Circulation in Stationary States}},
  year          = {2026},
  eprint        = {2612.28408},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  url           = {https://arxiv.org/abs/2612.28408}
}
```

</details>

If you use the code or data, please also cite Qian-Rui Lee and Daw-Wei Wang, [*Quantum Undercurrents: Numerical Supplement*, v0.29-r5](https://github.com/ToelUl/quantum-undercurrents/releases/tag/v0.29-r5). [CITATION.cff](CITATION.cff) contains the software citation.

The Python code and tests use the [MIT License](LICENSE). Copyright (c) 2026 Qian-Rui Lee

Original documentation and licensable numerical data use [CC BY 4.0](numerics/LICENSE-DATA.md). The article, its Supplemental Material, manuscript excerpts, artwork and third-party content are excluded. See the [license scope and suggested credit](numerics/LICENSE-DATA.md).
