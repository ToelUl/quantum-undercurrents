# Quantum Undercurrents — numerical supplement v0.29-r5

Qian-Rui Lee and Daw-Wei Wang

## License and citation

The Python code uses the [MIT License](LICENSE). Copyright (c) 2026 Qian-Rui Lee

Original documentation and licensable numerical data use [CC BY 4.0](LICENSE-DATA.md). The article, manuscript excerpts, artwork and third-party content are excluded. See [LICENSE-DATA.md](LICENSE-DATA.md) for the scope and a suggested credit.

Please cite Qian-Rui Lee and Daw-Wei Wang, *Quantum Undercurrents: Numerical Supplement*, v0.29-r5. [CITATION.cff](CITATION.cff) provides the machine-readable citation and the repository address.

## Standalone ZIP

Extract the ZIP into a fresh directory. In a Python 3.12.13 virtual environment run `python -m pip install -r requirements.txt` from that directory. The replay runs offline once the dependencies are installed. It checks the 105 files listed in [manifest-sha256.json](manifest-sha256.json) before starting the numerical comparisons.

## Read the code alongside the paper

The article references follow the 12 December 2026 edition of v0.29. The reference data and synthetic trials originate in v0.26. Run the following commands from this directory to check the five Gibbs preparations and replay the reference calculations.

```text
python -B ring-crosscheck.py --output gibbs-report.json
python -B replay.py --report replay-report.json
```

For the 20-seed sampling study, `replay.py` pools archived summaries. To draw new trials, use the [regeneration commands](#large-scans-and-sampling-records) and check the [reference environment](#sampling-across-processors) first.

| Question in v0.29 | Start here | What to look for |
|---|---|---|
| How do the three separable stationary states in Table I give different currents at fixed marginals and resources? | [edge_checks.py](edge_checks.py), function `table_i`. Run `python -B replay.py --report replay-report.json`. | Open `table_I.rows` in the report. The pre-pulse current runs from paper level 2 to level 1 for a positive sign. The field `level2_initial_slope_in_Delta_over_hbar` gives the independently calculated level-2 slope after flipping level 1. The optimized discord proof is in SM S5. |
| How can two states with identical marginals have opposite currents? Sec. II, Eqs. (6), (9)–(10), App. A 4 b–d | [edge_checks.py](edge_checks.py), function `dark_checks` | Compare each state with its conjugate, including the separable example at eta = 1/8. The sign comes from the coupled joint coherence. |
| How does a local intervention reveal the original direction? Sec. III, Eqs. (15)–(18), Fig. 2, App. E 1 | [circuit.py](circuit.py), [isometry_check.py](isometry_check.py), [xy_check.py](xy_check.py), [direct_circuit.py](direct_circuit.py) | Flip paper block 1 on A and monitor block 2. Hardware digits 0, 1, 2 correspond to paper levels 1, 2, 3. Decoding subtracts A's digit from B's modulo three. |
| Which experimental errors enter the sign certificate? SM S2 B–D | [check_certificate.py](check_certificate.py), [probe.py](probe.py) | Compare backward-propagated effects with forward-evolved states. Counts are synthetic. The systematic allowance requires separate physical calibration. |
| When does symmetry forbid current? Secs. IV B–C, Fig. 5(a), App. B, App. D 1 and SM S1 | [linresp_check.py](linresp_check.py), [scan kernel](support/scan/va2_scan.py), [scan classes](support/scan/run_va2.py) | Compare both terms of Eq. (26) with the derivative in Fig. 5(a). The scan's SVD-channel maximum enters class counts only for resolved energy/momentum branches, separated occupied weights and rank at least three. |
| How are the states in Table III and SM Tables S2 and S10 prepared? | [Triangle model and observables](support/statistics/generators/a1_common.py) | Use `build` with the interaction triples in the SM Table S2 caption, `tA=1` and `tB=-1`. For each pure row, `chiral_branch` selects the positive mean-current ground state. The last interaction also gives the equal mixture of the two branches and the Gibbs state at `T=0.5`. |
| Which state gives the repeated Schmidt weights in the repulsive triangle in Appendix C 1? | [Triangle model and momentum sectors](support/statistics/generators/a1_common.py) | Set `V=(8,0,0)`, `tA=tB=1` and zero flux. With `P = pair_basis(1)`, take the highest-energy eigenvector of `P.conj().T @ H @ P` and return it to the site basis with `P`. The marginal weights round to `(0.522, 0.239, 0.239)`. |
| What does the snapshot measure? Sec. V, Eq. (29), App. D 5 and SM S2 E–F | [ring-crosscheck.py](ring-crosscheck.py), [triangle_check.py](triangle_check.py), [geometry_check.py](geometry_check.py), [round2_check.py](round2_check.py) | Compare the independent position score, momentum-edge currents and grouped marginal projectors for zero and finite flux. Fig. 4 shows the mirror geometry. The finite-range interpolation and accepted-pair budget are in SM S2 F. |
| What does the witness certify? SM S4 A–C, Eq. (S23), Table S10 and Fig. S1 | [state and observable definitions](support/statistics/generators/a1_common.py), [quadrature readout](support/statistics/generators/a1_readout.py) | Compare the leakage-corrected witness with partial-transpose negativity. SM S2 G and Table S7 describe the 13 settings and their trial budgets. |

In the site basis the joint index is `N*a+b`. A current matrix entry `J[a,b]` is positive for flow **from b to a**. The code usually stores the current in energy units; division by hbar gives a probability rate. In the trimer, `r=(b-a)%3` labels the position of B relative to A. The oriented momentum cycle is 1 → 0 → 2 → 1. A fixed momentum signal can survive when two equal-weight modes enter the same marginal eigenspace and their external currents cancel. Historical JSON field names such as `Fourier_edges` identify the fixed-mode readout. For a true block comparison see `block_currents` in `a1_common.py`.

The ordinary replay validates archived scientific quantities, including counts and schedules. When a record contains the producing script's digest, the replay also verifies that the reported digest matches the file actually executed. The archived reference files retain the original digests. Use [support/regenerate.py](support/regenerate.py) to launch the optional scan or statistical drivers in fresh directories. The model and readout functions are in `a1_common.py`, `a1_readout.py` and `va2_scan.py`. The two statistical drivers also expose the measurement functions shown below.

## Use a measurement function with your own data

From the extracted archive root, the statistical modules can be imported in a notebook or Python program. For the position-pair witness, supply the three estimated coherence magnitudes, the estimated off-pair probability and the number of independent trials per setting. The following illustrative inputs give a one-sided lower endpoint for W under the assumptions of SM S2 G, Eq. (S17). The witness and its negativity bound are in SM S4 A.

```python
from support.statistics.generators.a1_w_protocol import W_lower

lower = W_lower([0.16, 0.12, 0.10], q=0.10, M=2100)
```

For the signed momentum-edge current, import the estimator from the same directory. Here an exact readout of a specified preparation illustrates how to supply the current reconstruction with the sector coherences.

```python
from support.statistics.generators.a1_j_readout import (
    J_from_coherences, measure, prepare_states,
)

rho, H, _ = prepare_states()["gibbs"]
sectors = [0, 1, 2]
coherences, populations = measure(rho, sectors)
current = J_from_coherences(coherences, H, sectors)
```

Both imports provide functions without starting a simulation or creating research output. For a finite-shot simulation, pass the shots per setting as `M` and your generator as `rng` to `measure` or to the witness module's `estimates`. To regenerate the paper's seeded trials with their original conditioned streams, use the statistics command below.

In Sec. V, `triangle_check.site` and `sectors` use `t_B/t_A=0.7` and zero B phase. The A-loop phase is in radians, with `exp(+i*phi_A/3)` on each forward bond. Use `a1_common.build(tA=..., tB=..., pA=..., pB=..., V=...)` for a different Hamiltonian. The five-case Gibbs report includes the paper location for every preparation. The zero- and one-radian snapshots are in Sec. V and SM S2 F. SM S2 H gives the separate momentum budget for the small splitting at 0.02 rad. The stable key `table_v_low_temperature` names the `T/t=0.5` Gibbs state in Secs. IV C and V and SM Table S10. The separable state at `T/t=12.74` is discussed in Appendix D 4 and SM S4 B. SM Table S4 lists the parameters.

In the signed-current and witness protocols, the asymmetric interaction has `t_A=t`, `t_B=-t` and `V/t=(-8,+0.5,-0.5)`. Its three displacement energies have no reflection center. The contact control has `V/t=(-8,0,0)`. The archived symbol `U=8t` is the positive well depth, so `V_0=-8t`. New per-seed summaries include a `condition_guide` explaining stable preparation and interaction keys such as `"no mirror"`. Those keys also identify the original conditioned random streams and the archived summaries. At zero applied flux, every incoherent mixture of the two chiral ground branches gives the same specified momentum-edge current. The equal mixture has two complete marginal blocks, so its stationary net current between them vanishes.

## Read Table I and the triangle endpoints

[example-replay-report.json](example-replay-report.json) is a completed run of the command above. In `table_I.rows`, `uncoupled_12_23` has zero current and zero initial slope even though its imaginarity and block-dephasing entropy gain are positive. The other two rows carry equal and opposite currents. Currents are in units of Delta and slopes in Delta/hbar. The program constructs the three states of Appendix A 4 e, checks their two marginals, stationarity, spectra and purity certificate, and evaluates the resources in the common product basis. The paper rounds each observable after both columns have been calculated. For just these three rows run `python -B edge_checks.py --table-i`.

[block-labels.json](block-labels.json) identifies the source and destination of each fixed momentum edge, the rank and eigenvalues of each marginal block, and the row and column of its current matrix. Its `cases` entries carry the preparation parameters and use a common grouping rule. Sort the weights in ascending order and start a new group when a weight exceeds the smallest weight in the current group by more than the absolute tolerance. Both triangle entry points use 1e-10 and retain their historical display orders. The general statistics helper uses the same rule with its original default of 1e-9. In the threshold example, both triangle entry points return the sets {0,1} and {2}. The adjacent-gap result is included for historical comparison. The two one-radian cases give the positive edge from k1 to k0 at matrix entries [0,1] and [0,2] for positive and negative twist, respectively. In the zero-flux case, `doublet_rotation` gives both projectors and the signed external currents. For nonuniform bonds, use the printed site projectors. The small-flux examples distinguish the twist on B in Sec. IV C from the twist on A in Sec. V and SM S2 H. Numerical grouping tolerances and experimental resolution are recorded separately. To recreate the companion run `python -B block_labels.py --output new-block-labels.json`.

For any orthonormal basis B of the degenerate space and any unitary U acting within it, (BU)(BU)† = BB†. The recorded complex rotation tests this identity and evaluates the external current with each reconstructed projector.

## Reproduce the archived numerical records

Extract the complete ZIP into one directory. With Python, NumPy and SciPy installed, run from that directory:

```text
python -B replay.py --report replay-report.json
```

The replay verifies the package digests and compares the outputs of the twelve original programs with fourteen archived reference records. It also reconstructs Table I and regenerates the endpoint companion. It runs offline with Python, NumPy and SciPy. The results record model tolerances, code digests, environment and seeds. The comparison permits roundoff in continuous quantities and requires exact agreement on counts, settings and schedule structure.

## Two inputs at one delay

With 512 shots per input, the 96% two-sided Hoeffding half-width for the difference is 0.08741. The independent 99% calibration allowance is 0.02. Inserting the nominal difference 0.252425 into the lower confidence endpoint gives 0.14501. Under the nominal sampling model, with probability at least 95% the endpoint from repeated data is at least 0.05760. Sec. III A reports this comparison at a single delay. Figure 2(b) shows the ideal curves. Sec. III B describes the circuit model. SM S2 C derives the bound reported in the first row of Table S6. The short-time slope and the two-delay sign test have separate trial budgets. See the peak probabilities in `circuit_results.json`.

## Calibration using three auxiliary inputs

Before each of the two preparation programs, hold A in hardware digit 0. Prepare B in one of three states with vectors (√3, 1, 0)/2, (√3, −1, 0)/2 or (0, 1, 0). The signed weights (2/3, 2/3, −1/3) reconstruct the joint target reset projector |00⟩⟨00|. Run the entire preparation, flip, evolution and detection sequence on fresh copies at each delay. The endpoint order is π/2 followed by 3π/2 in the stored tables. Randomly interleave these settings in a physical implementation.

`calibration-design.json` records the fixed sampling plan. `certificate-results.json` gives both endpoint probabilities and the twelve actual integer **synthetic counts** from NumPy PCG64 seed 250021. Each cell has 8,000,000 independent binomial trials, or 96,000,000 total. For each auxiliary input subtract the second measured frequency from the first, then subtract its ideal difference. Weight the three resulting errors and add 0.000914099 in simultaneous sampling allowance and 0.000250 in external systematic allowance to the absolute weighted error. The nominal upper endpoints are 0.208689 and 0.205705, each below 0.210. Doubling the modeled decoherence rates puts both absolute biases above the cap.

The same signed weights reconstruct both the physical target response and the ideal target difference for each program. The weighted ideal predictions are +0.458162 and -0.458162. The weighted synthetic counts give +0.25064 and -0.25362. The later target trials independently sample those programs. Their ideal signs are already specified by the weighted ideal reference predictions. The 0.210 cap bounds an absolute error in the difference of two report probabilities.

For the physical comparison, allocate separate copies of each dark state and of the equal mixture to direct joint detection and to the local phase-flip measurement. In the positive dark state the modeled direct result, expressed as 4J/Delta, is about 0.419, while the modeled two-delay difference is 0.251. Their ratio of about 0.60 compares the two modeled responses. The direct simulation assumes ideal joint detection and the dynamic simulation includes single-site detection errors. The ideal null for the equal mixture is tested by measuring offsets and uncertainties.

This certificate applies to the two specified preparation programs and their reset input. It assumes independent trials and a separately established joint bound on reference preparation, target reset, stable calibrated ideal predictions and transfer of the entire sequence between calibration and test. Any leakage or device memory that affects the readout enters that allowance. Its failure allocation is 0.005 for sampling and 0.005 for the external bound. Reference qualification and hardware drift characterization require additional resources. After the calibration passes, the two specified programs use 80,000 additional target shots, for 96,080,000 total and a target counting failure allocation of 0.04. Certifying the 0.00025 systematic allowance and testing both marginals require separate resources. Directly sampling four program-delay combinations at 8,000,000 target shots each gives the same counting radius under matched sampling assumptions. That comparison covers counting precision alone. All reported counts were generated from the model. The nominal endpoint-difference error has operator norm 0.393247 across the full logical input space after preparation, which exceeds 0.210.

## Programs and reference records

| Program | Inputs and outputs |
|---|---|
| `check_certificate.py` | Builds a separate Heisenberg propagation of the four-level gate and leakage channels using the gate lists and parameters in `circuit.py`. Checks the full-space, logical-space and dark-plane error norms, the three-probe reconstruction, nominal and doubled decoherence, synthetic counts and both upper bounds. Running `python -B check_certificate.py` prints the full record for comparison with `certificate-results.json`. |
| `xy_check.py` | Verifies the full nine-dimensional signed edge operator from the two local settings X on A with Y on B, and Y on A with X on B. Both measurements use the unflipped preparation and average every product score, including zeros. `xy-expected.json` gives the expectations and current for the two ideal dark states and their equal mixture. Physical use requires calibrated local quadratures, joint readout and treatment of leakage. |
| `isometry_check.py` | Builds independent three- and nine-dimensional matrices; tests the Hamiltonian, addressed pulse and local effect on the paired subspace. Compares the state vectors, both theoretical probability curves, incoherent mixture and unpulsed control with Fig. 2 data at 401 angles. Reference: `isometry-expected.json`, `dark_readout_curves.csv`. |
| `circuit.py` | Two-qutrit gate model, timing, physically distinct errors and simulated readouts. Original `circuit_schedule.json`, `circuit_results.json` and `circuit_methods.md` include the programmed gates and parameters. Running this script directly writes outputs beside it. |
| `probe.py` | Imports the adjacent circuit model. Computes reported probabilities at both selected delays under ideal, nominal and doubled-decoherence settings. References: `probe.json`, `round2-circuit-replay.json`. |
| `verify_science.py` | Uses `probe.json`. Independently tests the analytical probabilities and controls, timing and bias bounds, degenerate triangle, and witness identities. Writes `checks-replayed.json` in the temporary directory. The earlier `checks.json` records the project copy before the input path was adapted. |
| `round2_check.py` | Uses `probe.json` and `geometry.json`. Reconstructs the realized-coupling site Hamiltonian, relative-position probabilities, signed snapshot, ideal accepted-shot count, lifetime comparison, gain, offset and bias margin. `round2-expected.json` retains the original project script digest; the portable copy changes the input path. Both input digests must agree. |
| `geometry_check.py` | Fits the radial interaction and evaluates the proposed triangle geometry. `geometry.json` records the inputs and predicted energies. `source-note.md` identifies the measured input settings. |
| `triangle_check.py` | Original triangle simulations with the specified thermal points, ramp, calibrated snapshots, count vectors and independent-frame example. Reference: `triangle-results.json` and `triangle-methods.md`. |
| `linresp_check.py` | Evaluates both terms of the linear current response and the finite-difference derivative in both sectors at two symmetric interactions. `linresp_check.txt` contains the five output rows, including the finite-perturbation check. |
| `edge_checks.py` | Independently constructs the nine-dimensional decoded current operator in the manuscript's signed quadrature convention. Checks the conjugate pure/separable examples, zero commutators, both marginals, current signs, Gibbs block-coupling norm, correlation loss and all six finite sizes. Reference in `edge-expected.json`. |
| `direct_circuit.py` | Builds the direct decoder and detector rotation from the existing native gate model. Compares the unconditional joint score for ideal gates, nominal gates and doubled decoherence. The final joint detector is ideal. No two-delay binary readout calibration is transferred. Reference in `direct-circuit-expected.json`. |

## Large scans and sampling records

`support/scan` contains the twelve-class generator, exact stdout and class counts for the 27,046 eligible states in the symmetry scan (SM Table S1). `support/statistics` contains the seven source modules used in the 20-seed experiment, 40 seed-level summaries, 309 pooled conditions, budget data and the table bindings. This ensemble contains 1,787,040 trials. `archive_checks.py` recounts the scan classes and reaggregates the archived trial counts, detection counts, coverage counts and first two error moments on every condition. Its results appear in the replay report. `SM-validation-record.txt` collects extended tabular results and model details from the earlier supplement. Archived bindings and condition keys retain the labels and classifications used to generate the original tables.

The ordinary replay uses the archived summaries for these large jobs. To regenerate the full symmetry scan or a fresh stream of raw trials for one statistical seed, use a new output directory in each command:

```text
python -B support/regenerate.py scan new-scan-output
python -B support/regenerate.py statistics new-seed-00 --seed 0
```

For seed 0, the statistics command draws 38,116 signed-current trials and 51,236 witness trials. It writes compressed raw trials and two summaries in `new-seed-00/records/`. Compare the `conditions` arrays in `a1_j_readout-summary.json` (145 rows) and `a1_w_protocol-summary.json` (164 rows) with the corresponding files in [support/statistics/seed-00/](support/statistics/seed-00/). To regenerate all twenty seeds, run the command separately with indices 0 through 19 and a different new destination for each.

### Sampling across processors

**Verified environment.** Python 3.12.13, NumPy 2.5.4 and SciPy 1.18.1 reproduced all 309 seed-0 condition summaries exactly on Windows 11 (AMD Ryzen 9 9950X) and Windows Server 2022 (Intel Xeon Platinum 8573C). Both libraries used the OpenBLAS `SkylakeX` kernel. The regeneration script sets the thread count to one.

A fixed seed and identical package versions can still give different samples. The CPU can affect which OpenBLAS kernel runs. Small changes in the computed probabilities can alter a multinomial draw and the random generator state used for later draws. On the same Ryzen system, the first signed-current condition (`C-MC`, `chiral+`, 708) gave 363 detections in 400 trials with `SkylakeX`, 366 with `Haswell` and 363 on returning to `SkylakeX`.

The default comparison requires exact counts and uses `math.isclose` with relative tolerance `1e-9` and absolute tolerance `2e-10` for continuous statistics. In a full `Haswell` run, 34 summaries matched exactly, another 226 passed within tolerance and 49 failed, including 8 with different counts. This comparison tests repeatability for a fixed seed. It does not establish whether the sampling distributions are equivalent.

The [full repository](https://github.com/ToelUl/quantum-undercurrents#regenerate-seed-0) includes a Windows probe and a checker under `tests/`. These tools are separate from the ZIP. Run the probe before regenerating on Windows and record the kernels if the check fails. The repository's `--exact` check requires equality of every field in all 309 condition summaries.

## Scope of the numerical checks

The `checks-replayed.json`, `probe.json` and other reference files listed above are used for numerical regression of the smaller models. This release supports the specified model, scan and measurement results. Numerical examples do not establish the general analytical propositions. The external-data archive has no assigned public identifier in this local release.

For the proposed finite-range interaction in SM S2 F, 11,669 counts are independent accepted relative-position outcomes in an ideal calibrated setting. The two-sided Hoeffding interval at 95% confidence then has half-width below half the signal. This count excludes calibration, auxiliary measurements, preparation failures and loss. The effective pair-lifetime estimate assumes exponential survival using scales taken from distinct experimental settings.

For the two-delay dark-state readout, the illustrative 0.210 cap bounds an additive systematic error in a difference of reported probabilities. Establishing this bound requires independent calibration that transfers to the target runs. The nominal and stressed gains and offsets describe the two simulated reference states under the corresponding error models. A gain-based current estimate requires a calibrated response over its stated range and allowances for offset, gain uncertainty and transfer error.

The method notes retain their original model versions. The citations in [source-note.md](source-note.md) refer to the external experiment. [SM-validation-record.txt](SM-validation-record.txt) preserves v0.23 excerpts. The archived tables and keys retain their original names. See [manifest-sha256.json](manifest-sha256.json) for the file digests.
