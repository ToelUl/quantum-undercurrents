"""Model the direct decoded readout of Eq. (18) using native gates (Sec. III B and SM
S2 C). Leakage contributes zero to the unconditional score. The final joint
detector is ideal.
"""

from dataclasses import replace
import json
import numpy as np
import circuit


def run():
    """Apply the decoder and Y-basis rotation to the two unflipped preparations.

    Returns:
        Gate timings and ideal or noisy signed detector scores for both branches.
    """
    basis = np.eye(3, dtype=complex)
    basis[:2, :2] = np.array([[1, 1j], [1, -1j]]) / np.sqrt(2)
    y_sm = np.array([[0, 1j, 0], [-1j, 0, 0], [0, 0, 0]])
    assert np.allclose(basis.conj().T @ np.diag([1, -1, 0]) @ basis, y_sm)
    decoder = circuit.shift(-1) + circuit.local_gates(basis, 0)
    score_diagonal = np.kron([1, -1, 0, 0], [1, 0, 0, 0])
    model = circuit.Model()
    modeled = []
    for name, settings in [
        ("nominal gates", model),
        ("doubled decoherence", replace(model, time_scale=2)),
    ]:
        scores = []
        for sign in [1, -1]:
            prepared = circuit.prepare_noisy(sign, settings)
            state = circuit.apply_gates(prepared, decoder, settings)
            mean = float(score_diagonal @ np.diag(state).real)
            scores.append(mean)
        modeled.append(dict(gate_model=name, score_on_plus_minus=scores))
    ideal_score = np.kron(np.diag([1, -1, 0]), np.diag([1, 0, 0]))
    ideal = []
    for sign in (1, -1):
        gates = circuit.prep(sign) + decoder
        state = circuit.matrix(gates)[:, 0]
        mean = float(np.vdot(state, ideal_score @ state).real)
        assert abs(mean + sign * 3 / np.sqrt(14)) < 1e-12
        ideal.append(mean)
    return dict(
        readout=circuit.timings(decoder),
        with_preparation=circuit.timings(circuit.prep(1) + decoder),
        ideal_score_on_plus_minus=ideal,
        prediction_for_perfect_final_detector=modeled,
        final_effect="joint ideal Z01 score on A times B=0; all trials included; leakage score 0",
        calibration="joint readout errors and setting drift not modeled; these means are not sign certificates",
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
