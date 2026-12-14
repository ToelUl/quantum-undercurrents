"""Manage random streams for the SM S2 I ensemble. Conditioned mode derives
independent streams by script, sampling role and condition. A digest covers every
multinomial input; the saved examples contain at most 64 inputs per condition.
"""

import atexit
import hashlib
import json
import os
from pathlib import Path
import numpy as np


class StreamBook:
    """Track independent systematic and shot-noise streams for a measurement script."""

    def __init__(self, name, seed, mode=None, output=None):
        """Initialize the script's seeded streams and provenance destination.

        Args:
            name: Stable script name used in stream keys.
            seed: Integer base seed prior to condition or ensemble indexing.
            mode: Optional conditioned or legacy stream policy.
            output: Optional directory for JSON and probability fixtures.
        """
        self.name = name
        self.original_seed = int(seed)
        index = os.environ.get("LINEA_COMPLETION_SEED_INDEX")
        self.seed = (
            int(seed)
            if index is None
            else int(
                np.random.SeedSequence([int(seed), int(index) + 1, 20261108]).generate_state(
                    1, dtype=np.uint64
                )[0]
            )
        )
        self.mode = mode or os.environ.get("LINEA_RNG_MODE", "conditioned")
        if self.mode not in {"conditioned", "legacy"}:
            raise ValueError("Invalid LINEA_RNG_MODE")
        self.output = (
            Path(output)
            if output
            else Path(os.environ.get("LINEA_PROVENANCE_DIR", "out/reproducibility"))
        )
        self.context = ("initial",)
        self.streams = {}
        self.seeds = {}
        self.calls = {}
        self.legacy = np.random.default_rng(seed)
        self.fixtures = {}
        self.fixture_meta = []
        self.fixture_counts = {}
        self.probability_chain = hashlib.sha256()
        self.multinomial_calls = 0
        atexit.register(self.save)

    def set_context(self, *labels):
        """Assign subsequent draws to a reproducible experimental condition.

        Args:
            *labels: Ordered JSON-serializable condition labels.
        """
        self.context = tuple(labels)

    def _key(self, role):
        """Serialize a stable condition key used to derive a stream.

        Args:
            role: Sampling role, such as shots-multinomial.

        Returns:
            Compact JSON key containing the script, role and condition labels.
        """
        return json.dumps(
            [self.name, role, list(self.context)], ensure_ascii=True, separators=(",", ":")
        )

    def _generator(self, role):
        """Select the condition-specific stream and count its use.

        Args:
            role: Sampling role distinguishing systematic from shot noise.

        Returns:
            NumPy Generator for the current condition or the shared legacy stream.
        """
        key = self._key(role)
        self.calls[key] = self.calls.get(key, 0) + 1
        if self.mode == "legacy":
            return self.legacy
        if key not in self.streams:
            words = (
                np.frombuffer(hashlib.sha256(key.encode()).digest(), dtype="<u4")
                .astype(np.uint32)
                .tolist()
            )
            entropy = [self.seed, *words]
            self.seeds[key] = entropy
            self.streams[key] = np.random.default_rng(np.random.SeedSequence(entropy))
        return self.streams[key]

    def normal(self, *args, **kwargs):
        """Sample Gaussian systematic errors from the current condition.

        Args:
            *args: Positional arguments to Generator.normal (loc, scale, size).
            **kwargs: Keyword arguments to Generator.normal.

        Returns:
            Scalar or array of Gaussian draws.
        """
        return self._generator("systematic-normal").normal(*args, **kwargs)

    def multinomial(self, n, pvals, size=None):
        """Draw shot counts and record the normalized input probability vector.

        Args:
            n: Shots per sample.
            pvals: One-dimensional nonnegative normalized probabilities in detector order.
            size: Optional output batch shape.

        Returns:
            Category counts with final axis in the supplied order.
        """
        p = np.asarray(pvals, dtype=np.float64)
        if p.ndim != 1 or not np.isfinite(p).all() or np.any(p < 0) or abs(p.sum() - 1) > 1e-12:
            raise ValueError("Multinomial fixture must be finite, nonnegative and normalized")
        key = self._key("shots-multinomial")
        count = self.fixture_counts.get(key, 0)
        header = json.dumps([key, int(n), size], separators=(",", ":")).encode()
        self.probability_chain.update(
            len(header).to_bytes(8, "little") + header + p.astype("<f8", copy=False).tobytes()
        )
        if count < 64:
            name = f"p{len(self.fixtures):06d}"
            self.fixtures[name] = p.copy()
            self.fixture_meta.append(
                {
                    "array": name,
                    "condition": key,
                    "condition_call": count,
                    "n": int(n),
                    "size": size,
                    "sum": float(p.sum()),
                }
            )
        self.fixture_counts[key] = count + 1
        self.multinomial_calls += 1
        return self._generator("shots-multinomial").multinomial(n, p, size=size)

    def save(self):
        """Write stream provenance, final states and representative probability vectors."""
        self.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.output / f"{self.name}-probabilities.npz", **self.fixtures)
        data = {
            "schema": "lineA-rng-record/1.0.0",
            "script": self.name,
            "mode": self.mode,
            "master_seed": self.seed,
            "seed_derivation": "SHA256(name, role, condition), uint32 little-endian + master seed",
            "condition_stream_seeds": self.seeds,
            "call_counts": self.calls,
            "final_states": {"legacy": self.legacy.bit_generator.state}
            if self.mode == "legacy"
            else {key: rng.bit_generator.state for key, rng in self.streams.items()},
            "probability_policy": "First 64 normalized probability inputs per condition retained; SHA256 chain covers all calls. No clipping or category permutation.",
            "probability_input_chain_sha256": self.probability_chain.hexdigest(),
            "multinomial_calls": self.multinomial_calls,
            "fixtures": self.fixture_meta,
        }
        (self.output / f"{self.name}-rng.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )
