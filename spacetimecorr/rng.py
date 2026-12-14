"""
Reproducible random-number streams by name.

Defines :class:`RNGManager`, the entry point used across the package to
obtain ``numpy.random.Generator`` instances. Each consumer (events,
flare, exposure, ...) requests a generator by name and gets a stream
derived from ``(master_seed, name)``.

- The same ``(seed, name)`` always yields the same stream, whatever the
  order in which names are first requested, so a run is fully
  determined by the master seed.
- The name enters as a 32-bit hash. Different names give independent
  streams unless their hashes coincide, which then gives identical
  streams: among n names about n^2 / 2^33 pairs coincide, ~1 at 1e5
  names. For one stream per item over many items, use
  ``SeedSequence(seed, spawn_key=(k,))`` directly.
- A stream is stateful: ``get(name)`` returns the same generator every
  time, so consumers sharing a name share its draws.
"""

import numpy as np
import hashlib

class RNGManager:
    """Named, reproducible random-number streams; see the module docstring."""

    def __init__(self, seed: int = 42):
        """
        Parameters
        ----------
        seed : int, optional
            Master seed used to derive every named child stream. The same
            ``(seed, name)`` pair always yields the same stream.
        """
        if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
            raise TypeError("Seed must be an integer.")
        self._seed = int(seed)
        self._rngs: dict[str, np.random.Generator] = {}

    def get(self, name: str) -> np.random.Generator:
        """
        Return the generator of ``name``, creating it on first use; later
        calls return the same instance.

        Parameters
        ----------
        name : str
            Logical name of the stream (e.g. ``"events"``, ``"flare"``).

        Returns
        -------
        numpy.random.Generator
            Cached generator for the requested name.
        """
        if name not in self._rngs:
            # Turn the name into a stable uint32 using a hash
            digest = hashlib.blake2b(name.encode("utf-8"), digest_size=4).digest()
            key = int.from_bytes(digest, "little")

            child_ss = np.random.SeedSequence(self._seed, spawn_key=(key,))
            self._rngs[name] = np.random.default_rng(child_ss)

        return self._rngs[name]

    def names(self) -> tuple[str, ...]:
        """Return the tuple of stream names that have been instantiated so far."""
        return tuple(self._rngs.keys())