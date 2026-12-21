"""Deterministic cross-process seed derivation utilities."""

import hashlib


def derive_seed(*parts) -> int:
    """Derive a stable 31-bit non-negative integer seed from arbitrary parts.

    Unlike Python's built-in ``hash()`` (which is randomized per process via
    ``PYTHONHASHSEED``), this uses SHA-256 so seeds are identical across
    processes, hosts, and runs.
    """
    payload = "\x1f".join(map(str, parts)).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
