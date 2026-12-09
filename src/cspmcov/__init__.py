"""Posture check inventory shipped with the account rollout."""

from __future__ import annotations

import struct

_MAGIC = b"S20P"
_MIN_KEEP = 6


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    support = {}
    for item in samples:
        for raw in item["checks"]:
            code = int(raw)
            support[code] = support.get(code, 0) + 1
    span = max(support) + 1 if support else 0
    limit = span // 9
    if limit < _MIN_KEEP:
        limit = _MIN_KEEP
    ranked = sorted(support, key=lambda code: (-support[code], code))
    return {"keep": sorted(ranked[:limit])}


def score(model, queries):
    keep = set(model["keep"])
    out = []
    for query in queries:
        flag = 0.0
        for raw in query["checks"]:
            if int(raw) in keep:
                flag = 1.0
                break
        out.append(flag)
    return out


def serialize(model):
    keep = model["keep"]
    parts = [_MAGIC, struct.pack("<H", len(keep))]
    for code in keep:
        parts.append(struct.pack("<H", code))
    return b"".join(parts)


def deserialize(data):
    if len(data) < 6 or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    (count,) = struct.unpack("<H", data[4:6])
    if len(data) != 6 + count * 2:
        raise ValueError("bad payload length")
    if count == 0:
        return {"keep": []}
    return {"keep": list(struct.unpack("<" + "H" * count, data[6:]))}
