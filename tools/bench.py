"""Local benchmark: prints the quality score and payload size for one scale.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from cspmcov import deserialize, fit, score, serialize  # noqa: E402

SCALES = {
    'large': {'seed': 7, 'count': 700, 'probes': 300, 'catalog': 640},
    'small': {'seed': 7, 'count': 200, 'probes': 160, 'catalog': 84},
}


def _workload():
    path = _ROOT / "tests" / "test_public.py"
    spec = importlib.util.spec_from_file_location("_bench_workload", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(scale):
    options = dict(SCALES[scale])
    workload = _workload()
    data = workload.make_workload(**options)
    model = fit(data["samples"])
    payload = serialize(model)
    restored = deserialize(payload)
    preds = score(restored, data["queries"])
    families = [item.get("family", 0) for item in data["queries"]]
    quality = workload.quality_of(preds, data["truth"], families)
    size = len(payload)
    print("scale=%s samples=%d queries=%d" % (scale, options["count"], options["probes"]))
    print("quality=%.4f min=0.82 %s" % (
        quality, "ok" if quality >= 0.82 else "FAIL"))
    print("size=%d max=80 %s" % (
        size, "ok" if size <= 80 else "FAIL"))
    ok = quality >= 0.82 and size <= 80
    print("verdict=%s" % ("PASS" if ok else "FAIL"))
    return ok


def main():
    parser = argparse.ArgumentParser(description="print quality and payload size")
    parser.add_argument("--scale", choices=sorted(SCALES), default="small")
    args = parser.parse_args()
    run(args.scale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
