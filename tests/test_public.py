"""Public acceptance tests for sec20-cloud-posture-coverage."""

from __future__ import annotations

import random
from cspmcov import deserialize, fit, score, serialize  # noqa: E402

QUALITY_MIN = 0.82
SIZE_MAX = 80


def make_workload(seed, count=320, probes=240, catalog=480, hot_div=28,
                  shared=40, pos_rate=0.45, contamination=0.01, shuffle=False):
    rng = random.Random(seed)
    order = list(range(catalog))
    rng.shuffle(order)
    hot_n = catalog // hot_div
    if hot_n < 4:
        hot_n = 4
    hot = order[:hot_n]
    shared_ids = order[hot_n:hot_n + shared]
    rest = order[hot_n + shared:]

    def draw(positive, leak):
        feats = set()
        if positive:
            feats.add(rng.choice(hot))
            if rng.random() < 0.35:
                feats.add(rng.choice(shared_ids))
        else:
            feats.update(rng.sample(shared_ids, rng.randint(1, 2)))
            if leak and rng.random() < contamination:
                feats.add(rng.choice(hot))
        if rest and rng.random() < 0.02:
            feats.add(rng.choice(rest))
        return sorted(feats)

    samples = []
    for _ in range(count):
        positive = rng.random() < pos_rate
        samples.append({"checks": draw(positive, True), "y": 1 if positive else 0})
    queries = []
    truth = []
    for _ in range(probes):
        positive = rng.random() < pos_rate
        queries.append({"checks": draw(positive, False), "family": rng.randrange(4)})
        truth.append(1 if positive else 0)
    if shuffle:
        rng.shuffle(samples)
        order_idx = list(range(probes))
        rng.shuffle(order_idx)
        queries = [queries[i] for i in order_idx]
        truth = [truth[i] for i in order_idx]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth, families=None):
    if families is None:
        families = [0] * len(truth)
    buckets = {}
    for pred, actual, family in zip(preds, truth, families):
        if int(actual) != 1:
            continue
        cell = buckets.setdefault(family, [0, 0])
        cell[1] += 1
        if int(pred) == 1:
            cell[0] += 1
    if not buckets:
        return 0.0
    recall = sum(cell[0] / float(cell[1]) for cell in buckets.values()) / len(buckets)
    misses = 0
    negatives = 0
    for pred, actual in zip(preds, truth):
        if int(actual) != 1:
            negatives += 1
            if int(pred) == 1:
                misses += 1
    rate = misses / float(negatives) if negatives else 0.0
    return max(0.0, min(1.0, recall - 0.4 * rate))


def check_output(preds, queries):
    assert len(preds) == len(queries)
    for pred in preds:
        assert 0.0 <= float(pred) <= 1.0


def measure(seed, **options):
    workload = make_workload(seed, **options)
    model = fit(workload["samples"])
    payload = serialize(model)
    restored = deserialize(payload)
    preds = score(restored, workload["queries"])
    check_output(preds, workload["queries"])
    families = [item.get("family", 0) for item in workload["queries"]]
    quality = quality_of(preds, workload["truth"], families)
    return quality, len(payload), payload, restored, workload


def assert_balanced(seed, **options):
    quality, size, _, _, _ = measure(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %s" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %s above %s" % (size, SIZE_MAX)


def test_small_scale_correctness():
    assert_balanced(seed=392115, count=340, probes=260, catalog=480)


def test_repeatable_output():
    first = measure(seed=392165, count=380, probes=240, catalog=520)
    second = measure(seed=392165, count=380, probes=240, catalog=520)
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]
    assert_balanced(seed=392166, count=380, probes=240, catalog=520)


def test_boundary_sample_count():
    assert_balanced(seed=392117, count=260, probes=220, catalog=560)


def test_tradeoff_under_load():
    assert_balanced(seed=392118, count=640, probes=320, catalog=600)


def test_roundtrip_preserves_scores():
    workload = make_workload(seed=392119, count=360, probes=260, catalog=500)
    model = fit(workload["samples"])
    payload = serialize(model)
    first = score(deserialize(payload), workload["queries"])
    second = score(deserialize(payload), workload["queries"])
    assert first == second
    check_output(first, workload["queries"])
    families = [item.get("family", 0) for item in workload["queries"]]
    quality = quality_of(first, workload["truth"], families)
    assert quality >= QUALITY_MIN
    assert len(payload) <= SIZE_MAX
