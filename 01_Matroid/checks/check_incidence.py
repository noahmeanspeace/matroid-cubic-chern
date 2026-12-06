"""Exact tests of the pair-defect identity. Python 3.10+, no dependencies."""
from itertools import combinations, product
from math import comb
from random import Random


def projective_plane(q):
    # For q prime, normalization picks exactly one representative per 1-space.
    reps = [v for v in product(range(q), repeat=3) if next((a for a in v if a), 0) == 1]
    return [frozenset(i for i, point in enumerate(reps)
                      if sum(a*b for a, b in zip(point, normal)) % q == 0)
            for normal in reps]


def check(points, planes):
    degrees = [len(points & line) for line in planes]
    l, p, incidences = len(points), len(planes), sum(degrees)
    assert p > 0
    # Count missing pairs by constructing the set of covered pairs.
    covered = set()
    for line in planes:
        pairs = set(combinations(sorted(points & line), 2))
        assert covered.isdisjoint(pairs)
        covered.update(pairs)
    missing = comb(l, 2) - len(covered)
    # Compare p^2 times both sides; every operation is integral.
    variance_times_p2 = sum((p*s-incidences)**2 for s in degrees)
    assert 2*p*p*missing + variance_times_p2 == p*p*(l*(l-1)+incidences)-p*incidences**2
    return missing, variance_times_p2


if __name__ == "__main__":
    rng = Random(20261126)
    for q in (2, 3):
        planes = projective_plane(q)
        n = len(planes)
        assert n == q*q+q+1
        for mask in range(1 << n):
            points = {i for i in range(n) if mask & (1 << i)}
            missing, scaled_variance = check(points, planes)
            assert missing == 0
            if q == 2 and len(points) == 3:
                assert scaled_variance == 24*7
        for _ in range(1000):
            points = {i for i in range(n) if rng.randrange(2)}
            subset = [line for line in planes if rng.randrange(2)] or planes[:1]
            check(points, subset)
        print(f"PG(2,{q}): all {1 << n} point subsets with every line; 1000 mixed subfamilies.")
    print("All exact defect-identity checks passed.")
