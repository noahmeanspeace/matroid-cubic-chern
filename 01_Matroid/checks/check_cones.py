"""Independent minor and basis-exchange check for the projective cone family.

Run with Python 3.10+. Work over F_q(t) for q=2,3. The height row
is (1,t,t^2,...). Every minor is linear in that row, so its monomials
have distinct exponents. Only arithmetic in the prime field is needed.
"""
from functools import lru_cache
from itertools import combinations, permutations, product


def cone_counts(q, doubled):
    points = [v for v in product(range(q), repeat=3)
              if next((x for x in v if x), 0) == 1]
    columns = [(0, 0, 0), *points, *points[:doubled]]
    ground = tuple(range(len(columns)))

    @lru_cache(None)
    def minor(rows, cols):
        value = 0
        for perm in permutations(range(len(cols))):
            inversions = sum(a > b for a, b in combinations(perm, 2))
            term = (-1) ** inversions
            for row, index in zip(rows, perm):
                term *= columns[cols[index]][row]
            value += term
        return value % q

    @lru_cache(None)
    def independent(cols):
        k = len(cols)
        if any(minor(rows, cols) for rows in combinations(range(3), k)):
            return True
        # A nonzero coefficient of any distinct height monomial suffices.
        return any(minor(rows, cols[:j] + cols[j + 1:])
                   for rows in combinations(range(3), k - 1)
                   for j in range(k))

    def connected_flats(rank):
        visited = set()
        result = []
        for basis in combinations(ground, rank):
            if not independent(basis):
                continue
            base = set(basis)
            flat = frozenset(x for x in ground if x in base or
                             not independent(tuple(sorted((*basis, x)))))
            if flat in visited:
                continue
            visited.add(flat)
            # The components of the fundamental circuit graph are exactly
            # the components of the restriction to the flat.
            neighbors = {v: set() for v in flat}
            for x in flat - base:
                for v in basis:
                    if independent(tuple(sorted((base - {v}) | {x}))):
                        neighbors[v].add(x)
                        neighbors[x].add(v)
            reached = set()
            todo = [basis[0]]
            while todo:
                v = todo.pop()
                if v not in reached:
                    reached.add(v)
                    todo.extend(neighbors[v] - reached)
            if reached == flat:
                result.append(flat)
        return result

    lines, planes = connected_flats(2), connected_flats(3)
    return len(lines), len(planes), sum(L < P for L in lines for P in planes)


if __name__ == "__main__":
    for prime in (2, 3):
        n = prime * prime + prime + 1
        for m in range(n + 1):
            actual = cone_counts(prime, m)
            expected = (m, n, m * (prime + 1))
            assert actual == expected, (prime, m, actual, expected)
            print(f"q={prime} m={m:2d} verified (l,p,I)={actual}")
    print("All 22 independent cone checks passed.")
