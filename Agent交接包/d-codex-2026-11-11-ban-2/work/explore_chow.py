import sys
from pathlib import Path

_WORK_DIR = Path(__file__).resolve().parent
for _cand in (
    _WORK_DIR.parents[1] / "Topic_2_Matroid" / "baseline_code",
    _WORK_DIR.parent,
    _WORK_DIR.parent / "outputs",
    _WORK_DIR,
):
    if _cand.is_dir():
        sys.path.insert(0, str(_cand))
from matroid_chern_harness import Matroid, uniform_matroid, vamos_matroid, fano_matroid
from itertools import combinations
from fractions import Fraction

def is_G_nested(M: Matroid, G_set: set, S: list) -> bool:
    r"""Check if S (subset of G \ {E}) is G-nested.
    In FY04, E can also be included as comparable to everything, so we only check subsets of S \ {E}.
    Every >=2 pairwise incomparable elements in S must have join NOT in G_set.
    """
    S_nonE = [X for X in S if X != M.E]
    # Find antichains of size >= 2? Wait: in a lattice with building set G,
    # is pairwise incomparable join condition equivalent to checking pairs, or do we need >=2?
    # Let's check ALL antichains of size >= 2!
    n = len(S_nonE)
    # Build comparability graph
    incomp = [[False]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            if not (S_nonE[i] <= S_nonE[j] or S_nonE[j] <= S_nonE[i]):
                incomp[i][j] = incomp[j][i] = True
    # Enumerate cliques in incomp graph of size >= 2
    def check_cliques(start, clique):
        if len(clique) >= 2:
            union_set = set()
            for idx in clique:
                union_set |= S_nonE[idx]
            join_flat = M.closure(union_set)
            if join_flat in G_set:
                return False
        for nxt in range(start, n):
            if all(incomp[nxt][c] for c in clique):
                if not check_cliques(nxt + 1, clique + [nxt]):
                    return False
        return True
    return check_cliques(0, [])

def test_basic():
    for M in [uniform_matroid(3, 5), fano_matroid(), uniform_matroid(4, 6), vamos_matroid()]:
        for name, G in [("G_min", M.minimal_building_set()), ("G_max", M.maximal_building_set())]:
            G_set = set(G)
            # Count nested sets of each size
            proper_G = [F for F in G if F != M.E]
            nested_by_k = {0: [()]}
            for k in range(1, M.rank_val):
                cur = []
                for prev in nested_by_k[k-1]:
                    start_idx = proper_G.index(prev[-1]) + 1 if prev else 0
                    for idx in range(start_idx, len(proper_G)):
                        cand = prev + (proper_G[idx],)
                        if is_G_nested(M, G_set, cand):
                            cur.append(cand)
                nested_by_k[k] = cur
            counts = {k: len(v) for k, v in nested_by_k.items()}
            print(f"{M.name} [{name}]: |G|={len(G)}, nested counts={counts}")

if __name__ == "__main__":
    test_basic()
