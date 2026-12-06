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
from test_fy_integrator import ExactFYIntegrator
from itertools import combinations
from fractions import Fraction

def is_building_set(M: Matroid, G_cand: set) -> bool:
    if M.E not in G_cand:
        return False
    for F in M.flats:
        if not F:
            continue
        sub_G = [H for H in G_cand if H <= F]
        max_G = [H for H in sub_G if not any(H < K for K in sub_G)]
        if sum(len(H) for H in max_G) != len(F):
            return False
        if sum(M.rk(H) for H in max_G) != M.rk(F):
            return False
    return True

def bfs_building_sets(M: Matroid, max_count=300):
    g_min = frozenset(M.minimal_building_set())
    g_max = frozenset(M.maximal_building_set())
    visited = {g_min}
    queue = [g_min]
    edges = []
    while queue and len(visited) < max_count:
        cur = queue.pop(0)
        rem = sorted(g_max - cur, key=lambda f: (-M.rk(f), tuple(sorted(f))))
        for F in rem:
            nxt = cur | {F}
            if nxt in visited:
                edges.append((cur, F, nxt))
                continue
            if is_building_set(M, nxt):
                visited.add(nxt)
                queue.append(nxt)
                edges.append((cur, F, nxt))
                if len(visited) >= max_count:
                    break
    return visited, edges

def chern_numbers(M: Matroid, G):
    ring = ExactFYIntegrator(M, G)
    cT = ring.total_chern_tangent()
    a = ring.alpha()
    d = ring.d
    c1 = ring.chern_part(cT, 1)
    c2 = ring.chern_part(cT, 2)
    c3 = ring.chern_part(cT, 3)
    adm3 = ring.pow_poly(a, d - 3) if d >= 3 else ring.zero()
    res = {
        "c1^3_a": int(ring.integral(ring.mul(ring.pow_poly(c1, 3), adm3))),
        "c1c2_a": int(ring.integral(ring.mul(ring.mul(c1, c2), adm3))),
        "c3_a": int(ring.integral(ring.mul(c3, adm3))),
    }
    if d == 4:
        c4 = ring.chern_part(cT, 4)
        res.update({
            "c1^4": int(ring.integral(ring.pow_poly(c1, 4))),
            "c1^2c2": int(ring.integral(ring.mul(ring.pow_poly(c1, 2), c2))),
            "c2^2": int(ring.integral(ring.pow_poly(c2, 2))),
            "c1c3": int(ring.integral(ring.mul(c1, c3))),
            "c4": int(ring.integral(c4)),
        })
    return res

if __name__ == "__main__":
    # 1. Exhaustive on U_{4,4} (Boolean B_4: only 10 optional flats!)
    M44 = uniform_matroid(4, 4)
    vis44, ed44 = bfs_building_sets(M44, max_count=5000)
    print(f"U_{{4,4}} total building sets = {len(vis44)}")
    cache = {bs: chern_numbers(M44, bs) for bs in vis44}
    deltas44 = set()
    for cur, F, nxt in ed44:
        if nxt not in cache:
            continue
        sub_B = [H for H in cur if H <= F]
        fac_B = [H for H in sub_B if not any(H < K for K in sub_B)]
        dc13 = cache[nxt]["c1^3_a"] - cache[cur]["c1^3_a"]
        dc1c2 = cache[nxt]["c1c2_a"] - cache[cur]["c1c2_a"]
        dc3 = cache[nxt]["c3_a"] - cache[cur]["c3_a"]
        deltas44.add((M44.rk(F), len(fac_B), dc13, dc1c2, dc3))
    print("U_{4,4} one-step (rk(F), ell, d(c1^3), d(c1c2), d(c3)):")
    for r in sorted(deltas44):
        print(" ", r)

    # 2. Check sign reversal of d(c1^3) on U_{4,6}, U_{4,7}, Vamos V_8!
    for M in [uniform_matroid(4, 5), uniform_matroid(4, 6), uniform_matroid(4, 7), vamos_matroid()]:
        # Specifically test blowing up a rank-2 flat F AFTER blowing up several rank-3 flats containing F!
        g_min = set(M.minimal_building_set())
        # Pick a reducible rank-2 flat F (not in G_min)
        r2_opt = [F for F in M.flats if M.rk(F) == 2 and F not in g_min]
        if not r2_opt:
            continue
        F0 = r2_opt[0]
        # Find rank-3 flats H > F0 that are NOT in G_min (or already in G_min!)
        r3_sup = [H for H in M.flats if M.rk(H) == 3 and F0 < H]
        in_gmin = [H for H in r3_sup if H in g_min]
        opt_r3 = [H for H in r3_sup if H not in g_min]
        print(f"\n=== {M.name}: F0={sorted(F0)}, r3_sup in G_min={len(in_gmin)}, opt_r3={len(opt_r3)} ===")
        cur_B = set(g_min)
        for k in range(len(opt_r3) + 1):
            # Test cur_B -> cur_B U {F0}
            assert is_building_set(M, cur_B)
            nxt_B = cur_B | {F0}
            assert is_building_set(M, nxt_B)
            v0 = chern_numbers(M, cur_B)
            v1 = chern_numbers(M, nxt_B)
            total_r3_in_B = sum(1 for H in r3_sup if H in cur_B)
            print(f"  #r3_sup(F0) in B = {total_r3_in_B}: c1^3 {v0['c1^3_a']} -> {v1['c1^3_a']} (delta = {v1['c1^3_a'] - v0['c1^3_a']}), c3 {v0['c3_a']} -> {v1['c3_a']} (delta = {v1['c3_a'] - v0['c3_a']})")
            if k < len(opt_r3):
                cur_B.add(opt_r3[k])
