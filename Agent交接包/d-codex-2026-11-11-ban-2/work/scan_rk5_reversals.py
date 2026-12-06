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
from check_inequalities_and_rk5 import fast_chern_classes_via_ch
from derive_closed_forms import graphic_matroid, direct_sum_matroid
from explore_all_phenomena import is_building_set, bfs_building_sets

def rk5_chern_tuple(M: Matroid, bs):
    ring = ExactFYIntegrator(M, bs)
    c = fast_chern_classes_via_ch(ring)
    return {
        "c1^4": int(ring.integral(ring.pow_poly(c[1], 4))),
        "c1^2c2": int(ring.integral(ring.mul(ring.pow_poly(c[1], 2), c[2]))),
        "c2^2": int(ring.integral(ring.pow_poly(c[2], 2))),
        "c1c3": int(ring.integral(ring.mul(c[1], c[3]))),
        "c4": int(ring.integral(c[4])),
    }

def test_rk5_signs():
    # 1. Sample 80 building sets & edges on U_{5,5} and U_{5,6}
    for M in [uniform_matroid(5, 5), uniform_matroid(5, 6)]:
        vis, edges = bfs_building_sets(M, max_count=60)
        cache = {bs: rk5_chern_tuple(M, bs) for bs in vis}
        signs = {k: set() for k in ["c1^4", "c1^2c2", "c2^2", "c1c3", "c4"]}
        examples = {}
        for cur, F, nxt in edges:
            if nxt not in cache:
                continue
            v0, v1 = cache[cur], cache[nxt]
            for k in signs:
                dval = v1[k] - v0[k]
                sgn = 1 if dval > 0 else (-1 if dval < 0 else 0)
                signs[k].add(sgn)
                if (k, sgn) not in examples:
                    examples[(k, sgn)] = (sorted(F), M.rk(F), dval, v0[k], v1[k], len(cur))
        print(f"=== BFS sample {M.name} (|vis|={len(vis)}) ===")
        for k, sset in signs.items():
            print(f"  {k}: signs={sorted(sset)}")
            for s in sorted(sset):
                print(f"    sgn={s}: {examples[(k, s)]}")

    # 2. Targeted test on U_{5,6} for c1*c3, c1^4, c1^2*c2, c2^2 when blowing up F0={1,2} after k rank-3 flats {1,2,x}!
    M56 = uniform_matroid(5, 6)
    gmin = set(M56.minimal_building_set())
    F0 = frozenset({1, 2})
    # Note: to add {1,2,3} and {1,2,4} in U_{5,6}, their intersection is {1,2} != empty, so their join {1,2,3,4} MUST already be in B!!
    # AHA!! Look at that building set axiom: if {1,2,3} and {1,2,4} are in B, {1,2,3,4} must be in B, and any two of {1,2,3,4}, {1,2,3,5} have join E in B!
    # So let's first add ALL rank-4 flats containing F0 ({1,2,a,b}, there are C(4,2)=6 of them!), THEN we can freely add 0, 1, 2, 3, 4 rank-3 flats {1,2,x}!!
    r4_sup = [H for H in M56.flats if M56.rk(H) == 4 and F0 < H]
    r3_sup = [H for H in M56.flats if M56.rk(H) == 3 and F0 < H]
    cur_B = gmin | set(r4_sup)
    assert is_building_set(M56, cur_B)
    print("\n=== Targeted U_{5,6}: cur_B has all 6 rank-4 flats > {1,2}, then add m=0..4 rank-3 flats > {1,2}, then blow up {1,2}! ===")
    for m in range(len(r3_sup) + 1):
        assert is_building_set(M56, cur_B)
        nxt_B = cur_B | {F0}
        assert is_building_set(M56, nxt_B)
        v0 = rk5_chern_tuple(M56, cur_B)
        v1 = rk5_chern_tuple(M56, nxt_B)
        diffs = {k: v1[k] - v0[k] for k in v0}
        print(f"  m={m}: diffs when adding {{1,2}} = {diffs}")
        if m < len(r3_sup):
            cur_B = cur_B | {r3_sup[m]}

    # 3. Also test adding a rank-4 flat F (point in P^4, ell=4 => c2^2 delta = -4 < 0!!) vs adding rank-2 flat (c2^2 delta > 0!!)
    F_pt = frozenset({1, 2, 3, 4})
    B_pt = gmin | {F_pt}
    assert is_building_set(M56, B_pt)
    v0_min = rk5_chern_tuple(M56, gmin)
    v1_pt = rk5_chern_tuple(M56, B_pt)
    print(f"\n=== U_{{5,6}} G_min -> G_min U {{1,2,3,4}} (ell=4): diffs = {{k: v1_pt[k]-v0_min[k] for k in v0_min}} ===")
    print(" ", {k: v1_pt[k] - v0_min[k] for k in v0_min})

    B_line = gmin | {F0}
    v1_line = rk5_chern_tuple(M56, B_line)
    print(f"=== U_{{5,6}} G_min -> G_min U {{1,2}} (ell=2): diffs ===")
    print(" ", {k: v1_line[k] - v0_min[k] for k in v0_min})

if __name__ == "__main__":
    test_rk5_signs()
