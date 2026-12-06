import sys, time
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
from matroid_chern_harness import Matroid, uniform_matroid
from test_fy_integrator import ExactFYIntegrator
from check_inequalities_and_rk5 import fast_chern_classes_via_ch
from itertools import combinations

def pg32_matroid() -> Matroid:
    """Binary projective 3-space PG(3, 2) on 15 nonzero vectors of GF(2)^4 (rk=4)."""
    pts = [
        ((i >> 3) & 1, (i >> 2) & 1, (i >> 1) & 1, i & 1)
        for i in range(1, 16)
    ]
    E = list(range(1, 16))
    # 4 vectors in GF(2)^4 are linearly independent iff no nonempty subset XORs to 0
    bases = []
    for c4 in combinations(E, 4):
        vs = [pts[idx - 1] for idx in c4]
        ok = True
        # Since no single vector is 0 and no two are equal, only need to check triples and the 4-tuple!
        for r in (3, 4):
            for sub in combinations(vs, r):
                x = [0, 0, 0, 0]
                for v in sub:
                    x[0] ^= v[0]; x[1] ^= v[1]; x[2] ^= v[2]; x[3] ^= v[3]
                if x == [0, 0, 0, 0]:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            bases.append(c4)
    return Matroid("PG(3,2) (rk=4, n=15)", E, bases)

t0 = time.time()
M_pg = pg32_matroid()
g_min_pg = M_pg.minimal_building_set()
g_max_pg = M_pg.maximal_building_set()
assert g_min_pg == g_max_pg, "PG(3,2) must have G_min == G_max!"
ring_pg = ExactFYIntegrator(M_pg, g_min_pg)
c_pg = fast_chern_classes_via_ch(ring_pg)
ic13 = int(ring_pg.integral(ring_pg.pow_poly(c_pg[1], 3)))
ic1c2 = int(ring_pg.integral(ring_pg.mul(c_pg[1], c_pg[2])))
ic3 = int(ring_pg.integral(c_pg[3]))
G2 = [F for F in g_min_pg if M_pg.rk(F) == 2]
G3 = [F for F in g_min_pg if M_pg.rk(F) == 3]
i23 = sum(1 for L in G2 for P in G3 if L < P)
print(f"PG(3,2) in {time.time()-t0:.2f}s: n2={len(G2)}, n3={len(G3)}, I23={i23}, c1^3={ic13}, c1c2={ic1c2}, c3={ic3}")
assert ic13 == 14 and ic1c2 == 24 and ic3 == 104
assert i23 * (i23 - len(G2)) == len(G2) * len(G3) * (len(G3) - 1)
print("PG(3,2) Reiman-Chern extremal equality EXACT MATCH!")
