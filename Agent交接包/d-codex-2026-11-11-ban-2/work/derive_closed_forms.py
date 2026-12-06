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
from explore_all_phenomena import bfs_building_sets
from itertools import combinations

def graphic_matroid(name: str, n_verts: int, edges: list) -> Matroid:
    m = len(edges)
    E = list(range(1, m + 1))
    def get_rk(comb_edges):
        parent = list(range(n_verts))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        r = 0
        for e_idx in comb_edges:
            u, v = edges[e_idx - 1]
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
                r += 1
        return r
    r_tot = get_rk(E)
    bases = [c for c in combinations(E, r_tot) if get_rk(c) == r_tot]
    return Matroid(name, E, bases)

def direct_sum_matroid(M1: Matroid, M2: Matroid, name: str = None) -> Matroid:
    n1 = max(M1.E)
    map2 = {e: e + n1 for e in M2.E}
    E = list(M1.E) + [map2[e] for e in M2.E]
    bases = [set(b1) | {map2[e] for e in b2} for b1 in M1.bases for b2 in M2.bases]
    return Matroid(name or f"{M1.name}_oplus_{M2.name}", E, bases)

def ag32_matroid() -> Matroid:
    pts = [(i >> 2 & 1, i >> 1 & 1, i & 1) for i in range(8)]
    E = list(range(1, 9))
    bases = []
    for comb4 in combinations(E, 4):
        xor = [0, 0, 0]
        for idx in comb4:
            v = pts[idx - 1]
            xor[0] ^= v[0]; xor[1] ^= v[1]; xor[2] ^= v[2]
        if xor != [0, 0, 0]:
            bases.append(comb4)
    return Matroid("AG(3,2) (rk=4, n=8)", E, bases)

def inspect_rk4_intersections(M: Matroid, G):
    ring = ExactFYIntegrator(M, G)
    G2 = [F for F in G if M.rk(F) == 2]
    G3 = [F for F in G if M.rk(F) == 3]
    a = ring.alpha()

    for i, L1 in enumerate(G2):
        for j, L2 in enumerate(G2):
            val = int(ring.integral(ring.mul(a, ring.mul(ring.gen_x(L1), ring.gen_x(L2)))))
            exp = -1 if i == j else 0
            assert val == exp, f"alpha x_L1 x_L2 mismatch: {val} vs {exp}"

    for P1 in G3:
        for P2 in G3:
            if P1 != P2:
                assert ring.mul(ring.gen_x(P1), ring.gen_x(P2)) == {}, "x_P1 x_P2 != 0!"
        val = int(ring.integral(ring.pow_poly(ring.gen_x(P1), 3)))
        assert val == 1, f"x_P^3 = {val} != 1"

    for L in G2:
        for P in G3:
            v_lp2 = int(ring.integral(ring.mul(ring.gen_x(L), ring.pow_poly(ring.gen_x(P), 2))))
            assert v_lp2 == 0, f"Whoa! x_L * x_P^2 = {v_lp2} for L={L}, P={P}"

    for L1 in G2:
        for L2 in G2:
            for P in G3:
                v = int(ring.integral(ring.mul(ring.gen_x(L1), ring.mul(ring.gen_x(L2), ring.gen_x(P)))))
                exp = -1 if (L1 == L2 and L1 < P) else 0
                assert v == exp, f"x_L1 x_L2 x_P = {v} vs {exp}"

    for i, L1 in enumerate(G2):
        for j, L2 in enumerate(G2):
            if i < j:
                prod_12 = ring.mul(ring.gen_x(L1), ring.gen_x(L2))
                assert prod_12 == {}, f"WAIT! x_L1 * x_L2 != 0 for {L1}, {L2}: {prod_12}"

    xL3_vals = []
    for L in G2:
        val = int(ring.integral(ring.pow_poly(ring.gen_x(L), 3)))
        sup_P = sum(1 for P in G3 if L < P)
        assert val == sup_P - 2, f"x_L^3 = {val} != sup_P - 2 ({sup_P - 2})"
        xL3_vals.append((L, sup_P, val))
    return xL3_vals

if __name__ == "__main__":
    K5_edges = [(i, j) for i in range(5) for j in range(i+1, 5)]
    M_K5 = graphic_matroid("M(K_5) (graphic, rk=4)", 5, K5_edges)
    M_F7_plus = direct_sum_matroid(fano_matroid(), uniform_matroid(1, 1), "F_7 (+) U_{1,1} (rk=4)")
    M_AG32 = ag32_matroid()
    for M in [uniform_matroid(4, 5), uniform_matroid(4, 6), M_K5, M_F7_plus, M_AG32, vamos_matroid()]:
        vis, _ = bfs_building_sets(M, max_count=10)
        for bs in list(vis):
            inspect_rk4_intersections(M, bs)
        for name, bs in [("G_min", M.minimal_building_set()), ("G_max", M.maximal_building_set())]:
            vals = inspect_rk4_intersections(M, bs)
            sample = [(sup_P, val) for _, sup_P, val in vals]
            print(f"{M.name} [{name}]: ALL INTERSECTION LAWS VERIFIED! (deg_G3(L), int x_L^3) = {sorted(set(sample))}")
