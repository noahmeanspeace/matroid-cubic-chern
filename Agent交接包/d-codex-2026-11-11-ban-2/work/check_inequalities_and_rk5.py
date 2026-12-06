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
from matroid_chern_harness import Matroid, uniform_matroid, vamos_matroid, fano_matroid
from test_fy_integrator import ExactFYIntegrator
from derive_closed_forms import graphic_matroid, direct_sum_matroid, ag32_matroid
from explore_all_phenomena import bfs_building_sets
from fractions import Fraction
from math import comb, factorial

def fast_chern_classes_via_ch(ring: ExactFYIntegrator) -> dict:
    """
    Compute c_1, ..., c_d of T_{M, G} via Definition 3.2 (K-theory line bundle sum -> Chern character -> Newton identities)!
    Exact Fraction arithmetic, O(|G|) ring powers instead of O(|G|) full ring multiplications!
    """
    d = ring.d
    a = ring.alpha()

    def exp_trunc(u: dict) -> list:
        # Return [u^0/0!, u^1/1!, ..., u^d/d!]
        pows = [ring.one()]
        cur = ring.one()
        for k in range(1, d + 1):
            cur = ring.mul(cur, u)
            pows.append({m: v / k for m, v in cur.items()})
            cur = pows[-1]
        return pows

    ch = [ring.zero() for _ in range(d + 1)]
    # r * exp(alpha) - 1
    ea = exp_trunc(a)
    for k in range(1, d + 1):
        ch[k] = ring.add(ch[k], ea[k], Fraction(ring.r))

    for iF, F in enumerate(ring.G):
        if iF == ring.e_idx:
            continue
        rkF = ring.rk_idx[iF]
        if rkF == 1:
            # theta_F = 0 => exp(x_F) - 1 + 1*(1 - exp(x_F)) == 0 identically!
            continue
        xF = ring.gen_x(F)
        theta = dict(a)
        theta = ring.add(theta, xF, Fraction(-1))
        for idxH in ring.strict_sup[iF]:
            if idxH != ring.e_idx:
                theta = ring.add(theta, ring.gen_x(ring.G[idxH]), Fraction(-1))
        ex = exp_trunc(xF)
        eth = exp_trunc(theta)
        ethx = exp_trunc(ring.add(theta, xF))
        for k in range(1, d + 1):
            # + ex[k] + rkF * (eth[k] - ethx[k])
            ch[k] = ring.add(ch[k], ex[k])
            ch[k] = ring.add(ch[k], eth[k], Fraction(rkF))
            ch[k] = ring.add(ch[k], ethx[k], Fraction(-rkF))

    # Power sums p_k = k! * ch_k
    p = {k: {m: v * factorial(k) for m, v in ch[k].items()} for k in range(1, d + 1)}
    # Newton's identities: k * c_k = sum_{j=1}^k (-1)^{j-1} c_{k-j} p_j
    c = {0: ring.one()}
    for k in range(1, d + 1):
        acc = ring.zero()
        for j in range(1, k + 1):
            term = ring.mul(c[k - j], p[j])
            sign = Fraction(1 if (j % 2 == 1) else -1)
            acc = ring.add(acc, term, sign)
        c[k] = {m: v / k for m, v in acc.items() if v != 0}
    return c

if __name__ == "__main__":
    t0 = time.time()
    # Cross-verify fast_chern_classes_via_ch vs total_chern_tangent on Vamos V_8 G_max!
    V8 = vamos_matroid()
    r_v8 = ExactFYIntegrator(V8, V8.maximal_building_set())
    c_fast = fast_chern_classes_via_ch(r_v8)
    c_prod = r_v8.total_chern_tangent()
    for k in range(1, 4):
        assert c_fast[k] == r_v8.chern_part(c_prod, k), f"Mismatch at k={k}"
    print(f"Cross-check ch vs prod on Vamos V_8 G_max passed in {time.time() - t0:.2f}s!")

    t1 = time.time()
    K5_edges = [(i, j) for i in range(5) for j in range(i+1, 5)]
    M_K5 = graphic_matroid("M(K_5)", 5, K5_edges)
    K33_edges = [(i, 3+j) for i in range(3) for j in range(3)]
    M_K33 = graphic_matroid("M(K_{3,3})", 6, K33_edges)
    M_F7_1 = direct_sum_matroid(fano_matroid(), uniform_matroid(1, 1), "F_7 (+) U_{1,1}")
    M_V8_1 = direct_sum_matroid(vamos_matroid(), uniform_matroid(1, 1), "V_8 (+) U_{1,1}")

    models = [
        uniform_matroid(4, 4),
        uniform_matroid(4, 5),
        uniform_matroid(4, 6),
        uniform_matroid(4, 7),
        M_K5,
        M_F7_1,
        ag32_matroid(),
        V8,
        uniform_matroid(5, 5),
        uniform_matroid(5, 6),
        M_K33,
        M_V8_1,
    ]
    for M in models:
        d = M.rank_val - 1
        for label, bs in [("G_min", M.minimal_building_set()), ("G_max", M.maximal_building_set())]:
            ring = ExactFYIntegrator(M, bs)
            c = fast_chern_classes_via_ch(ring)
            a = ring.alpha()
            adm3 = ring.pow_poly(a, d - 3)
            ic13 = int(ring.integral(ring.mul(ring.pow_poly(c[1], 3), adm3)))
            ic1c2 = int(ring.integral(ring.mul(ring.mul(c[1], c[2]), adm3)))
            ic3 = int(ring.integral(ring.mul(c[3], adm3)))

            G2 = [F for F in bs if M.rk(F) == 2]
            G3 = [F for F in bs if M.rk(F) == 3]
            n2, n3 = len(G2), len(G3)
            i23 = sum(1 for L in G2 for P in G3 if L < P)
            assert ic13 == (d + 1)**3 - (3*d + 1)*n2 - 8*n3 + 4*i23
            assert ic1c2 == d * (d + 1)**2 // 2
            assert ic3 == comb(d + 1, 3) + (d - 1)*n2 + 2*n3

            if d == 4:
                v_c14 = int(ring.integral(ring.pow_poly(c[1], 4)))
                v_c12c2 = int(ring.integral(ring.mul(ring.pow_poly(c[1], 2), c[2])))
                v_c22 = int(ring.integral(ring.pow_poly(c[2], 2)))
                v_c1c3 = int(ring.integral(ring.mul(c[1], c[3])))
                v_c4 = int(ring.integral(c[4]))
                assert -v_c14 + 4*v_c12c2 + 3*v_c22 + v_c1c3 - v_c4 == 720
                print(f"  [rk=5] {M.name} [{label}]: c1^4={v_c14}, c1^2c2={v_c12c2}, c2^2={v_c22}, c1c3={v_c1c3}, c4={v_c4}")
            else:
                print(f"  [rk=4] {M.name} [{label}]: c1^3={ic13}, c1c2={ic1c2}, c3={ic3} (n2={n2}, n3={n3}, I23={i23})")
    print(f"Done all 12 models in {time.time() - t1:.2f}s!")
