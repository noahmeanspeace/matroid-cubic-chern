"""
Extremal constructions & integer-feasibility verification for codimension-3 Chern numbers:
1. Smallest (n_2, n_3, I_{2,3}) satisfying both primal & dual Reiman bounds and int_{M,G} c_1^3 > 64.
2. Uniform matroid U_{4,n} threshold (n = 10 gives int c_1^3 = 94 > 64).
3. Explicit GF(2^17)^4 realization of the self-dual Fano-cone matroid C_2 (|E|=15, n_2=7, n_3=7, I_{2,3}=21)
   and partially doubled Fano cones C_{2,m} (n_2=m, n_3=7, I_{2,3}=3m) realizing the d >= 5 extremal regime.
Saved in 03_拟阵建筑集陈数/d-codex-2026-11-11-ban-2/work/test_extremal.py.
"""
import sys
from itertools import combinations
from math import comb
from pathlib import Path

_WORK_DIR = Path(__file__).resolve().parent
for _cand in (_WORK_DIR.parent, _WORK_DIR.parent / "outputs"):
    if _cand.is_dir():
        sys.path.insert(0, str(_cand))

from matroid_chern_harness import ExactFYIntegrator, Matroid, codim3_flat_statistics


def gf2_mul(a: int, b: int, mod_poly: int, deg: int) -> int:
    res = 0
    while b:
        if b & 1:
            res ^= a
        b >>= 1
        a <<= 1
        if a & (1 << deg):
            a ^= mod_poly
    return res


def gf2_pow(base: int, e: int, mod_poly: int, deg: int) -> int:
    res = 1
    b = base
    while e:
        if e & 1:
            res = gf2_mul(res, b, mod_poly, deg)
        e >>= 1
        b = gf2_mul(b, b, mod_poly, deg)
    return res


def det4_gf2k(rows, mod_poly: int, deg: int) -> int:
    m = [list(r) for r in rows]
    for col in range(4):
        piv = None
        for r in range(col, 4):
            if m[r][col] != 0:
                piv = r
                break
        if piv is None:
            return 0
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, 4):
            if m[r][col] != 0:
                p_val = m[col][col]
                r_val = m[r][col]
                for c in range(col, 4):
                    m[r][c] = gf2_mul(m[r][c], p_val, mod_poly, deg) ^ gf2_mul(m[col][c], r_val, mod_poly, deg)
    return 1


def build_partial_fano_cone(m_doubled: int) -> Matroid:
    """
    Construct partially doubled Fano cone C_{2, m} in GF(2^17)^4:
    apex v_0 = (0, 0, 0, 1), 2 generic points on the first `m_doubled` rays of PG(2, 2),
    and 1 generic point on the remaining `7 - m_doubled` rays of PG(2, 2).
    """
    assert 0 <= m_doubled <= 7
    MOD17 = (1 << 17) | (1 << 3) | 1
    fano_pts = [((i >> 2) & 1, (i >> 1) & 1, i & 1) for i in range(1, 8)]
    exps = [1, 5, 19, 67, 211, 577, 1481, 3727, 8999, 20753, 45121, 79393, 105943, 125201]
    vecs = [(0, 0, 0, 1)]
    for idx, (a, b, c) in enumerate(fano_pts):
        t1 = gf2_pow(2, exps[2 * idx], MOD17, 17)
        vecs.append((a, b, c, t1))
        if idx < m_doubled:
            t2 = gf2_pow(2, exps[2 * idx + 1], MOD17, 17)
            vecs.append((a, b, c, t2))
    E = list(range(1, len(vecs) + 1))
    bases = [
        comb4 for comb4 in combinations(E, 4)
        if det4_gf2k([vecs[i - 1] for i in comb4], MOD17, 17) != 0
    ]
    return Matroid(f"C_{{2,{m_doubled}}}", E, bases)


def main():
    print("=== 1. Smallest (n2, n3, I23) satisfying both Reiman bounds and int c_1^3 > 64 (d=3) ===")
    sols = []
    for n3 in range(1, 150):
        for n2 in range(1, 150):
            min_I = (5 * n2 + 4 * n3 + 2) // 2
            if min_I * (min_I - n2) <= n2 * n3 * (n3 - 1) and min_I * (min_I - n3) <= n3 * n2 * (n2 - 1):
                sols.append((2 * n2 + 2 * n3 + 4, n2, n3, min_I))
                if len(sols) <= 8:
                    print(f"  n2={n2}, n3={n3}, min_I={min_I}, c3={4 + 2*n2 + 2*n3}")
    print(f"Min n2: {min(s[1] for s in sols)}, Min n3: {min(s[2] for s in sols)}, Min c3: {min(s[0] for s in sols)}")

    print("\n=== 2. U_{4,n} [G_max] threshold ===")
    for n in [8, 9, 10, 11]:
        n2, n3 = comb(n, 2), comb(n, 3)
        i23 = 3 * n3
        print(f"  U_{{4,{n}}}: n2={n2}, n3={n3}, I23={i23}, c1^3={64 - 10*n2 - 8*n3 + 4*i23}, c3={4 + 2*n2 + 2*n3}")

    print("\n=== 3. Exact GF(2^17)^4 Fano Cone C_2 and Partially Doubled Cones C_{2,m} ===")
    MOD17 = (1 << 17) | (1 << 3) | 1
    cur = 2
    for _ in range(17):
        cur = gf2_mul(cur, cur, MOD17, 17)
    assert cur == 2
    print("  Verified x^17 + x^3 + 1 primitive over GF(2) (2^17 - 1 = 131071 Mersenne prime).")

    for m in [7, 5, 3]:
        M_cm = build_partial_fano_cone(m)
        gmin = M_cm.minimal_building_set()
        st = codim3_flat_statistics(M_cm, gmin)
        ring = ExactFYIntegrator(M_cm, gmin)
        c = ring.chern_classes_tangent()
        ic13 = int(ring.integral(ring.pow_poly(c[1], 3)))
        ic1c2 = int(ring.integral(ring.mul(c[1], c[2])))
        ic3 = int(ring.integral(c[3]))
        assert st["n2"] == m and st["n3"] == 7 and st["I23"] == 3 * m
        assert (ic13, ic1c2, ic3) == (st["c1^3_alpha^{d-3}"], 24, st["c3_alpha^{d-3}"])
        print(f"  {M_cm.name} [G_min] (|E|={len(M_cm.E)}): n2={st['n2']}, n3={st['n3']}, I23={st['I23']} -> c1^3={ic13}, c1c2={ic1c2}, c3={ic3}")


if __name__ == "__main__":
    main()
