"""
Independent Zero-Floating-Point Dual-Method Verification Suite
Target: Higher Mixed Chern Numbers of Matroid Building Sets (extending Cheng, arXiv:2606.22650v2)

Strict Protocol Compliance:
- Pure Python standard library only (`fractions.Fraction`, `int`, `itertools`, `math.comb`).
- ZERO floating-point numbers (`float`) and ZERO square-root approximations (`math.sqrt`) anywhere.
- Independent dual-engine Chow integration:
    * Method A (`ExactFYIntegrator`): Feichtner-Yuzvinsky Grobner basis reduction in A(M, G).
    * Method B (`PullbackChainIntegrator`): Grobner-free blow-up divisor pullback to A(M, G_max)
      followed by open-interval linear-relation reduction to strictly nested maximal flat chains.
- Covers every theorem, lemma, proposition, corollary, closed form, counterexample, and inequality
  in `manuscript.tex` and `fact_graph.json`.
"""

import os
import sys
from collections import defaultdict, deque
from fractions import Fraction
from itertools import combinations
from math import comb, factorial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from matroid_chern_harness import (
    ExactFYIntegrator,
    Matroid,
    PullbackChainIntegrator,
    ag32_matroid,
    braid_matroid_k5,
    c_qm_cone_matroid,
    codim3_flat_statistics,
    compute_all_chern_numbers,
    direct_sum_matroid,
    fano_cone_c2_matroid,
    fano_matroid,
    k33_matroid,
    k4_matroid,
    nonsimple_u45_parallel_matroid,
    parallel_extension_matroid,
    pg32_matroid,
    uniform_matroid,
    vamos_matroid,
)


# ==============================================================================
# Helper: Exact Multivariate Rational Polynomial Algebra (for Symbolic Proofs)
# ==============================================================================

class SymPolyRing:
    """
    Truncated graded multivariate polynomial ring over Q (`fractions.Fraction`) up to degree `max_deg`.
    Variables have explicit positive integer weights (degrees). Zero external dependencies.
    """

    def __init__(self, var_weights: dict, max_deg: int):
        self.var_names = list(var_weights.keys())
        self.idx_of = {name: i for i, name in enumerate(self.var_names)}
        self.weights = [var_weights[name] for name in self.var_names]
        self.max_deg = max_deg

    def zero(self) -> dict:
        return {}

    def const(self, c) -> dict:
        fc = Fraction(c)
        return {(): fc} if fc != 0 else {}

    def var(self, name: str) -> dict:
        i = self.idx_of[name]
        if self.weights[i] > self.max_deg:
            return {}
        return {((i, 1),): Fraction(1)}

    def deg_mon(self, mon: tuple) -> int:
        return sum(self.weights[i] * e for i, e in mon)

    def add(self, p1: dict, p2: dict, scale2=Fraction(1)) -> dict:
        out = defaultdict(Fraction, p1)
        s2 = Fraction(scale2)
        for m, c in p2.items():
            out[m] += s2 * c
        return {k: v for k, v in out.items() if v != 0}

    def mul(self, p1: dict, p2: dict) -> dict:
        out = defaultdict(Fraction)
        for m1, c1 in p1.items():
            d1 = self.deg_mon(m1)
            for m2, c2 in p2.items():
                if d1 + self.deg_mon(m2) > self.max_deg:
                    continue
                merged = dict(m1)
                for k, e in m2:
                    merged[k] = merged.get(k, 0) + e
                out[tuple(sorted(merged.items()))] += c1 * c2
        return {k: v for k, v in out.items() if v != 0}

    def inv_one_plus(self, u: dict) -> dict:
        if () in u:
            raise ValueError("Constant term must vanish for truncated series inversion.")
        res = self.const(1)
        neg_u = {k: -v for k, v in u.items()}
        cur = dict(neg_u)
        for _ in range(1, self.max_deg + 1):
            if not cur:
                break
            res = self.add(res, cur)
            cur = self.mul(cur, neg_u)
        return res

    def part(self, p: dict, d: int) -> dict:
        return {m: v for m, v in p.items() if self.deg_mon(m) == d}


def enumerate_all_building_sets(M: Matroid) -> list:
    """BFS enumeration of all building sets of M via one-step enlargements from G_min."""
    g_min = frozenset(M.minimal_building_set())
    all_proper_non_min = [F for F in M.flats if 0 < len(F) < len(M.E) and F not in g_min]
    seen = {g_min}
    queue = deque([g_min])
    edges = []
    while queue:
        B = queue.popleft()
        # Any missing flat F whose strict supersets in L(M)\B? Even more generally check M.is_building_set(B | {F})
        for F in all_proper_non_min:
            if F in B:
                continue
            B_next = B | {F}
            if M.is_building_set(B_next):
                edges.append((B, F, B_next))
                if B_next not in seen:
                    seen.add(B_next)
                    queue.append(B_next)
    return sorted(seen, key=lambda s: len(s)), edges


def _elem_sym_1_to_d(d: int, k: int) -> int:
    """Exact k-th elementary symmetric polynomial e_k(1, 2, ..., d)."""
    if k == 0:
        return 1
    if k < 0 or k > d:
        return 0
    total = 0
    for subset in combinations(range(1, d + 1), k):
        prod_val = 1
        for val in subset:
            prod_val *= val
        total += prod_val
    return total


def _todd_class_k(ring, c_list: list, k: int) -> dict:
    """Exact degree-k Todd polynomial td_k(c_1, ..., c_k) in `ring` for 0 <= k <= 5."""
    if k == 0:
        return ring.one()
    if k == 1:
        return ring.add(ring.zero(), c_list[1], Fraction(1, 2))
    if k == 2:
        c1_2 = ring.mul(c_list[1], c_list[1])
        return ring.add(ring.zero(), ring.add(c1_2, c_list[2]), Fraction(1, 12))
    if k == 3:
        return ring.add(ring.zero(), ring.mul(c_list[1], c_list[2]), Fraction(1, 24))
    if k == 4:
        c1_2 = ring.mul(c_list[1], c_list[1])
        c1_4 = ring.mul(c1_2, c1_2)
        c12_c2 = ring.mul(c1_2, c_list[2])
        c2_2 = ring.mul(c_list[2], c_list[2])
        c1_c3 = ring.mul(c_list[1], c_list[3])
        acc = ring.zero()
        acc = ring.add(acc, c1_4, Fraction(-1, 720))
        acc = ring.add(acc, c12_c2, Fraction(4, 720))
        acc = ring.add(acc, c2_2, Fraction(3, 720))
        acc = ring.add(acc, c1_c3, Fraction(1, 720))
        acc = ring.add(acc, c_list[4], Fraction(-1, 720))
        return acc
    if k == 5:
        c1_2 = ring.mul(c_list[1], c_list[1])
        c1_3 = ring.mul(c1_2, c_list[1])
        c2_2 = ring.mul(c_list[2], c_list[2])
        c13_c2 = ring.mul(c1_3, c_list[2])
        c1_c22 = ring.mul(c_list[1], c2_2)
        c12_c3 = ring.mul(c1_2, c_list[3])
        c1_c4 = ring.mul(c_list[1], c_list[4])
        acc = ring.zero()
        acc = ring.add(acc, c13_c2, Fraction(-1, 1440))
        acc = ring.add(acc, c1_c22, Fraction(3, 1440))
        acc = ring.add(acc, c12_c3, Fraction(1, 1440))
        acc = ring.add(acc, c1_c4, Fraction(-1, 1440))
        return acc
    raise ValueError(f"Unsupported Todd degree k={k}.")


# ==============================================================================
# TEST 1: Dual-Engine Cross-Verification, HRR-Todd Invariants & Chow Polynomials
# ==============================================================================

def test_1_dual_integrators_and_hrr_todd():
    print("[Test 1] Dual-engine cross-verification (Method A FY vs Method B Pullback) & HRR-Todd...")
    u11 = uniform_matroid(1, 1)
    f7_plus_u11 = direct_sum_matroid(fano_matroid(), u11, "F_7+U_{1,1}")
    v8_plus_u11 = direct_sum_matroid(vamos_matroid(), u11, "V_8+U_{1,1}")
    u45 = uniform_matroid(4, 5)
    u45_mid = sorted(
        set(u45.minimal_building_set())
        | {frozenset({1, 2, 3}), frozenset({1, 2, 4}), frozenset({1, 2, 5})},
        key=lambda f: (u45.rk(f), len(f), tuple(sorted(f))),
    )
    u45_par = parallel_extension_matroid(u45, elem=1, name="U_{4,5}^{par}")
    v8 = vamos_matroid()
    v8_mid = sorted(
        set(v8.minimal_building_set()) | {frozenset({3, 4})},
        key=lambda f: (v8.rk(f), len(f), tuple(sorted(f))),
    )

    pair_list = [
        # Rank 2 (d = 1)
        (uniform_matroid(2, 3), "G_min=G_max", uniform_matroid(2, 3).minimal_building_set()),
        # Rank 3 (d = 2)
        (uniform_matroid(3, 5), "G_min", uniform_matroid(3, 5).minimal_building_set()),
        (uniform_matroid(3, 5), "G_max", uniform_matroid(3, 5).maximal_building_set()),
        (k4_matroid(), "G_min", k4_matroid().minimal_building_set()),
        (k4_matroid(), "G_max", k4_matroid().maximal_building_set()),
        (fano_matroid(), "G_min=G_max", fano_matroid().minimal_building_set()),
        # Rank 4 (d = 3), including non-simple loopless and intermediate building sets
        (uniform_matroid(4, 4), "G_min", uniform_matroid(4, 4).minimal_building_set()),
        (uniform_matroid(4, 4), "G_max", uniform_matroid(4, 4).maximal_building_set()),
        (u45, "G_min", u45.minimal_building_set()),
        (u45, "G_mid", u45_mid),
        (u45, "G_max", u45.maximal_building_set()),
        (nonsimple_u45_parallel_matroid(), "G_min", nonsimple_u45_parallel_matroid().minimal_building_set()),
        (nonsimple_u45_parallel_matroid(), "G_max", nonsimple_u45_parallel_matroid().maximal_building_set()),
        (u45_par, "G_min", u45_par.minimal_building_set()),
        (u45_par, "G_max", u45_par.maximal_building_set()),
        (uniform_matroid(4, 6), "G_min", uniform_matroid(4, 6).minimal_building_set()),
        (uniform_matroid(4, 6), "G_max", uniform_matroid(4, 6).maximal_building_set()),
        (braid_matroid_k5(), "G_min", braid_matroid_k5().minimal_building_set()),
        (braid_matroid_k5(), "G_max", braid_matroid_k5().maximal_building_set()),
        (f7_plus_u11, "G_min", f7_plus_u11.minimal_building_set()),
        (f7_plus_u11, "G_max", f7_plus_u11.maximal_building_set()),
        (ag32_matroid(), "G_min", ag32_matroid().minimal_building_set()),
        (ag32_matroid(), "G_max", ag32_matroid().maximal_building_set()),
        (pg32_matroid(), "G_min=G_max", pg32_matroid().minimal_building_set()),
        (fano_cone_c2_matroid(), "G_min", fano_cone_c2_matroid().minimal_building_set()),
        (v8, "G_min", v8.minimal_building_set()),
        (v8, "G_mid", v8_mid),
        (v8, "G_max", v8.maximal_building_set()),
        # Rank 5 (d = 4)
        (uniform_matroid(5, 5), "G_min", uniform_matroid(5, 5).minimal_building_set()),
        (uniform_matroid(5, 5), "G_max", uniform_matroid(5, 5).maximal_building_set()),
        (uniform_matroid(5, 6), "G_min", uniform_matroid(5, 6).minimal_building_set()),
        (uniform_matroid(5, 6), "G_max", uniform_matroid(5, 6).maximal_building_set()),
        (k33_matroid(), "G_min", k33_matroid().minimal_building_set()),
        (v8_plus_u11, "G_min", v8_plus_u11.minimal_building_set()),
        # Rank 6 (d = 5)
        (uniform_matroid(6, 6), "G_min", uniform_matroid(6, 6).minimal_building_set()),
        (uniform_matroid(6, 6), "G_max", uniform_matroid(6, 6).maximal_building_set()),
        (uniform_matroid(6, 7), "G_min", uniform_matroid(6, 7).minimal_building_set()),
        (uniform_matroid(6, 7), "G_max", uniform_matroid(6, 7).maximal_building_set()),
    ]
    assert len(pair_list) == 38

    # Also verify rank-1 (d = 0) edge case U_{1,1}
    u11_min = u11.minimal_building_set()
    assert compute_all_chern_numbers(u11, u11_min, use_method="A") == {"1": 1}
    assert compute_all_chern_numbers(u11, u11_min, use_method="B") == {"1": 1}

    checked = 0
    for M, mode, G in pair_list:
        assert M.is_building_set(G), f"Invalid building set {mode} on {M.name}"
        nums_A = compute_all_chern_numbers(M, G, use_method="A")
        nums_B = compute_all_chern_numbers(M, G, use_method="B")
        assert nums_A == nums_B and len(nums_A) > 0, (
            f"Method A != Method B on {M.name} [{mode}]: {nums_A} vs {nums_B}"
        )

        ring_A = ExactFYIntegrator(M, G)
        c_A_newton = ring_A.chern_classes_tangent()
        c_A_series = ring_A.chern_classes_tangent_power_series()
        assert c_A_newton == c_A_series, f"Power-series != ch+Newton on {M.name} [{mode}]"

        ring_B = PullbackChainIntegrator(M, G)
        c_B = ring_B.chern_classes_tangent()

        betti = ring_A.chow_polynomial()
        assert betti == betti[::-1], f"Non-palindromic Chow polynomial on {M.name}: {betti}"
        d = ring_A.d
        top_key = f"c{d}"
        assert nums_A[top_key] == sum(betti), (
            f"Top Chern c_{d} != H_M^G(1) on {M.name} [{mode}]: {nums_A[top_key]} vs {sum(betti)}"
        )

        # Verify ALL 0 <= k <= d alpha-polarized Todd identities (eq. 2.10) in BOTH engines:
        # int_{M,G} td_k(T_{M,G}) alpha^{d-k} == (d-k)! [m^{d-k}] binom(m+d, d) == ((d-k)!/d!) * e_k(1, ..., d)
        a_A = ring_A.alpha()
        a_B = ring_B.alpha()
        for k in range(0, d + 1):
            expected_todd = Fraction(factorial(d - k) * _elem_sym_1_to_d(d, k), factorial(d))
            td_k_A = _todd_class_k(ring_A, c_A_newton, k)
            got_A = ring_A.integral(ring_A.mul(td_k_A, ring_A.pow_poly(a_A, d - k)))
            td_k_B = _todd_class_k(ring_B, c_B, k)
            got_B = ring_B.integral(ring_B.mul(td_k_B, ring_B.pow_poly(a_B, d - k)))
            assert got_A == expected_todd and got_B == expected_todd, (
                f"Polarized Todd identity failed at k={k}, d={d} on {M.name} [{mode}]: "
                f"A={got_A}, B={got_B}, exp={expected_todd}"
            )

        if d == 3:
            stats = codim3_flat_statistics(M, G)
            expected_h1 = 1 + stats["n2"] + stats["n3"]
            assert betti == [1, expected_h1, expected_h1, 1], f"Betti mismatch on {M.name}: {betti}"

        checked += 1

    print(
        f"  -> PASSED ({checked} matroid/building-set pairs across ranks 2..6 cross-verified "
        f"[Method A series + ch/Newton vs Method B] + all 0 <= k <= d polarized Todd identities)."
    )


# ==============================================================================
# TEST 2: Symbolic Verification of Universal One-Step Pushforward Calculus (Thm A)
# ==============================================================================

def symbolic_one_step_deltas(ell: int, max_deg: int = 6):
    """
    Compute exact pushforward differences Delta_F(P) in A^*(Z_F) as polynomials in:
      n_1, ..., n_ell (deg 1, Chern roots of N_F) and z_1, ..., z_{max_deg} (deg q, c_q(T_hat_{Z_F})).
    Uses Cheng Proposition 3.9 & Proposition 4.10:
      c(T_{M,B^+}) = rho_F^* c(T_{M,B}) * (1 + x) * prod_{i=1}^ell ((1 + rho_F^* x_{F_i} - x)/(1 + rho_F^* x_{F_i}))??
      Wait: recall rho_F^* x_{F_i}^B = x_{F_i}^{B^+} + x!
      By Aluffi's formula (Cheng Lemma 3.1 & Prop 3.9):
        T_{M,B^+} = rho_F^* T_{M,B} + [O(x)] - [O] + sum_{i=1}^ell ([O(rho_F^* x_{F_i}^B - x)] - [O(rho_F^* x_{F_i}^B)]).
      Hence in Chow ring:
        c(T_{M,B^+}) = rho_F^* c(T_{M,B}) * (1 + x) * prod_{i=1}^ell ((1 + rho_F^* x_{F_i}^B - x) / (1 + rho_F^* x_{F_i}^B)).
      Expanding in powers of x: every term with x^0 cancels c(T_{M,B}), and for m >= 1, by projection formula
      and (rho_F)_*(x^m) = (-1)^{m-1} (iota_F)_* s_{m-ell}(N_F) (for m >= ell, 0 for 1 <= m < ell), where
      iota_F^*(x_{F_i}^B) = n_i and iota_F^* c(T_{M,B}) = c(T_hat_{Z_F}) * c(N_F), we compute exact pushforward!
    """
    var_weights = {f"n{i}": 1 for i in range(1, ell + 1)}
    for q in range(1, max_deg + 1):
        var_weights[f"z{q}"] = q
    var_weights["x"] = 1
    R = SymPolyRing(var_weights, max_deg)

    x = R.var("x")
    n_vars = [R.var(f"n{i}") for i in range(1, ell + 1)]
    z_tot = R.const(1)
    for q in range(1, max_deg + 1):
        z_tot = R.add(z_tot, R.var(f"z{q}"))

    # Total Chern class of N_F: c(N_F) = prod_{i=1}^ell (1 + n_i)
    cN = R.const(1)
    for ni in n_vars:
        cN = R.mul(cN, R.add(R.const(1), ni))
    N_classes = {k: R.part(cN, k) for k in range(ell + 1)}

    # Fulton Section 3.1: on D_F = P(N_F) with tautological subbundle O(-1) subset p_F^* N_F and xi = c_1(O(1)) = -j_F^*(x_F),
    # c(Q) = (1 - xi)^{-1} c(p_F^* N_F) has c_ell(Q) = 0, so (p_F)_*(xi^{ell - 1 + r}) = s_r(N_F) where s(N_F) = c(N_F)^{-1}.
    # Hence (rho_F)_*(x_F^m) = (-1)^{m-1} (iota_F)_* s_{m - ell}(N_F) for m >= ell (and 0 for 1 <= m < ell).
    cN_u = {}
    for k in range(1, ell + 1):
        cN_u = R.add(cN_u, N_classes[k], Fraction(1))
    segre_tot = R.inv_one_plus(cN_u)
    s_classes = {r: R.part(segre_tot, r) for r in range(max_deg + 1)}

    # iota_F^* c(T_{M, B}) = c(T_hat_{Z_F}) * c(N_F)
    c_TB = R.mul(z_tot, cN)

    # Aluffi factor: (1 + x) * prod_{i=1}^ell ((1 + n_i - x) / (1 + n_i))
    aluffi = R.add(R.const(1), x)
    for ni in n_vars:
        num = R.add(R.add(R.const(1), ni), x, Fraction(-1))
        den_inv = R.inv_one_plus(ni)
        aluffi = R.mul(aluffi, R.mul(num, den_inv))

    c_TB_plus = R.mul(c_TB, aluffi)
    c_old = {k: R.part(c_TB, k) for k in range(max_deg + 1)}
    c_new = {k: R.part(c_TB_plus, k) for k in range(max_deg + 1)}

    x_idx = R.idx_of["x"]

    def pushforward_diff(poly_new: dict, poly_old: dict) -> dict:
        diff = R.add(poly_new, poly_old, Fraction(-1))
        out = R.zero()
        for mon, coeff in diff.items():
            m_dict = dict(mon)
            m_exp = m_dict.pop(x_idx, 0)
            assert m_exp >= 1, "x^0 terms must cancel identically before pushforward!"
            if m_exp < ell:
                continue
            base_mon = tuple(sorted(m_dict.items()))
            base_poly = {base_mon: coeff * ((-1) ** (m_exp - 1))}
            out = R.add(out, R.mul(base_poly, s_classes[m_exp - ell]))
        return out

    return R, N_classes, {q: R.var(f"z{q}") for q in range(1, max_deg + 1)}, c_old, c_new, pushforward_diff


def test_2_symbolic_pushforward_calculus():
    print("[Test 2] Symbolic verification of universal one-step pushforward calculus (Theorem A)...")
    # 1. Single Chern classes c_k for 1 <= k <= 6 and 2 <= ell <= 7:
    #    Delta_F(c_k) == (ell - 1) * z_{k - ell} (with z_0 = 1, z_{<0} = 0)
    for ell in range(2, 8):
        R, N, z, c_old, c_new, pf = symbolic_one_step_deltas(ell, max_deg=6)
        for k in range(1, 7):
            got = pf(c_new[k], c_old[k])
            if k < ell:
                exp = R.zero()
            elif k == ell:
                exp = R.const(ell - 1)
            else:
                exp = R.mul(R.const(ell - 1), z[k - ell])
            assert got == exp, f"Single Chern formula failed at k={k}, ell={ell}: {got} != {exp}"

    # 2. Codimension 2 (ell = 2, 3):
    R2, N2, z2, co2, cn2, pf2 = symbolic_one_step_deltas(2, max_deg=4)
    assert pf2(R2.mul(cn2[1], cn2[1]), R2.mul(co2[1], co2[1])) == R2.const(-1)
    assert pf2(cn2[2], co2[2]) == R2.const(1)

    # 3. Codimension 3 (ell = 2, 3, 4, 5):
    for ell in (2, 3, 4, 5):
        R, N, z, co, cn, pf = symbolic_one_step_deltas(ell, max_deg=4)
        d_c13 = pf(R.mul(cn[1], R.mul(cn[1], cn[1])), R.mul(co[1], R.mul(co[1], co[1])))
        d_c1c2 = pf(R.mul(cn[1], cn[2]), R.mul(co[1], co[2]))
        d_c3 = pf(cn[3], co[3])

        # Universal vanishing of Delta_F(c_1 c_2) for ALL ell >= 2!
        assert d_c1c2 == R.zero(), f"Delta_F(c_1 c_2) != 0 at ell={ell}: {d_c1c2}"
        if ell == 2:
            exp_c13 = R.add(R.mul(R.const(-2), N[1]), R.mul(R.const(-3), z[1]))
            assert d_c13 == exp_c13
            assert d_c3 == z[1]
        elif ell == 3:
            assert d_c13 == R.const(-8)
            assert d_c3 == R.const(2)
        else:
            assert d_c13 == R.zero()
            assert d_c3 == R.zero()

    # 4. Codimension 4 (ell = 2, 3, 4, 5):
    for ell in (2, 3, 4, 5):
        R, N, z, co, cn, pf = symbolic_one_step_deltas(ell, max_deg=4)
        cn1_2, co1_2 = R.mul(cn[1], cn[1]), R.mul(co[1], co[1])
        d_c14 = pf(R.mul(cn1_2, cn1_2), R.mul(co1_2, co1_2))
        d_c12c2 = pf(R.mul(cn1_2, cn[2]), R.mul(co1_2, co[2]))
        d_c22 = pf(R.mul(cn[2], cn[2]), R.mul(co[2], co[2]))
        d_c1c3 = pf(R.mul(cn[1], cn[3]), R.mul(co[1], co[3]))
        d_c4 = pf(cn[4], co[4])

        # Universal td_4 invariance: -d_c14 + 4 d_c12c2 + 3 d_c22 + d_c1c3 - d_c4 == 0
        td4 = R.zero()
        td4 = R.add(td4, d_c14, -1)
        td4 = R.add(td4, d_c12c2, 4)
        td4 = R.add(td4, d_c22, 3)
        td4 = R.add(td4, d_c1c3, 1)
        td4 = R.add(td4, d_c4, -1)
        assert td4 == R.zero(), f"Symbolic td_4 invariance failed at ell={ell}: {td4}"

        if ell == 2:
            N1_sq = R.mul(N[1], N[1])
            N1_z1 = R.mul(N[1], z[1])
            z1_sq = R.mul(z[1], z[1])

            exp_c14 = R.zero()
            exp_c14 = R.add(exp_c14, N1_sq, -3)
            exp_c14 = R.add(exp_c14, N[2], 1)
            exp_c14 = R.add(exp_c14, N1_z1, -8)
            exp_c14 = R.add(exp_c14, z1_sq, -6)
            assert d_c14 == exp_c14

            exp_c12c2 = R.zero()
            exp_c12c2 = R.add(exp_c12c2, N[2], -2)
            exp_c12c2 = R.add(exp_c12c2, N1_z1, -2)
            exp_c12c2 = R.add(exp_c12c2, z1_sq, -1)
            exp_c12c2 = R.add(exp_c12c2, z[2], -1)
            assert d_c12c2 == exp_c12c2

            exp_c22 = R.zero()
            exp_c22 = R.add(exp_c22, N1_sq, -1)
            exp_c22 = R.add(exp_c22, N[2], 3)
            exp_c22 = R.add(exp_c22, z1_sq, -1)
            exp_c22 = R.add(exp_c22, z[2], 2)
            assert d_c22 == exp_c22

            assert d_c1c3 == R.add(z1_sq, z[2], -1)
            assert d_c4 == z[2]

        elif ell == 3:
            lin = R.add(N[1], z[1], 2)
            assert d_c14 == R.mul(R.const(-16), lin)
            assert d_c12c2 == R.mul(R.const(-4), lin)
            assert d_c22 == R.zero()  # Universal vanishing of Delta_F(c_2^2) at ell = 3!
            assert d_c1c3 == R.mul(R.const(2), z[1])
            assert d_c4 == R.mul(R.const(2), z[1])

        elif ell == 4:
            assert d_c14 == R.const(-81)
            assert d_c12c2 == R.const(-18)
            assert d_c22 == R.const(-4)
            assert d_c1c3 == R.const(6)
            assert d_c4 == R.const(3)

        else:
            assert d_c14 == R.zero()
            assert d_c12c2 == R.zero()
            assert d_c22 == R.zero()
            assert d_c1c3 == R.zero()
            assert d_c4 == R.zero()

    print("  -> PASSED (All single-Chern, codim-2, codim-3, codim-4 symbolic pushforward identities verified).")


# ==============================================================================
# TEST 3: Closed-Form Codimension-3 Formulas & Cubic Intersection Table (Thm B)
# ==============================================================================

def test_3_codim3_closed_forms_and_cubic_table():
    print("[Test 3] Closed-form codimension-3 formulas & exact cubic intersection table (Theorem B)...")
    # Part A: Verify exact cubic intersection table in A(M, G) for d = 3 (Lemma 4.1)
    rk4_testbed = [
        uniform_matroid(4, 5),
        braid_matroid_k5(),
        ag32_matroid(),
        vamos_matroid(),
    ]
    cubic_checks = 0
    for M in rk4_testbed:
        for G in [M.minimal_building_set(), M.maximal_building_set()]:
            ring = ExactFYIntegrator(M, G)
            a = ring.alpha()
            G2 = [F for F in G if F != M.E and M.rk(F) == 2]
            G3 = [F for F in G if F != M.E and M.rk(F) == 3]
            a2 = ring.mul(a, a)
            for L in G2:
                xL = ring.gen_x(L)
                xL2 = ring.mul(xL, xL)
                xL3 = ring.mul(xL2, xL)
                m_L = sum(1 for P in G3 if L < P)
                assert ring.integral(xL3) == 2 * m_L - 2, f"int x_L^3 failed on {M.name}"
                assert ring.integral(ring.mul(a, xL2)) == -1
                assert ring.integral(ring.mul(a2, xL)) == 0
                for P in G3:
                    xP = ring.gen_x(P)
                    assert ring.integral(ring.mul(xL2, xP)) == (-1 if L < P else 0)
                    assert ring.integral(ring.mul(xL, ring.mul(xP, xP))) == 0
                    assert ring.integral(ring.mul(a, ring.mul(xL, xP))) == 0
                cubic_checks += 1
            for P in G3:
                xP = ring.gen_x(P)
                xP2 = ring.mul(xP, xP)
                assert ring.mul(a, xP) == ring.zero()  # alpha * x_P == 0 already in A^2(M, G)!
                assert ring.integral(ring.mul(xP2, xP)) == 1
                assert ring.integral(ring.mul(a, xP2)) == 0
                cubic_checks += 1

    # Part B: Live dual-engine Chow integration of ALL 16 rows of Table 1 (tab:codim3-benchmarks)!
    u11 = uniform_matroid(1, 1)
    u33 = uniform_matroid(3, 3)
    f7_u11 = direct_sum_matroid(fano_matroid(), u11, "F_7+U_{1,1}")
    table1_rows = [
        (uniform_matroid(4, 4), "G_min", 5, 0, 0, 0, 64, 24, 4),
        (uniform_matroid(4, 4), "G_max", 15, 6, 4, 12, 20, 24, 24),
        (uniform_matroid(4, 5), "G_min", 6, 0, 0, 0, 64, 24, 4),
        (uniform_matroid(4, 5), "G_max", 26, 10, 10, 30, 4, 24, 44),
        (uniform_matroid(4, 7), "G_max", 64, 21, 35, 105, -6, 24, 116),
        (uniform_matroid(4, 10), "G_max", 176, 45, 120, 360, 94, 24, 334),
        (braid_matroid_k5(), "G_min", 26, 10, 5, 20, 4, 24, 34),
        (braid_matroid_k5(), "G_max", 51, 25, 15, 75, -6, 24, 84),
        (f7_u11, "G_min", 17, 7, 1, 7, 14, 24, 20),
        (f7_u11, "G_max", 31, 14, 8, 35, 0, 24, 48),
        (ag32_matroid(), "G_min", 23, 0, 14, 0, -48, 24, 32),
        (ag32_matroid(), "G_max", 51, 28, 14, 84, 8, 24, 88),
        (pg32_matroid(), "G_min", 66, 35, 15, 105, 14, 24, 104),
        (fano_cone_c2_matroid(), "G_min", 30, 7, 7, 21, 22, 24, 32),
        (vamos_matroid(), "G_min", 14, 0, 5, 0, 24, 24, 14),
        (vamos_matroid(), "G_max", 78, 28, 41, 138, 8, 24, 142),
    ]
    assert len(table1_rows) == 16
    for M_row, mode_row, exp_g, exp_n2, exp_n3, exp_i23, exp_c13, exp_c1c2, exp_c3 in table1_rows:
        G_row = M_row.minimal_building_set() if mode_row == "G_min" else M_row.maximal_building_set()
        assert len(G_row) == exp_g, f"Table 1 |G| mismatch on {M_row.name} [{mode_row}]"
        st_row = codim3_flat_statistics(M_row, G_row)
        assert (st_row["n2"], st_row["n3"], st_row["I23"]) == (exp_n2, exp_n3, exp_i23)
        expected_dict = {"c1^3": exp_c13, "c1*c2": exp_c1c2, "c3": exp_c3}
        got_row_A = compute_all_chern_numbers(M_row, G_row, use_method="A")
        got_row_B = compute_all_chern_numbers(M_row, G_row, use_method="B")
        assert got_row_A == expected_dict and got_row_B == expected_dict, (
            f"Table 1 dual-engine mismatch on {M_row.name} [{mode_row}]: A={got_row_A}, B={got_row_B}, exp={expected_dict}"
        )

    # Part C: Verify polarized codimension-3 closed forms across ranks r = 4, 5, 6 (d = 3, 4, 5)!
    polarized_cases = [
        uniform_matroid(4, 4),
        uniform_matroid(4, 5),
        uniform_matroid(4, 6),
        uniform_matroid(4, 7),
        braid_matroid_k5(),
        f7_u11,
        ag32_matroid(),
        pg32_matroid(),
        fano_cone_c2_matroid(),
        vamos_matroid(),
        uniform_matroid(5, 5),
        uniform_matroid(5, 6),
        k33_matroid(),
        direct_sum_matroid(vamos_matroid(), u11, "V_8+U_{1,1}"),
        uniform_matroid(6, 6),
        uniform_matroid(6, 7),
        direct_sum_matroid(fano_matroid(), u33, "F_7+U_{3,3}"),
    ]

    formula_checks = 0
    for M in polarized_cases:
        bsets = [M.minimal_building_set()]
        if len(M.E) <= 10 and M.rank_val <= 5:
            bsets.append(M.maximal_building_set())
            steps = M.one_step_enlargement_chain(M.minimal_building_set())
            if len(steps) >= 2:
                bsets.append(
                    sorted(
                        set(steps[len(steps) // 2][0]) | {steps[len(steps) // 2][1]},
                        key=lambda f: (M.rk(f), len(f), tuple(sorted(f))),
                    )
                )
        elif M.rank_val == 6:
            bsets.append(M.maximal_building_set())

        for G in bsets:
            ring_A = ExactFYIntegrator(M, G)
            c_A = ring_A.chern_classes_tangent()
            d = ring_A.d
            a_pow_A = ring_A.pow_poly(ring_A.alpha(), d - 3)
            got_c13 = int(ring_A.integral(ring_A.mul(ring_A.pow_poly(c_A[1], 3), a_pow_A)))
            got_c1c2 = int(ring_A.integral(ring_A.mul(ring_A.mul(c_A[1], c_A[2]), a_pow_A)))
            got_c3 = int(ring_A.integral(ring_A.mul(c_A[3], a_pow_A)))

            ring_B = PullbackChainIntegrator(M, G)
            c_B = ring_B.chern_classes_tangent()
            a_pow_B = ring_B.pow_poly(ring_B.alpha(), d - 3)
            assert int(ring_B.integral(ring_B.mul(ring_B.pow_poly(c_B[1], 3), a_pow_B))) == got_c13
            assert int(ring_B.integral(ring_B.mul(ring_B.mul(c_B[1], c_B[2]), a_pow_B))) == got_c1c2
            assert int(ring_B.integral(ring_B.mul(c_B[3], a_pow_B))) == got_c3

            pred = codim3_flat_statistics(M, G)
            assert got_c13 == pred["c1^3_alpha^{d-3}"], f"c1^3 mismatch on {M.name}: {got_c13} vs {pred}"
            assert got_c1c2 == pred["c1c2_alpha^{d-3}"], f"c1*c2 mismatch on {M.name}: {got_c1c2} vs {pred}"
            assert got_c3 == pred["c3_alpha^{d-3}"], f"c3 mismatch on {M.name}: {got_c3} vs {pred}"
            formula_checks += 1

    print(
        f"  -> PASSED ({cubic_checks} cubic intersection checks, all 16 Table 1 rows [incl. U_{{4,7}} & U_{{4,10}}] "
        f"dual-engine integrated, + {formula_checks} polarized rank 4..6 dual-engine checks)."
    )


def _exhaustive_rk4_poset_reversal_counts(M: Matroid) -> tuple:
    """
    Exact exhaustive enumeration of ALL building sets and ALL one-step cover edges of a rank-4
    loopless matroid M using the exact intersecting-join characterization (FY04 Proposition 2):
    a subset B with G_min <= B <= L(M)\\{0} on rank-4 M is a building set iff for every pair of
    intersecting rank-2 flats L_1, L_2 in B_2, their rank-3 join L_1 v L_2 lies in B_3.
    Returns (num_building_sets, num_one_step_edges, num_strictly_positive_c13_edges).
    """
    assert M.is_loopless() and M.rank_val == 4
    gmin = set(M.minimal_building_set())
    base2 = [F for F in gmin if F != M.E and M.rk(F) == 2]
    base3 = set(F for F in gmin if F != M.E and M.rk(F) == 3)
    opt2 = [F for F in M.flats if 0 < len(F) < len(M.E) and M.rk(F) == 2 and F not in gmin]
    opt3 = [F for F in M.flats if 0 < len(F) < len(M.E) and M.rk(F) == 3 and F not in gmin]

    all2 = base2 + opt2
    b_cnt = len(base2)
    n_opt2 = len(opt2)
    n_opt3 = len(opt3)
    full3_mask = (1 << n_opt3) - 1
    idx3 = {P: i for i, P in enumerate(opt3)}

    pair_req = []
    for i in range(len(all2)):
        for j in range(i + 1, len(all2)):
            if all2[i] & all2[j]:
                join_ij = M.closure(all2[i] | all2[j])
                if join_ij != M.E and join_ij not in base3:
                    pair_req.append((i, j, 1 << idx3[join_ij]))

    req3_of_m2 = [0] * (1 << n_opt2)
    for m2 in range(1 << n_opt2):
        req = 0
        for i, j, pbit in pair_req:
            in_i = True if i < b_cnt else bool((m2 >> (i - b_cnt)) & 1)
            in_j = True if j < b_cnt else bool((m2 >> (j - b_cnt)) & 1)
            if in_i and in_j:
                req |= pbit
        req3_of_m2[m2] = req

    inc_base3 = [sum(1 for P in base3 if L < P) for L in opt2]
    inc_opt3_mask = [sum((1 << idx3[P]) for P in opt3 if L < P) for L in opt2]

    num_bsets = 0
    num_edges = 0
    num_pos_edges = 0
    for m2 in range(1 << n_opt2):
        req = req3_of_m2[m2]
        free = full3_mask ^ req
        missing_lines = [k for k in range(n_opt2) if not ((m2 >> k) & 1)]
        line_reqs = [(k, req3_of_m2[m2 | (1 << k)]) for k in missing_lines]
        sub = free
        while True:
            m3 = req | sub
            num_bsets += 1
            # Adjoining any missing rank-3 plane P is always a one-step enlargement with Delta(c1^3) in {-8, -4} < 0
            num_edges += (full3_mask ^ m3).bit_count()
            # Adjoining a missing rank-2 line L_k is a valid building set iff req3_of_m2[m2 | (1<<k)] <= m3
            for k, r_next in line_reqs:
                if (r_next & ~m3) == 0:
                    num_edges += 1
                    m_B_L = inc_base3[k] + (m3 & inc_opt3_mask[k]).bit_count()
                    if 4 * m_B_L - 10 > 0:
                        num_pos_edges += 1
            if sub == 0:
                break
            sub = (sub - 1) & free
    return num_bsets, num_edges, num_pos_edges


# ==============================================================================
# TEST 4: Monotonicity Phase Transition, Minimal Counterexamples & Monotone Cone (Thm C)
# ==============================================================================

def test_4_monotonicity_reversals_and_cone():
    print("[Test 4] Exhaustive U_{4,4} & all four (4,5) loopless matroids, V_8,cone & negative validation...")
    # 1. Exhaustive U_{4,4}: 378 building sets and 1,368 one-step edges; c_1^3 strictly decreases on EVERY edge!
    u44 = uniform_matroid(4, 4)
    all_b_u44, edges_u44 = enumerate_all_building_sets(u44)
    assert len(all_b_u44) == 378, f"Expected 378 building sets on U_{{4,4}}, got {len(all_b_u44)}"
    assert len(edges_u44) == 1368, f"Expected 1368 one-step edges on U_{{4,4}}, got {len(edges_u44)}"
    assert _exhaustive_rk4_poset_reversal_counts(u44) == (378, 1368, 0)

    u44_stats = {B: codim3_flat_statistics(u44, list(B)) for B in all_b_u44}
    # Verify all 1,368 cover edges of U_{4,4}
    deltas_u44 = set()
    for B, F, B_next in edges_u44:
        diff = u44_stats[B_next]["c1^3_alpha^{d-3}"] - u44_stats[B]["c1^3_alpha^{d-3}"]
        deltas_u44.add(diff)
        assert diff < 0, f"Unexpected positive delta on U_{{4,4}}: {diff}"
        rF = u44.rk(F)
        if rF == 3:
            k_B = sum(1 for L in B if u44.rk(L) == 2 and L < F)
            assert k_B in (0, 1)
            assert diff == 4 * k_B - 8
        elif rF == 2:
            m_B = sum(1 for P in B if u44.rk(P) == 3 and F < P)
            assert m_B <= 2  # at most 2 planes contain L in U_{4,4}
            assert diff == 4 * m_B - 10
    assert deltas_u44 == {-10, -8, -6, -4, -2}

    # 2. Complete classification of ALL 4 isomorphism classes of loopless matroids at minimal parameters (r,|E|)=(4,5):
    #    (a) U_{4,5} (unique connected/irreducible): 118,314 building sets, 842,340 edges, 126,360 positive edges
    u45 = uniform_matroid(4, 5)
    assert _exhaustive_rk4_poset_reversal_counts(u45) == (118314, 842340, 126360)
    B0 = set(u45.minimal_building_set()) | {
        frozenset({1, 2, 3}),
        frozenset({1, 2, 4}),
        frozenset({1, 2, 5}),
    }
    B1 = B0 | {frozenset({1, 2})}
    assert u45.is_building_set(B0) and u45.is_building_set(B1)
    for meth in ("A", "B"):
        n0 = compute_all_chern_numbers(u45, list(B0), use_method=meth)
        n1 = compute_all_chern_numbers(u45, list(B1), use_method=meth)
        assert n0["c1^3"] == 40 and n1["c1^3"] == 42

    #    (b) U_{3,4} oplus U_{1,1} (simple, disconnected): 15,824 building sets, 96,088 edges, 7,488 positive edges
    u34_u11 = direct_sum_matroid(uniform_matroid(3, 4), uniform_matroid(1, 1), "U_{3,4}+U_{1,1}")
    assert _exhaustive_rk4_poset_reversal_counts(u34_u11) == (15824, 96088, 7488)
    B0_34 = set(u34_u11.minimal_building_set()) | {
        frozenset({1, 2, 5}),
        frozenset({1, 3, 5}),
        frozenset({1, 4, 5}),
    }
    B1_34 = B0_34 | {frozenset({1, 5})}
    assert u34_u11.is_building_set(B0_34) and u34_u11.is_building_set(B1_34)
    for meth in ("A", "B"):
        s0 = compute_all_chern_numbers(u34_u11, list(B0_34), use_method=meth)
        s1 = compute_all_chern_numbers(u34_u11, list(B1_34), use_method=meth)
        assert s0["c1^3"] == 32 and s1["c1^3"] == 34

    #    (c) U_{2,3} oplus U_{2,2} (simple, disconnected): 666 building sets, 2,615 edges, 81 positive edges
    u23_u22 = direct_sum_matroid(uniform_matroid(2, 3), uniform_matroid(2, 2), "U_{2,3}+U_{2,2}")
    assert _exhaustive_rk4_poset_reversal_counts(u23_u22) == (666, 2615, 81)
    bfs_b_23, bfs_e_23 = enumerate_all_building_sets(u23_u22)
    assert len(bfs_b_23) == 666 and len(bfs_e_23) == 2615
    B0_23 = set(u23_u22.minimal_building_set()) | {
        frozenset({1, 4, 5}),
        frozenset({2, 4, 5}),
        frozenset({3, 4, 5}),
    }
    B1_23 = B0_23 | {frozenset({4, 5})}
    assert u23_u22.is_building_set(B0_23) and u23_u22.is_building_set(B1_23)
    for meth in ("A", "B"):
        t0 = compute_all_chern_numbers(u23_u22, list(B0_23), use_method=meth)
        t1 = compute_all_chern_numbers(u23_u22, list(B1_23), use_method=meth)
        assert t0["c1^3"] == 30 and t1["c1^3"] == 32

    #    (d) U_{1,2} oplus U_{3,3} (non-simple with parallel pair {1,2}, L ~= L(U_{4,4})): 378 building sets, 1,368 edges, 0 reversals
    u12_u33 = nonsimple_u45_parallel_matroid()
    assert _exhaustive_rk4_poset_reversal_counts(u12_u33) == (378, 1368, 0)
    bfs_b_12, bfs_e_12 = enumerate_all_building_sets(u12_u33)
    assert len(bfs_b_12) == 378 and len(bfs_e_12) == 1368

    # 3. Non-realizable Vamos V_8: ALREADY from G_min, adjoining reducible central line {3, 4}
    #    increases c_1^3: 24 -> 26 across both engines!
    v8 = vamos_matroid()
    v8_min = set(v8.minimal_building_set())
    v8_plus = v8_min | {frozenset({3, 4})}
    assert v8.is_building_set(v8_plus)
    for meth in ("A", "B"):
        vn0 = compute_all_chern_numbers(v8, list(v8_min), use_method=meth)
        vn1 = compute_all_chern_numbers(v8, list(v8_plus), use_method=meth)
        assert vn0["c1^3"] == 24 and vn1["c1^3"] == 26

    # 4. Exceeding projective space (d+1)^3 = 64 on U_{4,n} at G_max: first happens at n = 10 (c_1^3 = 94)!
    for n in range(4, 12):
        un = uniform_matroid(4, n)
        st = codim3_flat_statistics(un, un.maximal_building_set())
        val = st["c1^3_alpha^{d-3}"]
        assert val == 64 - 10 * comb(n, 2) - 8 * comb(n, 3) + 12 * comb(n, 3)
        if n <= 9:
            assert val <= 64
        if n == 10:
            assert val == 94  # strictly > 64!
    u410 = uniform_matroid(4, 10)
    assert compute_all_chern_numbers(u410, u410.maximal_building_set(), use_method="A")["c1^3"] == 94
    assert compute_all_chern_numbers(u410, u410.maximal_building_set(), use_method="B")["c1^3"] == 94

    # 5. Exact Monotone Cone verification across d = 3, 4, 5, 6:
    expected_mu = {3: Fraction(5, 1), 4: Fraction(13, 3), 5: Fraction(4, 1), 6: Fraction(4, 1)}
    for d, mu_d in expected_mu.items():
        calc_mu = max(Fraction(4, 1), Fraction(3 * d + 1, d - 1))
        assert calc_mu == mu_d
        for k_B in (0, 1):
            assert (4 * k_B - 8) + 2 * mu_d >= 0
        for m_B in range(0, 10):
            assert (4 * m_B - (3 * d + 1)) + (d - 1) * mu_d >= 0

    # 6. Negative validation tests: looped matroids, invalid non-building sets, and bad use_method MUST raise ValueError!
    looped_m = Matroid("Looped_rk3", [1, 2, 3, 4], [{1, 2, 3}])  # element 4 is a loop!
    assert not looped_m.is_loopless()
    for bad_call in [
        lambda: looped_m.minimal_building_set(),
        lambda: looped_m.maximal_building_set(),
        lambda: ExactFYIntegrator(looped_m, [frozenset({1, 2, 3, 4})]),
        lambda: PullbackChainIntegrator(looped_m, [frozenset({1, 2, 3, 4})]),
    ]:
        raised = False
        try:
            bad_call()
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on looped matroid!"

    # Invalid subset on U_{4,4}: intersecting lines {1,2} and {2,3} without their join {1,2,3}
    bad_G = list(set(u44.minimal_building_set()) | {frozenset({1, 2}), frozenset({2, 3})})
    assert not u44.is_building_set(bad_G)
    for bad_call in [
        lambda: ExactFYIntegrator(u44, bad_G),
        lambda: PullbackChainIntegrator(u44, bad_G),
        lambda: codim3_flat_statistics(u44, bad_G),
        lambda: compute_all_chern_numbers(u44, u44.minimal_building_set(), use_method="INVALID"),
    ]:
        raised = False
        try:
            bad_call()
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on invalid building set or bad method!"

    print(
        "  -> PASSED (U_{4,4} [378/1,368], all four (4,5) loopless matroids [118,314 / 15,824 / 666 / 378], "
        "V_8, U_{4,10}, monotone cone, & negative ValueError guards verified)."
    )


# ==============================================================================
# TEST 5: Codimension-4 Monomial Dichotomy on U_{5,5} and U_{5,6} (Thm C Part 3)
# ==============================================================================

def test_5_codim4_monomial_dichotomy():
    print("[Test 5] Codimension-4 complete monomial dichotomy on U_{5,5} and U_{5,6} (Theorem C)...")
    # On U_{5,5}, verify witnesses of BOTH strictly positive and strictly negative one-step increments
    # for c_1^4, c_1^2*c_2, and c_2^2!
    u55 = uniform_matroid(5, 5)
    gmin_55 = set(u55.minimal_building_set())

    # Step A (ell = 2, rank 2): G_min -> G_min u {{1,2}}
    # Z_F = P^0 x X_{U_{3,3}, G_min} = P^2! N_1 = -alpha_{P^2}? Wait: compute exact numbers!
    B_step1 = gmin_55 | {frozenset({1, 2})}
    v0 = compute_all_chern_numbers(u55, list(gmin_55), use_method="A")
    v1 = compute_all_chern_numbers(u55, list(B_step1), use_method="A")
    # At G_min -> G_min u {{1,2}}, Z_F = P^2 with N_1 = 2h, N_2 = h^2, z_1 = 3h, z_2 = 3h^2:
    # By Theorem A (ell=2): Delta = (-113, -26, -4, +6, +3) (checking td_4: 113 - 104 - 12 + 6 - 3 = 0).
    assert v1["c1^4"] - v0["c1^4"] == -113
    assert v1["c1^2*c2"] - v0["c1^2*c2"] == -26
    assert v1["c2^2"] - v0["c2^2"] == -4
    assert v1["c1*c3"] - v0["c1*c3"] == 6
    assert v1["c4"] - v0["c4"] == 3

    # Step B on U_{5,5}: adjoining {1,2} after the five 4-flats and three 3-flats > {1,2}
    # already flips BOTH c1^4 and c2^2 to strictly POSITIVE!
    B_high = gmin_55 | {
        frozenset({1, 2, 3, 4}),
        frozenset({1, 2, 3, 5}),
        frozenset({1, 2, 4, 5}),
        frozenset({1, 3, 4, 5}),
        frozenset({2, 3, 4, 5}),
        frozenset({1, 2, 3}),
        frozenset({1, 2, 4}),
        frozenset({1, 2, 5}),
    }
    B_high_plus = B_high | {frozenset({1, 2})}
    assert u55.is_building_set(B_high) and u55.is_building_set(B_high_plus)
    vh0 = compute_all_chern_numbers(u55, list(B_high), use_method="A")
    vh1 = compute_all_chern_numbers(u55, list(B_high_plus), use_method="A")
    assert vh1["c1^4"] - vh0["c1^4"] > 0
    assert vh1["c2^2"] - vh0["c2^2"] > 0
    assert compute_all_chern_numbers(u55, list(B_high_plus), use_method="B") == vh1

    # Step C on U_{5,6}: adjoining F = {5, 6} after the six rank-4 flats {i, j, 5, 6} (1 <= i < j <= 4)
    # has Z_F = X_{U_{3,4}, G_max} = M_bar_{0,5} (with z_1^2 = 3, z_2 = H_{Z_F}(1) = 9), producing the exact
    # increment vector (+85, +10, +20, -6, +9) — OPPOSITE IN SIGN to Step A (-113, -26, -4, +6, +3)
    # on EVERY ONE of the four mixed monomials (c1^4, c1^2*c2, c2^2, c1*c3)!
    u56 = uniform_matroid(5, 6)
    gmin_56 = set(u56.minimal_building_set())
    six_4flats = {frozenset({i, j, 5, 6}) for i, j in combinations([1, 2, 3, 4], 2)}
    B_u56 = gmin_56 | six_4flats
    B_u56_plus = B_u56 | {frozenset({5, 6})}
    assert u56.is_building_set(B_u56) and u56.is_building_set(B_u56_plus)
    w0 = compute_all_chern_numbers(u56, list(B_u56), use_method="A")
    w1 = compute_all_chern_numbers(u56, list(B_u56_plus), use_method="A")
    assert w1["c1^4"] - w0["c1^4"] == 85
    assert w1["c1^2*c2"] - w0["c1^2*c2"] == 10
    assert w1["c2^2"] - w0["c2^2"] == 20
    assert w1["c1*c3"] - w0["c1*c3"] == -6
    assert w1["c4"] - w0["c4"] == 9
    assert compute_all_chern_numbers(u56, list(B_u56), use_method="B") == w0
    assert compute_all_chern_numbers(u56, list(B_u56_plus), use_method="B") == w1

    # Also verify ALL 6 rows of Table 2 (tab:codim4-benchmarks) by BOTH Method A and Method B!
    v8_u11 = direct_sum_matroid(vamos_matroid(), uniform_matroid(1, 1), "V_8+U_{1,1}")
    table2_rows = [
        (u55, "G_min", 6, (625, 250, 100, 50, 5)),
        (u55, "G_max", 31, (70, 100, 130, 120, 120)),
        (u56, "G_min", 7, (625, 250, 100, 50, 5)),
        (u56, "G_max", 57, (5, 50, 220, 130, 265)),
        (k33_matroid(), "G_min", 25, (-5, 106, 76, 122, 59)),
        (v8_u11, "G_min", 16, (224, 152, 96, 76, 28)),
    ]
    for M_t2, mode_t2, exp_g, (ec14, ec12c2, ec22, ec1c3, ec4) in table2_rows:
        G_t2 = M_t2.minimal_building_set() if mode_t2 == "G_min" else M_t2.maximal_building_set()
        assert len(G_t2) == exp_g
        exp_t2 = {"c1^4": ec14, "c1^2*c2": ec12c2, "c2^2": ec22, "c1*c3": ec1c3, "c4": ec4}
        assert compute_all_chern_numbers(M_t2, G_t2, use_method="A") == exp_t2
        assert compute_all_chern_numbers(M_t2, G_t2, use_method="B") == exp_t2
        assert -ec14 + 4 * ec12c2 + 3 * ec22 + ec1c3 - ec4 == 720

    print(
        "  -> PASSED (U_{5,5} & U_{5,6} certify +/- reversals on c1^4, c1^2*c2, c2^2, and c1*c3 "
        "[Delta(c1*c3)=+6 on U_{5,5} vs -6 on U_{5,6}], only c4 is monotone, + all 6 Table 2 rows dual-engine verified)."
    )


# ==============================================================================
# TEST 6: Sharp Reiman-Chern & Pure Chern-Number 3/2-Power Inequalities (Thm D)
# ==============================================================================

def test_6_reiman_and_pure_chern_inequalities():
    print("[Test 6] Zero-float polynomial verification of Reiman-Chern & pure 3/2-power bounds (Theorem D)...")
    u11 = uniform_matroid(1, 1)
    u33 = uniform_matroid(3, 3)
    test_pairs = [
        (uniform_matroid(4, 4), "G_min"),
        (uniform_matroid(4, 4), "G_max"),
        (uniform_matroid(4, 5), "G_max"),
        (uniform_matroid(4, 7), "G_max"),
        (uniform_matroid(4, 10), "G_max"),
        (uniform_matroid(4, 12), "G_max"),
        (braid_matroid_k5(), "G_min"),
        (braid_matroid_k5(), "G_max"),
        (ag32_matroid(), "G_min"),
        (ag32_matroid(), "G_max"),
        (pg32_matroid(), "G_min"),
        (fano_cone_c2_matroid(), "G_min"),
        (vamos_matroid(), "G_min"),
        (vamos_matroid(), "G_max"),
        (uniform_matroid(5, 6), "G_max"),
        (direct_sum_matroid(fano_cone_c2_matroid(), u11, "C_2+U_{1,1}"), "G_min"),
        (uniform_matroid(6, 7), "G_max"),
        (direct_sum_matroid(fano_matroid(), u33, "F_7+U_{3,3}"), "G_max"),
    ]

    for M, mode in test_pairs:
        G = M.minimal_building_set() if mode == "G_min" else M.maximal_building_set()
        d = M.rank_val - 1
        st = codim3_flat_statistics(M, G)
        n2, n3, I23 = st["n2"], st["n3"], st["I23"]
        c13 = st["c1^3_alpha^{d-3}"]
        c3 = st["c3_alpha^{d-3}"]

        # 1. Primal & Dual K_{2,2}-free Reiman polynomial bounds:
        primal_lhs = I23 * (I23 - n2)
        primal_rhs = n2 * n3 * (n3 - 1)
        dual_lhs = I23 * (I23 - n3)
        dual_rhs = n3 * n2 * (n2 - 1)
        assert primal_lhs <= primal_rhs, f"Primal Reiman failed on {M.name}"
        assert dual_lhs <= dual_rhs, f"Dual Reiman failed on {M.name}"

        # 2. Squared Reiman-Chern inequality:
        #    c13 - ((d+1)^3 - (3d-1)n2 - 8n3) = 2 * (2*I23 - n2) <= 2 * sqrt(n2^2 + 4 n2 n3 (n3-1))
        shifted = c13 - ((d + 1) ** 3 - (3 * d - 1) * n2 - 8 * n3)
        assert shifted == 2 * (2 * I23 - n2)
        if shifted >= 0:
            assert shifted * shifted <= 4 * (n2 * n2 + 4 * n2 * n3 * (n3 - 1))

        # 3. Pure Chern-number 3/2-power inequality in exact rational polynomial form:
        #    If c13 > (d+1)^3, then (c13 - (d+1)^3)^2 < C_d^2 * (c3 - C(d+1, 3))^3
        delta_c13 = c13 - (d + 1) ** 3
        delta_c3 = c3 - comb(d + 1, 3)
        C_d_sq = Fraction(16, (d + 1) ** 3) if d in (3, 4) else Fraction(32, 27 * (d - 1) ** 2)
        if delta_c13 >= 0:
            lhs_sq = Fraction(delta_c13 * delta_c13, 1)
            rhs_cb = C_d_sq * Fraction(delta_c3 ** 3, 1)
            if n2 == 0 and n3 == 0:
                assert lhs_sq == rhs_cb == 0
            else:
                assert lhs_sq < rhs_cb, f"Strict pure Chern inequality failed on {M.name}"

    # 4. Exact Steiner equality checks on (U_{4,4}, G_max), (PG(3,2), G_min), and (C_2, G_min):
    for M_eq, mode_eq, expect_dual_eq in [
        (uniform_matroid(4, 4), "G_max", False),  # 2-(4, 2, 1): n2=6, n3=4, I23=12
        (pg32_matroid(), "G_min", False),         # 2-(15, 3, 1): n2=35, n3=15, I23=105
        (fano_cone_c2_matroid(), "G_min", True),  # symmetric 2-(7, 3, 1): n2=7, n3=7, I23=21
    ]:
        G_eq = M_eq.minimal_building_set() if mode_eq == "G_min" else M_eq.maximal_building_set()
        st = codim3_flat_statistics(M_eq, G_eq)
        n2, n3, I23 = st["n2"], st["n3"], st["I23"]
        assert I23 * (I23 - n2) == n2 * n3 * (n3 - 1)
        if expect_dual_eq:
            assert I23 * (I23 - n3) == n3 * n2 * (n2 - 1)

    # 4b. Live finite-field GF(2^17)^4 construction & dual-engine Chow integration of partially doubled
    #     Fano cones C_{2,m} for m in {1, 3, 5, 7} (Proposition 6.2) and direct-sum rank-5/rank-6 cones:
    for m_val in (1, 3, 5, 7):
        M_cm = c_qm_cone_matroid(m_val)
        assert M_cm.is_loopless() and M_cm.rank_val == 4 and len(M_cm.E) == 8 + m_val
        G_cm = M_cm.minimal_building_set()
        st_cm = codim3_flat_statistics(M_cm, G_cm)
        assert (st_cm["n2"], st_cm["n3"], st_cm["I23"]) == (m_val, 7, 3 * m_val)
        exp_cm = {"c1^3": 8 + 2 * m_val, "c1*c2": 24, "c3": 18 + 2 * m_val}
        assert compute_all_chern_numbers(M_cm, G_cm, use_method="A") == exp_cm
        assert compute_all_chern_numbers(M_cm, G_cm, use_method="B") == exp_cm
        # Primal & dual Reiman bounds hold on the live matroid flat lattice:
        assert st_cm["I23"] * (st_cm["I23"] - m_val) <= m_val * 7 * 6
        assert st_cm["I23"] * (st_cm["I23"] - 7) <= 7 * m_val * (m_val - 1)

    # Also verify live rank-5 (d = 4) and rank-6 (d = 5) direct-sum partially doubled cones C_{2,3} + U_{d-3,d-3}:
    c23 = c_qm_cone_matroid(3)
    for extra_rk in (1, 2):
        M_ext = direct_sum_matroid(c23, uniform_matroid(extra_rk, extra_rk), f"C_{{2,3}}+U_{{{extra_rk},{extra_rk}}}")
        G_ext = M_ext.minimal_building_set()
        d_ext = M_ext.rank_val - 1
        st_ext = codim3_flat_statistics(M_ext, G_ext)
        assert (st_ext["n2"], st_ext["n3"], st_ext["I23"]) == (3, 7, 9)
        ring_ext_A = ExactFYIntegrator(M_ext, G_ext)
        c_ext_A = ring_ext_A.chern_classes_tangent()
        ap_A = ring_ext_A.pow_poly(ring_ext_A.alpha(), d_ext - 3)
        assert int(ring_ext_A.integral(ring_ext_A.mul(ring_ext_A.pow_poly(c_ext_A[1], 3), ap_A))) == st_ext["c1^3_alpha^{d-3}"]
        assert int(ring_ext_A.integral(ring_ext_A.mul(c_ext_A[3], ap_A))) == st_ext["c3_alpha^{d-3}"]
        ring_ext_B = PullbackChainIntegrator(M_ext, G_ext)
        c_ext_B = ring_ext_B.chern_classes_tangent()
        ap_B = ring_ext_B.pow_poly(ring_ext_B.alpha(), d_ext - 3)
        assert int(ring_ext_B.integral(ring_ext_B.mul(ring_ext_B.pow_poly(c_ext_B[1], 3), ap_B))) == st_ext["c1^3_alpha^{d-3}"]
        assert int(ring_ext_B.integral(ring_ext_B.mul(c_ext_B[3], ap_B))) == st_ext["c3_alpha^{d-3}"]

    # 5. Algebraic/Exhaustive verification over integer grid (n2, n3) in [0..120]^2 across d = 3, 4, 5, 6
    #    and exact d=3 positivity threshold (c1^3 > 64 => n2 >= 16, n3 >= 17, c3 >= 72):
    min_pos_n2, min_pos_n3, min_pos_c3 = 999, 999, 999
    for d in (3, 4, 5, 6):
        C_d_sq = Fraction(16, (d + 1) ** 3) if d in (3, 4) else Fraction(32, 27 * (d - 1) ** 2)
        for n2 in range(0, 121):
            for n3 in range(0, 121):
                if n2 == 0 and n3 == 0:
                    continue
                # Find exact integer max I23 satisfying BOTH primal & dual Reiman bounds:
                # Binary search I23 in [0, n2 * n3]
                lo, hi = 0, n2 * n3
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if mid * (mid - n2) <= n2 * n3 * (n3 - 1) and mid * (mid - n3) <= n3 * n2 * (n2 - 1):
                        lo = mid
                    else:
                        hi = mid - 1
                I_max = lo
                delta_c13 = -(3 * d + 1) * n2 - 8 * n3 + 4 * I_max
                delta_c3 = (d - 1) * n2 + 2 * n3
                if delta_c13 > 0:
                    assert Fraction(delta_c13 ** 2, 1) < C_d_sq * Fraction(delta_c3 ** 3, 1)
                    if d == 3:
                        min_pos_n2 = min(min_pos_n2, n2)
                        min_pos_n3 = min(min_pos_n3, n3)
                        min_pos_c3 = min(min_pos_c3, 4 + delta_c3)

    assert min_pos_n2 == 16 and min_pos_n3 == 17 and min_pos_c3 == 72

    # 6. Asymptotic sharpness of C_d along projective cones C_q (d in {3,4}) and partially doubled
    #    projective cones C_{q, m} oplus U_{d-3, d-3} (d >= 5, with m = floor((4/(d-1)) * (q^2+q+1))):
    #    For C_{q, m} at G_min: n2 = m, n3 = N = q^2 + q + 1, and I23 = m * (q + 1).
    for d in (3, 4):
        C_d_sq = Fraction(16, (d + 1) ** 3)
        q = 65536  # 2^16
        N = q * q + q + 1
        I23 = N * (q + 1)
        dc13 = -(3 * d + 1) * N - 8 * N + 4 * I23
        dc3 = (d + 1) * N
        ratio = Fraction(dc13 * dc13, dc3 ** 3)
        assert ratio < C_d_sq and (C_d_sq - ratio) < Fraction(1, 10000)

    for d in (5, 6, 7, 8, 10):
        C_d_sq = Fraction(32, 27 * (d - 1) ** 2)
        q = 65536  # 2^16
        N = q * q + q + 1
        m = (4 * N) // (d - 1)
        assert 1 <= m <= N
        I23 = m * (q + 1)
        # Verify both primal and dual Reiman bounds hold on (n2=m, n3=N, I23=m*(q+1)):
        assert I23 * (I23 - m) <= m * N * (N - 1)
        assert I23 * (I23 - N) <= N * m * (m - 1)
        dc13 = -(3 * d + 1) * m - 8 * N + 4 * I23
        dc3 = (d - 1) * m + 2 * N
        assert dc13 > 0
        ratio = Fraction(dc13 * dc13, dc3 ** 3)
        assert ratio < C_d_sq and (C_d_sq - ratio) < Fraction(1, 10000)

    print("  -> PASSED (All Reiman-Chern & pure 3/2-power polynomial inequalities and Steiner/cone sharpness verified).")


def run_all():
    print("=========================================================================")
    print("  MATROID BUILDING-SET HIGHER CHERN NUMBERS — EXACT VERIFICATION SUITE")
    print("=========================================================================")
    test_1_dual_integrators_and_hrr_todd()
    test_2_symbolic_pushforward_calculus()
    test_3_codim3_closed_forms_and_cubic_table()
    test_4_monotonicity_reversals_and_cone()
    test_5_codim4_monomial_dichotomy()
    test_6_reiman_and_pure_chern_inequalities()
    print("=========================================================================")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    run_all()
