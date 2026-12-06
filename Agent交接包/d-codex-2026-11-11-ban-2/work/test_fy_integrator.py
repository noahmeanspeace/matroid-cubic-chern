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
from collections import defaultdict
from math import comb

class ExactFYIntegrator:
    """
    Method A: Exact Feichtner-Yuzvinsky Chow Ring A(M, G) algebra & top-degree integrator
    via FY04 Theorem 2 Gröbner basis reduction in variables y_F (F in G, with y_E = -alpha).
    Zero floating-point arithmetic (pure int / Fraction).
    """
    def __init__(self, M: Matroid, G: list):
        self.M = M
        self.E = M.E
        self.r = M.rank_val
        self.d = self.r - 1
        # Order G by non-decreasing rank, with E last
        self.G = sorted(set(G), key=lambda f: (M.rk(f), len(f), tuple(sorted(f))))
        assert self.G[-1] == self.E, "Building set G must contain top flat E"
        self.n_vars = len(self.G)
        self.idx_of = {F: i for i, F in enumerate(self.G)}
        self.rk_idx = [M.rk(F) for F in self.G]
        self.e_idx = self.n_vars - 1

        # Precompute strict containment poset on indices 0 .. n_vars-1
        self.strict_sup = [
            [j for j in range(i + 1, self.n_vars) if self.G[i] < self.G[j]]
            for i in range(self.n_vars)
        ]
        self.strict_sub = [
            set(j for j in range(0, i) if self.G[j] < self.G[i])
            for i in range(self.n_vars)
        ]
        self.comparable = [
            [
                (self.G[i] <= self.G[j]) or (self.G[j] <= self.G[i])
                for j in range(self.n_vars)
            ]
            for i in range(self.n_vars)
        ]
        self.G_set = set(self.G)
        self._nested_cache = {}
        self._reduce_cache = {}

    def is_nested_support(self, supp: tuple) -> bool:
        """Check if tuple of sorted variable indices supp is G-nested (note E = e_idx is comparable to all)."""
        res = self._nested_cache.get(supp)
        if res is not None:
            return res
        proper = [i for i in supp if i != self.e_idx]
        k = len(proper)
        if k <= 1:
            self._nested_cache[supp] = True
            return True

        def check_cliques(pos, clique):
            if len(clique) >= 2:
                u = set()
                for c in clique:
                    u |= self.G[c]
                if self.M.closure(u) in self.G_set:
                    return False
            for nxt in range(pos, k):
                v = proper[nxt]
                if all(not self.comparable[v][c] for c in clique):
                    if not check_cliques(nxt + 1, clique + [v]):
                        return False
            return True

        ans = check_cliques(0, [])
        self._nested_cache[supp] = ans
        return ans

    def reduce_monomial(self, mon: tuple) -> dict:
        """
        Reduce a monomial represented as sorted tuple of (var_idx, exp) with exp > 0
        into a dict {basis_monomial: int_coeff} in the FY standard monomial basis!
        """
        res = self._reduce_cache.get(mon)
        if res is not None:
            return res

        supp = tuple(i for i, _ in mon)
        if not self.is_nested_support(supp):
            self._reduce_cache[mon] = {}
            return {}

        # Check FY exponent bounds from smallest flat (smallest index) upwards
        for pos, (i, exp_i) in enumerate(mon):
            # Find maximal elements of supp strictly below i
            below = [j for j, _ in mon[:pos] if j in self.strict_sub[i]]
            # Maximal elements among `below`:
            max_below = [
                j for j in below
                if not any((j != k and j in self.strict_sub[k]) for k in below)
            ]
            rk_join_below = sum(self.rk_idx[j] for j in max_below)
            bound = self.rk_idx[i] - rk_join_below
            if exp_i >= bound:
                # Apply FY Gröbner relation at i with lower support max_below:
                # y_i^bound * prod_{j in max_below} y_j == - prod_{j in max_below} y_j * sum_{t=0}^{bound-1} C(bound, t) y_i^t * (sum_{h > i} y_h)^{bound - t}
                rem_exp_i = exp_i - bound
                sup_i = self.strict_sup[i]
                if not sup_i:
                    # e.g. i == e_idx and exp_i >= r - rk_join_below -> 0!
                    self._reduce_cache[mon] = {}
                    return {}

                # Base dictionary of exponents excluding bound from i
                base_dict = dict(mon)
                if rem_exp_i == 0:
                    del base_dict[i]
                else:
                    base_dict[i] = rem_exp_i

                # Expand (sum_{h in sup_i} y_h)^m as polynomial
                out = defaultdict(int)
                for t in range(bound):
                    binom_bt = comb(bound, t)
                    m_pow = bound - t
                    # Expand (sum_{h in sup_i} y_h)^m_pow
                    poly_sup = {(): 1}
                    for _ in range(m_pow):
                        nxt_poly = defaultdict(int)
                        for m_tup, c_val in poly_sup.items():
                            m_d = dict(m_tup)
                            for h in sup_i:
                                m_d2 = dict(m_d)
                                m_d2[h] = m_d2.get(h, 0) + 1
                                nxt_poly[tuple(sorted(m_d2.items()))] += c_val
                        poly_sup = nxt_poly

                    for sup_mon, sup_c in poly_sup.items():
                        merged = dict(base_dict)
                        if t > 0:
                            merged[i] = merged.get(i, 0) + t
                        for h, eh in sup_mon:
                            merged[h] = merged.get(h, 0) + eh
                        new_mon = tuple(sorted(merged.items()))
                        red_sub = self.reduce_monomial(new_mon)
                        factor = -binom_bt * sup_c
                        for b_mon, b_c in red_sub.items():
                            out[b_mon] += factor * b_c

                final_out = {k: v for k, v in out.items() if v != 0}
                self._reduce_cache[mon] = final_out
                return final_out

        # Already an FY standard basis monomial!
        final_out = {mon: 1}
        self._reduce_cache[mon] = final_out
        return final_out

    # Truncated Chow ring polynomial arithmetic up to degree d
    def zero(self):
        return {}

    def one(self):
        return {(): Fraction(1)}

    def gen_x(self, F):
        i = self.idx_of[F]
        assert i != self.e_idx
        return self._reduce_poly({((i, 1),): Fraction(1)})

    def alpha(self):
        # y_E = -alpha => alpha = -y_E
        if self.d == 0:
            return {}
        return {((self.e_idx, 1),): Fraction(-1)}

    def _reduce_poly(self, p: dict) -> dict:
        out = defaultdict(Fraction)
        for mon, coeff in p.items():
            if coeff == 0:
                continue
            deg = sum(e for _, e in mon)
            if deg > self.d:
                continue
            for b_mon, b_c in self.reduce_monomial(mon).items():
                out[b_mon] += coeff * b_c
        return {k: v for k, v in out.items() if v != 0}

    def add(self, p1: dict, p2: dict, scale2=Fraction(1)) -> dict:
        out = defaultdict(Fraction, p1)
        for m, c in p2.items():
            out[m] += scale2 * c
        return {k: v for k, v in out.items() if v != 0}

    def mul(self, p1: dict, p2: dict) -> dict:
        raw = defaultdict(Fraction)
        for m1, c1 in p1.items():
            d1 = sum(e for _, e in m1)
            for m2, c2 in p2.items():
                d2 = sum(e for _, e in m2)
                if d1 + d2 > self.d:
                    continue
                merged = dict(m1)
                for k, e in m2:
                    merged[k] = merged.get(k, 0) + e
                raw[tuple(sorted(merged.items()))] += c1 * c2
        return self._reduce_poly(raw)

    def inv_one_plus(self, u: dict) -> dict:
        """Compute (1 + u)^{-1} in A(M, G) where u has zero constant term."""
        assert () not in u
        res = self.one()
        cur = {k: -v for k, v in u.items()}  # -u
        pow_u = dict(cur)
        for _ in range(1, self.d + 1):
            if not pow_u:
                break
            res = self.add(res, pow_u)
            pow_u = self.mul(pow_u, cur)
        return res

    def pow_poly(self, p: dict, k: int) -> dict:
        res = self.one()
        base = dict(p)
        e = k
        while e > 0:
            if e & 1:
                res = self.mul(res, base)
            e >>= 1
            if e > 0:
                base = self.mul(base, base)
        return res

    def integral(self, p: dict) -> Fraction:
        """Extract degree map int_{M, G} p. Since y_E = -alpha and int alpha^d = 1, int y_E^d = (-1)^d."""
        if self.d == 0:
            return p.get((), Fraction(0))
        top_mon = ((self.e_idx, self.d),)
        c = p.get(top_mon, Fraction(0))
        return c * ((-1) ** self.d)

    def total_chern_tangent(self) -> dict:
        """Compute total Chern class c(T_{M, G}) in A(M, G) using Cheng's formula (3.5)."""
        a = self.alpha()
        one_p_a = self.add(self.one(), a)
        cT = self.pow_poly(one_p_a, self.r)
        for F in self.G:
            if F == self.E:
                continue
            xF = self.gen_x(F)
            # theta_F^G = alpha - sum_{F <= H < E} x_H
            theta = dict(a)
            iF = self.idx_of[F]
            theta = self.add(theta, xF, Fraction(-1))
            for idxH in self.strict_sup[iF]:
                if idxH != self.e_idx:
                    theta = self.add(theta, self.gen_x(self.G[idxH]), Fraction(-1))
            # factor = (1 + xF) * ((1 + theta) / (1 + theta + xF))^{rk(F)}
            num = self.add(self.one(), theta)
            den_u = self.add(theta, xF)
            ratio = self.mul(num, self.inv_one_plus(den_u))
            fac = self.mul(self.add(self.one(), xF), self.pow_poly(ratio, self.M.rk(F)))
            cT = self.mul(cT, fac)
        return cT

    def chern_part(self, cT: dict, k: int) -> dict:
        return {m: v for m, v in cT.items() if sum(e for _, e in m) == k}

    def chow_polynomial(self) -> list:
        """Enumerate all FY standard monomials to compute exact Betti numbers dim A^p(M, G)."""
        betti = [0] * (self.d + 1)
        betti[0] = 1
        # Enumerate nested subsets of G (including E)
        # Wait: nested subsets of proper_G union optional E
        proper_indices = list(range(self.e_idx))
        nested_sets = [()]
        by_sz = {0: [()]}
        for sz in range(1, self.r):
            cur = []
            for prev in by_sz[sz - 1]:
                st = prev[-1] + 1 if prev else 0
                for nxt in range(st, self.e_idx):
                    cand = prev + (nxt,)
                    if self.is_nested_support(cand):
                        cur.append(cand)
            by_sz[sz] = cur
            nested_sets.extend(cur)

        all_nested = list(nested_sets) + [s + (self.e_idx,) for s in nested_sets]
        for supp in all_nested:
            if not supp:
                continue
            # For each i in supp, max exponent is bound_i - 1, min exponent is 1
            bounds = []
            valid = True
            for pos, i in enumerate(supp):
                below = [j for j in supp[:pos] if j in self.strict_sub[i]]
                max_below = [
                    j for j in below
                    if not any((j != k and j in self.strict_sub[k]) for k in below)
                ]
                b = self.rk_idx[i] - sum(self.rk_idx[j] for j in max_below) - 1
                if b < 1:
                    valid = False
                    break
                bounds.append(b)
            if not valid:
                continue
            # Convolve polynomial prod_{b in bounds} (t + t^2 + ... + t^b)
            poly = [1]
            for b in bounds:
                nxt = [0] * (len(poly) + b)
                for deg_p, cnt in enumerate(poly):
                    if cnt:
                        for e in range(1, b + 1):
                            nxt[deg_p + e] += cnt
                poly = nxt
            for deg_p, cnt in enumerate(poly):
                if 1 <= deg_p <= self.d:
                    betti[deg_p] += cnt
        return betti

def test_all():
    for M in [uniform_matroid(3, 5), fano_matroid(), uniform_matroid(4, 6), vamos_matroid()]:
        for label, G in [("G_min", M.minimal_building_set()), ("G_max", M.maximal_building_set())]:
            ring = ExactFYIntegrator(M, G)
            a = ring.alpha()
            # Check linear relation: sum_{F ni e} x_F == alpha for every e in E!
            for e in M.E:
                s = ring.zero()
                for F in G:
                    if F != M.E and e in F:
                        s = ring.add(s, ring.gen_x(F))
                assert s == a, f"Linear relation failed on {M.name} {label} for e={e}: {s} vs {a}"

            cT = ring.total_chern_tangent()
            betti = ring.chow_polynomial()
            c_top = ring.integral(ring.chern_part(cT, ring.d))
            assert c_top == sum(betti), f"Top Chern mismatch: {c_top} vs {sum(betti)}"

            # Check MY defect
            c1 = ring.chern_part(cT, 1)
            c2 = ring.chern_part(cT, 2)
            a_dm2 = ring.pow_poly(a, ring.d - 2)
            i_c1sq = ring.integral(ring.mul(ring.mul(c1, c1), a_dm2))
            i_c2 = ring.integral(ring.mul(c2, a_dm2))
            n2 = sum(1 for F in G if F != M.E and M.rk(F) == 2)
            my_diff = ring.d * i_c1sq - 2 * (ring.d + 1) * i_c2
            assert my_diff == -(3 * ring.d + 2) * n2, f"MY mismatch: {my_diff}"

            if ring.d == 2:
                print(f"{M.name} [{label}]: betti={betti}, c1^2={i_c1sq}, c2={i_c2}")
            elif ring.d == 3:
                c3 = ring.chern_part(cT, 3)
                ic13 = ring.integral(ring.pow_poly(c1, 3))
                ic1c2 = ring.integral(ring.mul(c1, c2))
                ic3 = ring.integral(c3)
                # Todd_3 = c1*c2 / 24 -> must equal 1 (= chi(O))!!
                assert ic1c2 == 24, f"Td_3 failed! c1*c2 = {ic1c2} != 24!!"
                print(f"{M.name} [{label}]: betti={betti}, c1^3={ic13}, c1*c2={ic1c2}, c3={ic3}")

if __name__ == "__main__":
    test_all()
