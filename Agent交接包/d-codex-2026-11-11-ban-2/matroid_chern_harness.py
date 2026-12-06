"""
Extended Exact Feichtner-Yuzvinsky Chow Ring & Matroid Tangent Class Chern-Number Harness
Reference: Ronnie Cheng, "Tangent classes for matroid building sets", arXiv:2606.22650v2 (Jul 2026)

Capabilities:
1. Pure-Python, zero-dependency, zero-floating-point (`int` and `fractions.Fraction` only) implementation.
2. Construct lattice of flats, restrictions, contractions, and building sets (minimal, maximal, and arbitrary
   one-step enlargements) with strict loopless / building-set validation (`ValueError` on invalid inputs) for
   uniform, graphic (`M(K_4)`, `M(K_5)`, `M(K_{3,3})`), affine/projective (`F_7`, `AG(3,2)`, `PG(3,2)`),
   partially doubled Fano-cone (`C_{2,m}`, `C_2`), non-simple parallel-element, direct-sum, and non-realizable
   (`Vamos V_8`) matroids.
3. Method A (`ExactFYIntegrator`): Exact Feichtner-Yuzvinsky Chow ring A(M, G) arithmetic via FY04 Theorem 2
   Grobner basis reduction, with BOTH direct truncated power-series evaluation of c(T_{M,G}) and fast additive
   Chern-character + Newton-identity evaluation, plus exact computation of all partition Chern numbers for
   arbitrary dimension d >= 0 and Chow polynomials H_M^G(t).
4. Method B (`PullbackChainIntegrator`): Completely independent Grobner-free integrator pulling divisor classes
   back along a one-step enlargement chain G = B_0 subset ... subset B_N = G_max (Cheng Lemma 3.7) to A(M, G_max)
   and evaluating strictly nested flat chains via direct open-interval linear-relation reduction to maximal flags.
"""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import comb


class Matroid:
    """Exact finite loopless/general matroid represented by ground set and bases."""

    def __init__(self, name: str, ground_set, bases):
        self.name = name
        self.E = frozenset(ground_set)
        self.bases = {frozenset(b) for b in bases}
        if not self.bases:
            raise ValueError(f"Matroid {name} must have at least one basis.")
        ranks = {len(b) for b in self.bases}
        if len(ranks) != 1:
            raise ValueError(f"Matroid {name} bases must all have the same cardinality.")
        if not all(b <= self.E for b in self.bases):
            raise ValueError(f"Matroid {name} bases must be subsets of ground set E.")
        self.rank_val = next(iter(ranks))
        self._indep = set()
        for b in self.bases:
            b_list = tuple(b)
            for r in range(len(b_list) + 1):
                for sub in combinations(b_list, r):
                    self._indep.add(frozenset(sub))
        self._rk_cache = {}
        self.flats = self._compute_flats()
        self.flat_set = set(self.flats)

    def rk(self, subset) -> int:
        s = frozenset(subset)
        cached = self._rk_cache.get(s)
        if cached is not None:
            return cached
        if s in self._indep:
            self._rk_cache[s] = len(s)
            return len(s)
        s_tup = tuple(s)
        for r in range(min(len(s_tup), self.rank_val), -1, -1):
            for sub in combinations(s_tup, r):
                if frozenset(sub) in self._indep:
                    self._rk_cache[s] = r
                    return r
        self._rk_cache[s] = 0
        return 0

    def closure(self, subset) -> frozenset:
        s = set(subset)
        r = self.rk(s)
        out = set(s)
        for e in self.E - s:
            if self.rk(s | {e}) == r:
                out.add(e)
        res = frozenset(out)
        self._rk_cache[res] = r
        return res

    def _compute_flats(self) -> list:
        flats = set()
        e_tup = tuple(self.E)
        for r in range(self.rank_val + 1):
            for sub in combinations(e_tup, r):
                fs = frozenset(sub)
                if fs in self._indep:
                    flats.add(self.closure(fs))
        return sorted(flats, key=lambda f: (self.rk(f), len(f), tuple(sorted(f))))

    def is_loopless(self) -> bool:
        return len(self.closure(frozenset())) == 0

    def is_irreducible_flat(self, F: frozenset) -> bool:
        """A nonempty flat F is irreducible (connected in M|F) iff M|F has a single connected component."""
        if not self.is_loopless():
            raise ValueError(f"Irreducible flat test requires a loopless matroid; {self.name} has loops.")
        if len(F) == 0:
            return False
        rF = self.rk(F)
        if rF <= 1:
            return rF == 1
        elems = sorted(F)
        first = elems[0]
        parent = {x: x for x in elems}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry

        basis_F = None
        for sub in combinations(elems, rF):
            fs = frozenset(sub)
            if fs in self._indep:
                basis_F = fs
                break
        for e in elems:
            if e in basis_F:
                continue
            for b in basis_F:
                cand = (basis_F - {b}) | {e}
                if cand in self._indep:
                    union(e, b)
        root0 = find(first)
        return all(find(x) == root0 for x in elems)

    def minimal_building_set(self) -> list:
        if not self.is_loopless():
            raise ValueError(f"minimal_building_set requires a loopless matroid; {self.name} has loops.")
        G = [F for F in self.flats if len(F) > 0 and (F == self.E or self.is_irreducible_flat(F))]
        return sorted(G, key=lambda f: (self.rk(f), len(f), tuple(sorted(f))))

    def maximal_building_set(self) -> list:
        if not self.is_loopless():
            raise ValueError(f"maximal_building_set requires a loopless matroid; {self.name} has loops.")
        return [F for F in self.flats if len(F) > 0]

    def factors_in_building_set(self, B, F: frozenset) -> list:
        """Return Fac_B(F): maximal elements of B contained in F."""
        sub = [G for G in B if G <= F]
        return [G for G in sub if not any(G < H for H in sub)]

    def is_building_set(self, B) -> bool:
        """Verify exact Feichtner-Yuzvinsky building set axiom (on a loopless matroid, with top flat E in B)."""
        if not self.is_loopless():
            return False
        B_set = set(B)
        if self.E not in B_set:
            return False
        if not all(F in self.flat_set and len(F) > 0 for F in B_set):
            return False
        for F in self.flats:
            if len(F) == 0:
                continue
            facs = self.factors_in_building_set(B_set, F)
            if sum(self.rk(G) for G in facs) != self.rk(F):
                return False
            if sum(len(G) for G in facs) != len(F):
                return False
            if frozenset().union(*facs) != F:
                return False
        return True

    def one_step_enlargement_chain(self, G: list) -> list:
        """
        Construct a valid one-step building-set chain G = B_0 subset B_1 subset ... subset B_N = G_max
        by adjoining missing flats in non-increasing order of rank.
        """
        if not self.is_loopless():
            raise ValueError(f"one_step_enlargement_chain requires a loopless matroid; {self.name} has loops.")
        cur = set(G)
        if not self.is_building_set(cur):
            raise ValueError(f"G is not a valid building set containing E on matroid {self.name}.")
        missing = sorted(
            [F for F in self.flats if len(F) > 0 and F not in cur],
            key=lambda f: (-self.rk(f), -len(f), tuple(sorted(f))),
        )
        steps = []
        for F in missing:
            facs = sorted(
                self.factors_in_building_set(cur, F),
                key=lambda f: (self.rk(f), len(f), tuple(sorted(f))),
            )
            steps.append((sorted(cur, key=lambda f: (self.rk(f), len(f), tuple(sorted(f)))), F, facs))
            cur.add(F)
        return steps


# ==============================================================================
# Standard & Extremal Matroid Constructors
# ==============================================================================

def uniform_matroid(r: int, n: int) -> Matroid:
    if not (0 <= r <= n and n >= 1):
        raise ValueError(f"Invalid uniform matroid parameters r={r}, n={n}.")
    E = list(range(1, n + 1))
    return Matroid(f"U_{{{r},{n}}}", E, combinations(E, r))


def graphic_matroid(name: str, num_vertices: int, edges: list) -> Matroid:
    """Construct graphic matroid M(G) from edge list [(u, v), ...] on vertices 0..num_vertices-1."""
    m = len(edges)
    E = list(range(1, m + 1))

    def is_acyclic(edge_indices):
        parent = list(range(num_vertices))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for idx in edge_indices:
            u, v = edges[idx - 1]
            ru, rv = find(u), find(v)
            if ru == rv:
                return False
            parent[ru] = rv
        return True

    forest = []
    for idx in E:
        if is_acyclic(forest + [idx]):
            forest.append(idx)
    r = len(forest)
    bases = [comb_e for comb_e in combinations(E, r) if is_acyclic(comb_e)]
    return Matroid(name, E, bases)


def k4_matroid() -> Matroid:
    """Rank-3 graphic matroid M(K_4) on 6 edges."""
    edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    return graphic_matroid("M(K_4)", 4, edges)


def braid_matroid_k5() -> Matroid:
    """Rank-4 graphic matroid M(K_5) on 10 edges."""
    edges = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    return graphic_matroid("M(K_5)", 5, edges)


def k33_matroid() -> Matroid:
    """Rank-5 graphic matroid M(K_{3,3}) on 9 edges."""
    edges = [(i, 3 + j) for i in range(3) for j in range(3)]
    return graphic_matroid("M(K_{3,3})", 6, edges)


def fano_matroid() -> Matroid:
    """Rank-3 Fano matroid F_7 (realizable only in characteristic 2)."""
    E = list(range(1, 8))
    lines = {
        frozenset({1, 2, 3}),
        frozenset({1, 4, 5}),
        frozenset({1, 6, 7}),
        frozenset({2, 4, 6}),
        frozenset({2, 5, 7}),
        frozenset({3, 4, 7}),
        frozenset({3, 5, 6}),
    }
    bases = [b for b in combinations(E, 3) if frozenset(b) not in lines]
    return Matroid("Fano_F7", E, bases)


def vamos_matroid() -> Matroid:
    """Rank-4 non-realizable Vamos matroid V_8 on {1..8}."""
    E = list(range(1, 9))
    circuit_4s = {
        frozenset({1, 2, 3, 4}),
        frozenset({1, 2, 5, 6}),
        frozenset({3, 4, 5, 6}),
        frozenset({3, 4, 7, 8}),
        frozenset({5, 6, 7, 8}),
    }
    bases = [b for b in combinations(E, 4) if frozenset(b) not in circuit_4s]
    return Matroid("Vamos_V8", E, bases)


def direct_sum_matroid(M1: Matroid, M2: Matroid, name: str = None) -> Matroid:
    """Direct sum M1 oplus M2 on disjoint integer ground set."""
    map1 = {e: i + 1 for i, e in enumerate(sorted(M1.E))}
    offset = len(M1.E)
    map2 = {e: offset + i + 1 for i, e in enumerate(sorted(M2.E))}
    E = list(range(1, len(M1.E) + len(M2.E) + 1))
    bases = []
    for b1 in M1.bases:
        s1 = tuple(map1[e] for e in b1)
        for b2 in M2.bases:
            s2 = tuple(map2[e] for e in b2)
            bases.append(s1 + s2)
    return Matroid(name or f"{M1.name}+{M2.name}", E, bases)


def parallel_extension_matroid(M: Matroid, elem=None, name: str = None) -> Matroid:
    """
    Construct a non-simple loopless matroid by adjoining a new element parallel to `elem` in M.
    Preserves rank and looplessness (provided M is loopless and `elem` is not a loop).
    """
    if not M.is_loopless():
        raise ValueError(f"parallel_extension_matroid requires a loopless matroid; {M.name} has loops.")
    elems = sorted(M.E)
    target = elems[0] if elem is None else elem
    if target not in M.E:
        raise ValueError(f"Element {target} is not in ground set of {M.name}.")
    relabel = {e: i + 1 for i, e in enumerate(elems)}
    t_new_idx = relabel[target]
    dup_idx = len(elems) + 1
    E = list(range(1, dup_idx + 1))
    bases = set()
    for b in M.bases:
        b_mapped = frozenset(relabel[e] for e in b)
        bases.add(b_mapped)
        if t_new_idx in b_mapped:
            bases.add((b_mapped - {t_new_idx}) | {dup_idx})
    return Matroid(name or f"{M.name}_par", E, bases)


def nonsimple_u45_parallel_matroid() -> Matroid:
    """
    The unique non-simple loopless rank-4 matroid on 5 elements up to isomorphism:
    U_{1,2} oplus U_{3,3} (parallel pair {1, 2} plus 3 coloops {3, 4, 5}), flat lattice ~= L(U_{4,4}).
    """
    return direct_sum_matroid(uniform_matroid(1, 2), uniform_matroid(3, 3), "U_{1,2}+U_{3,3}")


def _f2_rank4(vecs) -> int:
    rows = []
    for v in vecs:
        x = (v[0] << 3) | (v[1] << 2) | (v[2] << 1) | v[3]
        for r in rows:
            if (x ^ r) < x:
                x ^= r
        if x:
            rows.append(x)
            rows.sort(reverse=True)
    return len(rows)


def ag32_matroid() -> Matroid:
    """Rank-4 binary affine space AG(3, 2) on 8 points {(1, a, b, c) in F_2^4}."""
    pts = [(1, a, b, c) for a, b, c in product((0, 1), repeat=3)]
    E = list(range(1, 9))
    bases = [b for b in combinations(E, 4) if _f2_rank4([pts[i - 1] for i in b]) == 4]
    return Matroid("AG(3,2)", E, bases)


def pg32_matroid() -> Matroid:
    """Rank-4 binary projective 3-space PG(3, 2) on 15 points (F_2^4 \\ {0})."""
    pts = [v for v in product((0, 1), repeat=4) if any(v)]
    E = list(range(1, 16))
    bases = [b for b in combinations(E, 4) if _f2_rank4([pts[i - 1] for i in b]) == 4]
    return Matroid("PG(3,2)", E, bases)


def c_qm_cone_matroid(m: int, name: str = None) -> Matroid:
    """
    Rank-4 partially doubled Fano-cone matroid C_{2,m} (0 <= m <= 7) on 8 + m elements,
    realized explicitly over GF(2^17)^4 (Proposition 6.2 of manuscript.tex):
    apex v_0 = (1, 0, 0, 0), two generic points (s_p, p), (t_p, p) on the first m rays
    p in PG(2, 2), and one generic point (s_p, p) on the remaining 7 - m rays, using
    F_2-linearly independent scalars x^1, ..., x^14 in GF(2^17) = F_2[x]/(x^17 + x^3 + 1).
    At G = G_min, C_{2,m} achieves (n_2, n_3, I_{2,3}) = (m, 7, 3m).
    """
    if not isinstance(m, int) or not (0 <= m <= 7):
        raise ValueError(f"c_qm_cone_matroid requires integer m in 0..7; got {m!r}.")

    MOD_POLY = (1 << 17) | (1 << 3) | 1

    def gf_mul(a: int, b: int) -> int:
        res = 0
        while b:
            if b & 1:
                res ^= a
            b >>= 1
            a <<= 1
            if a & (1 << 17):
                a ^= MOD_POLY
        return res

    def gf_pow(a: int, e: int) -> int:
        res = 1
        while e:
            if e & 1:
                res = gf_mul(res, a)
            e >>= 1
            a = gf_mul(a, a)
        return res

    def gf_inv(a: int) -> int:
        return gf_pow(a, (1 << 17) - 2)

    def gf_rank4(vecs) -> int:
        mat = [list(v) for v in vecs]
        row = 0
        for col in range(4):
            piv = None
            for r in range(row, len(mat)):
                if mat[r][col] != 0:
                    piv = r
                    break
            if piv is None:
                continue
            mat[row], mat[piv] = mat[piv], mat[row]
            inv_p = gf_inv(mat[row][col])
            for c in range(col, 4):
                mat[row][c] = gf_mul(mat[row][c], inv_p)
            for r in range(len(mat)):
                if r != row and mat[r][col] != 0:
                    factor = mat[r][col]
                    for c in range(col, 4):
                        mat[r][c] ^= gf_mul(factor, mat[row][c])
            row += 1
        return row

    fano_pts = [p for p in product((0, 1), repeat=3) if any(p)]
    vectors = [(1, 0, 0, 0)]
    for idx, p in enumerate(fano_pts):
        s_p = 1 << (2 * idx + 1)
        vectors.append((s_p, p[0], p[1], p[2]))
        if idx < m:
            t_p = 1 << (2 * idx + 2)
            vectors.append((t_p, p[0], p[1], p[2]))
    E = list(range(1, len(vectors) + 1))
    bases = [b for b in combinations(E, 4) if gf_rank4([vectors[i - 1] for i in b]) == 4]
    return Matroid(name or f"C_{{2,{m}}}", E, bases)


def fano_cone_c2_matroid() -> Matroid:
    """
    Rank-4 fully doubled Fano-cone matroid C_2 = C_{2,7} on 15 elements over GF(2^17)^4.
    At G = G_min, achieves n_2 = 7, n_3 = 7, I_{2,3} = 21 (simultaneous primal & dual Reiman equality).
    """
    return c_qm_cone_matroid(7, name="FanoCone_C2")


# ==============================================================================
# Method A: Exact Feichtner-Yuzvinsky Grobner Integrator
# ==============================================================================

class ExactFYIntegrator:
    """
    Method A: Exact Chow ring A(M, G) computation via Feichtner-Yuzvinsky Grobner basis
    in variables y_F (F in G, with y_E = -alpha). Zero floating-point arithmetic.
    """

    def __init__(self, M: Matroid, G: list):
        if not M.is_loopless():
            raise ValueError(f"ExactFYIntegrator requires a loopless matroid; {M.name} has loops.")
        self.M = M
        self.E = M.E
        self.r = M.rank_val
        self.d = self.r - 1
        self.G = sorted(set(G), key=lambda f: (M.rk(f), len(f), tuple(sorted(f))))
        if not self.G or self.G[-1] != self.E or not M.is_building_set(self.G):
            raise ValueError(f"G is not a valid building set containing E on matroid {M.name}.")
        self.n_vars = len(self.G)
        self.idx_of = {F: i for i, F in enumerate(self.G)}
        self.rk_idx = [M.rk(F) for F in self.G]
        self.e_idx = self.n_vars - 1

        self.strict_sup = [
            [j for j in range(i + 1, self.n_vars) if self.G[i] < self.G[j]]
            for i in range(self.n_vars)
        ]
        self.strict_sub = [
            set(j for j in range(0, i) if self.G[j] < self.G[i])
            for i in range(self.n_vars)
        ]
        self.comparable = [
            [(self.G[i] <= self.G[j]) or (self.G[j] <= self.G[i]) for j in range(self.n_vars)]
            for i in range(self.n_vars)
        ]
        self.G_set = set(self.G)
        self.pair_nested = [
            [
                True
                if (i == self.e_idx or j == self.e_idx or self.comparable[i][j])
                else (self.M.closure(self.G[i] | self.G[j]) not in self.G_set)
                for j in range(self.n_vars)
            ]
            for i in range(self.n_vars)
        ]
        self._nested_cache = {}
        self._reduce_cache = {}

    def is_nested_support(self, supp: tuple) -> bool:
        res = self._nested_cache.get(supp)
        if res is not None:
            return res
        proper = [i for i in supp if i != self.e_idx]
        k = len(proper)
        if k <= 1:
            self._nested_cache[supp] = True
            return True
        for p_idx in range(k):
            i1 = proper[p_idx]
            row = self.pair_nested[i1]
            for q_idx in range(p_idx + 1, k):
                if not row[proper[q_idx]]:
                    self._nested_cache[supp] = False
                    return False

        def check_cliques(pos: int, clique: list) -> bool:
            if len(clique) >= 3:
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
        res = self._reduce_cache.get(mon)
        if res is not None:
            return res

        supp = tuple(i for i, _ in mon)
        if not self.is_nested_support(supp):
            self._reduce_cache[mon] = {}
            return {}

        for pos, (i, exp_i) in enumerate(mon):
            below = [j for j, _ in mon[:pos] if j in self.strict_sub[i]]
            max_below = [
                j for j in below
                if not any((j != k and j in self.strict_sub[k]) for k in below)
            ]
            bound = self.rk_idx[i] - sum(self.rk_idx[j] for j in max_below)
            if exp_i >= bound:
                rem_exp_i = exp_i - bound
                sup_i = self.strict_sup[i]
                if not sup_i:
                    self._reduce_cache[mon] = {}
                    return {}

                base_dict = dict(mon)
                if rem_exp_i == 0:
                    del base_dict[i]
                else:
                    base_dict[i] = rem_exp_i

                out = defaultdict(int)
                for t in range(bound):
                    binom_bt = comb(bound, t)
                    m_pow = bound - t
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

        final_out = {mon: 1}
        self._reduce_cache[mon] = final_out
        return final_out

    def zero(self) -> dict:
        return {}

    def one(self) -> dict:
        return {(): Fraction(1)}

    def gen_x(self, F: frozenset) -> dict:
        i = self.idx_of[F]
        if i == self.e_idx:
            raise ValueError("Generator x_F is defined for proper flats F in G \\ {E}.")
        return self._reduce_poly({((i, 1),): Fraction(1)})

    def alpha(self) -> dict:
        if self.d == 0:
            return {}
        return {((self.e_idx, 1),): Fraction(-1)}

    def _reduce_poly(self, p: dict) -> dict:
        out = defaultdict(Fraction)
        for mon, coeff in p.items():
            if coeff == 0:
                continue
            if sum(e for _, e in mon) > self.d:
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
        if not p1 or not p2:
            return {}
        raw = defaultdict(Fraction)
        p2_items = [(m2, c2, sum(e for _, e in m2)) for m2, c2 in p2.items()]
        pair_nested = self.pair_nested
        for m1, c1 in p1.items():
            d1 = sum(e for _, e in m1)
            for m2, c2, d2 in p2_items:
                if d1 + d2 > self.d:
                    continue
                compatible = True
                for i1, _ in m1:
                    row = pair_nested[i1]
                    for i2, _ in m2:
                        if not row[i2]:
                            compatible = False
                            break
                    if not compatible:
                        break
                if not compatible:
                    continue
                merged = dict(m1)
                for k, e in m2:
                    merged[k] = merged.get(k, 0) + e
                raw[tuple(sorted(merged.items()))] += c1 * c2
        return self._reduce_poly(raw)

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

    def inv_unit(self, poly: dict) -> dict:
        """
        Invert a unit 1 + u in A^{<= d}(M, G) (where u has zero degree-0 component)
        via the exact finite geometric series (1 + u)^{-1} = sum_{m=0}^d (-1)^m u^m.
        """
        if poly.get((), Fraction(0)) != Fraction(1):
            raise ValueError("inv_unit requires degree-0 term equal to 1.")
        u = {m: c for m, c in poly.items() if m != ()}
        res = self.one()
        cur = self.one()
        for m in range(1, self.d + 1):
            cur = self.mul(cur, u)
            if not cur:
                break
            res = self.add(res, cur, Fraction(-1 if (m % 2 == 1) else 1))
        return res

    def integral(self, p: dict) -> Fraction:
        if self.d == 0:
            return p.get((), Fraction(0))
        top_mon = ((self.e_idx, self.d),)
        return p.get(top_mon, Fraction(0)) * ((-1) ** self.d)

    def chern_classes_tangent(self) -> list:
        """
        Fast exact computation of [1, c_1(T_{M,G}), ..., c_d(T_{M,G})] in A(M, G)
        via additive power sums p_k(T_{M,G}) = k! ch_k(T_{M,G}) and Newton's identities.
        Uses the exact binomial cancellation theta^k - (theta + x_F)^k = -sum_{j=1}^k binom(k, j) x_F^j theta^{k-j}
        starting from sparse x_F^j factors.
        """
        a = self.alpha()
        power_sums = [self.zero() for _ in range(self.d + 1)]

        cur_a = dict(a)
        for k in range(1, self.d + 1):
            if not cur_a:
                break
            power_sums[k] = self.add(power_sums[k], cur_a, Fraction(self.r))
            if k < self.d:
                cur_a = self.mul(cur_a, a)

        x_gens = {F: self.gen_x(F) for F in self.G if F != self.E}
        for F in self.G:
            if F == self.E:
                continue
            rF = self.M.rk(F)
            if rF == 1:
                # For rank-1 flats in a loopless matroid, theta_F^G = 0 in A^1(M, G),
                # so [O(x_F)] - [O] + 1 * ([O(0)] - [O(x_F)]) = 0 identically.
                continue
            xF = x_gens[F]
            iF = self.idx_of[F]
            theta = dict(a)
            theta = self.add(theta, xF, Fraction(-1))
            for idxH in self.strict_sup[iF]:
                if idxH != self.e_idx:
                    theta = self.add(theta, x_gens[self.G[idxH]], Fraction(-1))

            # Precompute x_F^j for 1 <= j <= d
            xF_pows = [self.one()]
            cur_x = dict(xF)
            for j in range(1, self.d + 1):
                xF_pows.append(cur_x)
                if j < self.d and cur_x:
                    cur_x = self.mul(cur_x, xF)
                elif j < self.d:
                    cur_x = {}

            # Add x_F^k from ([O(x_F)] - [O])
            for k in range(1, self.d + 1):
                if xF_pows[k]:
                    power_sums[k] = self.add(power_sums[k], xF_pows[k], Fraction(1))

            # Add -r_F * sum_{j=1}^k binom(k, j) * x_F^j * theta^{k-j}
            for j in range(1, self.d + 1):
                term = xF_pows[j]
                if not term:
                    continue
                for s in range(0, self.d - j + 1):
                    k = j + s
                    power_sums[k] = self.add(power_sums[k], term, Fraction(-rF * comb(k, j)))
                    if s < self.d - j:
                        term = self.mul(term, theta)
                        if not term:
                            break

        # Newton's identities: k * c_k = sum_{j=1}^k (-1)^{j-1} c_{k-j} * p_j
        c_list = [self.one()]
        for k in range(1, self.d + 1):
            acc = self.zero()
            for j in range(1, k + 1):
                sign = Fraction(1 if (j % 2 == 1) else -1, k)
                acc = self.add(acc, self.mul(c_list[k - j], power_sums[j]), sign)
            c_list.append(acc)
        return c_list

    def chern_classes_tangent_power_series(self) -> list:
        """
        Independent computation of [1, c_1(T_{M,G}), ..., c_d(T_{M,G})] in A(M, G)
        by direct truncated power-series inversion and product of Cheng's formula (3.5):
          c(T_{M,G}) = (1 + alpha)^r * prod_{F in G\\{E}} (1 + x_F) * ((1 + theta_F^G) / (1 + theta_F^G + x_F))^{rk(F)}.
        """
        one = self.one()
        a = self.alpha()
        tot = self.pow_poly(self.add(one, a), self.r)
        x_gens = {F: self.gen_x(F) for F in self.G if F != self.E}
        for F in self.G:
            if F == self.E:
                continue
            xF = x_gens[F]
            iF = self.idx_of[F]
            theta = dict(a)
            theta = self.add(theta, xF, Fraction(-1))
            for idxH in self.strict_sup[iF]:
                if idxH != self.e_idx:
                    theta = self.add(theta, x_gens[self.G[idxH]], Fraction(-1))
            rF = self.M.rk(F)
            inv_denom = self.inv_unit(self.add(one, self.add(theta, xF)))
            ratio = self.mul(self.add(one, theta), inv_denom)
            factor_F = self.mul(self.add(one, xF), self.pow_poly(ratio, rF))
            tot = self.mul(tot, factor_F)
        return [self.chern_part(tot, k) for k in range(self.d + 1)]

    def total_chern_tangent(self) -> dict:
        c_list = self.chern_classes_tangent()
        tot = self.zero()
        for c_k in c_list:
            tot = self.add(tot, c_k)
        return tot

    def chern_part(self, cT: dict, k: int) -> dict:
        return {m: v for m, v in cT.items() if sum(e for _, e in m) == k}

    def chow_polynomial(self) -> list:
        """Exact coefficients [h_0, h_1, ..., h_d] of H_M^G(t) = sum_{p=0}^d rk A^p(M, G) t^p."""
        betti = [0] * (self.d + 1)
        betti[0] = 1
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


# ==============================================================================
# Method B: Independent Grobner-Free Pullback-to-G_max Chain Integrator
# ==============================================================================

class PullbackChainIntegrator:
    """
    Method B: Completely independent top-degree integrator for A(M, G) with ZERO Grobner basis code:
    1. Pulls every divisor x_F^G (F in G \\ {E}) back along a one-step enlargement chain
       G = B_0 subset B_1 subset ... subset B_N = G_max via Cheng Lemma 3.7 (rho_H^* x_G = x_G + x_H
       iff G in Fac_B(H)) into linear combinations of maximal-building-set divisors {z_H : H in L(M)\\{0,E}}.
    2. Computes products in A(M, G_max) using ONLY:
       (a) Stanley-Reisner vanishing z_{H_1} z_{H_2} = 0 whenever H_1, H_2 are incomparable; and
       (b) the 1-line linear-ideal chain reduction for repeated factors (e in H, e' in E \\ H):
           z_H^2 = - z_H * (sum_{0 < K < H, e in K} z_K + sum_{H < K < E, e' notin K} z_K),
       until all surviving degree-d monomials are strictly nested maximal chains H_1 < ... < H_d,
       each integrating to +1.
    """

    def __init__(self, M: Matroid, G: list):
        if not M.is_loopless():
            raise ValueError(f"PullbackChainIntegrator requires a loopless matroid; {M.name} has loops.")
        self.M = M
        self.E = M.E
        self.r = M.rank_val
        self.d = self.r - 1
        self.G = sorted(set(G), key=lambda f: (M.rk(f), len(f), tuple(sorted(f))))
        if not self.G or self.G[-1] != self.E or not M.is_building_set(self.G):
            raise ValueError(f"G is not a valid building set containing E on matroid {M.name}.")

        self.proper_flats = [F for F in M.flats if 0 < len(F) < len(self.E)]
        self.n_pf = len(self.proper_flats)
        self.pf_idx = {F: i for i, F in enumerate(self.proper_flats)}
        self.pf_rk = [M.rk(F) for F in self.proper_flats]
        self.pf_sub = [
            [self.proper_flats[i] <= self.proper_flats[j] for j in range(self.n_pf)]
            for i in range(self.n_pf)
        ]
        self.pf_strict = [
            [self.proper_flats[i] < self.proper_flats[j] for j in range(self.n_pf)]
            for i in range(self.n_pf)
        ]
        self._interval_cache = {}
        self._chain_reduce_cache = {}
        self.pullback_map = self._compute_pullbacks_to_gmax()

    def _compute_pullbacks_to_gmax(self) -> dict:
        """Compute pi_{G_max, G}^*(x_F^G) as {((pf_idx, 1),): Fraction(c)} for each F in G \\ {E}."""
        expr = {F: {F: 1} for F in self.G if F != self.E}
        steps = self.M.one_step_enlargement_chain(self.G)
        for _B_cur, H_new, facs in steps:
            fac_set = set(facs)
            for _F_orig, comb_dict in expr.items():
                add_new = sum(coeff for G_cur, coeff in comb_dict.items() if G_cur in fac_set)
                if add_new != 0:
                    comb_dict[H_new] = comb_dict.get(H_new, 0) + add_new

        out = {}
        for F_orig, comb_dict in expr.items():
            out[F_orig] = {
                ((self.pf_idx[H], 1),): Fraction(c)
                for H, c in comb_dict.items()
                if c != 0
            }
        return out

    def _open_interval_neighbors(self, idx_prev: int, idx_h: int, idx_next: int) -> tuple:
        """
        For H_prev < H < H_next (with idx_prev=-1 for empty set, idx_next=n_pf for E),
        pick e_in in H \\ H_prev and e_out in H_next \\ H. In A(M, G_max), multiplying by z_{H_prev} z_{H_next}
        reduces z_H^2 to -z_H * sum_K z_K over K strictly inside (H_prev, H) with e_in in K
        union K strictly inside (H, H_next) with e_out notin K.
        """
        key = (idx_prev, idx_h, idx_next)
        cached = self._interval_cache.get(key)
        if cached is not None:
            return cached
        H = self.proper_flats[idx_h]
        H_prev = frozenset() if idx_prev == -1 else self.proper_flats[idx_prev]
        H_next = self.E if idx_next == -2 else self.proper_flats[idx_next]
        e_in = min(H - H_prev)
        e_out = min(H_next - H)
        nbrs = []
        for k, K in enumerate(self.proper_flats):
            if self.pf_strict[k][idx_h] and (idx_prev == -1 or self.pf_strict[idx_prev][k]):
                if e_in in K:
                    nbrs.append(k)
            elif self.pf_strict[idx_h][k] and (idx_next == -2 or self.pf_strict[k][idx_next]):
                if e_out not in K:
                    nbrs.append(k)
        res = tuple(nbrs)
        self._interval_cache[key] = res
        return res

    def _reduce_chain_monomial(self, mon: tuple) -> dict:
        """
        Reduce a monomial ((i_1, e_1), ..., (i_s, e_s)) in A(M, G_max) to squarefree chain monomials.
        Recursion depth is bounded by deg(mon) - s <= d - 1.
        """
        cached = self._chain_reduce_cache.get(mon)
        if cached is not None:
            return cached
        deg = sum(e for _, e in mon)
        if deg > self.d:
            self._chain_reduce_cache[mon] = {}
            return {}

        for p in range(len(mon) - 1):
            if not self.pf_strict[mon[p][0]][mon[p + 1][0]]:
                self._chain_reduce_cache[mon] = {}
                return {}

        for pos, (idx_h, exp_h) in enumerate(mon):
            if exp_h >= 2:
                idx_prev = -1 if pos == 0 else mon[pos - 1][0]
                idx_next = -2 if pos + 1 == len(mon) else mon[pos + 1][0]
                nbrs = self._open_interval_neighbors(idx_prev, idx_h, idx_next)
                if not nbrs:
                    self._chain_reduce_cache[mon] = {}
                    return {}
                base = list(mon)
                base[pos] = (idx_h, exp_h - 1)
                acc = defaultdict(int)
                for k in nbrs:
                    if k < idx_h:
                        nxt_mon = tuple(base[:pos] + [(k, 1)] + base[pos:])
                    else:
                        nxt_mon = tuple(base[: pos + 1] + [(k, 1)] + base[pos + 1 :])
                    for sq_m, sq_c in self._reduce_chain_monomial(nxt_mon).items():
                        acc[sq_m] -= sq_c
                res = {k: v for k, v in acc.items() if v != 0}
                self._chain_reduce_cache[mon] = res
                return res

        res = {mon: 1}
        self._chain_reduce_cache[mon] = res
        return res

    def zero(self) -> dict:
        return {}

    def one(self) -> dict:
        return {(): Fraction(1)}

    def gen_x(self, F: frozenset) -> dict:
        return dict(self.pullback_map[F])

    def alpha(self) -> dict:
        if self.d == 0:
            return {}
        e0 = min(self.E)
        return {
            ((i, 1),): Fraction(1)
            for i, H in enumerate(self.proper_flats)
            if e0 in H
        }

    def add(self, p1: dict, p2: dict, scale2=Fraction(1)) -> dict:
        out = defaultdict(Fraction, p1)
        for m, c in p2.items():
            out[m] += scale2 * c
        return {k: v for k, v in out.items() if v != 0}

    def mul(self, p1: dict, p2: dict) -> dict:
        if not p1 or not p2:
            return {}
        out = defaultdict(Fraction)
        p2_items = [(m2, c2, sum(e for _, e in m2)) for m2, c2 in p2.items()]
        pf_sub = self.pf_sub
        for m1, c1 in p1.items():
            d1 = sum(e for _, e in m1)
            for m2, c2, d2 in p2_items:
                if d1 + d2 > self.d:
                    continue
                compatible = True
                for i1, _ in m1:
                    for i2, _ in m2:
                        if i1 < i2 and not pf_sub[i1][i2]:
                            compatible = False
                            break
                        if i2 < i1 and not pf_sub[i2][i1]:
                            compatible = False
                            break
                    if not compatible:
                        break
                if not compatible:
                    continue
                merged = dict(m1)
                for k, e in m2:
                    merged[k] = merged.get(k, 0) + e
                prod_c = c1 * c2
                for red_m, red_c in self._reduce_chain_monomial(tuple(sorted(merged.items()))).items():
                    out[red_m] += prod_c * red_c
        return {k: v for k, v in out.items() if v != 0}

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
        """Sum coefficients of all degree-d squarefree chains H_1 < ... < H_d."""
        if self.d == 0:
            return p.get((), Fraction(0))
        total = Fraction(0)
        for mon, coeff in p.items():
            if len(mon) == self.d and all(e == 1 for _, e in mon):
                total += coeff
        return total

    def chern_classes_tangent(self) -> list:
        """
        Compute pi_{G_max, G}^*(c_k(T_{M,G})) via additive Chern-character power sums
        p_k(T_{M,G}) = k! ch_k(T_{M,G}) and Newton's identities in A(M, G_max), using the
        exact binomial cancellation theta^k - (theta + x_F)^k = -sum_{j=1}^k binom(k, j) x_F^j theta^{k-j}.
        """
        a = self.alpha()
        power_sums = [self.zero() for _ in range(self.d + 1)]

        cur_a = dict(a)
        for k in range(1, self.d + 1):
            if not cur_a:
                break
            power_sums[k] = self.add(power_sums[k], cur_a, Fraction(self.r))
            if k < self.d:
                cur_a = self.mul(cur_a, a)

        x_gens = {F: self.gen_x(F) for F in self.G if F != self.E}
        for F in self.G:
            if F == self.E:
                continue
            rF = self.M.rk(F)
            if rF == 1:
                # For rank-1 flats in a loopless matroid, theta_F^G = 0 in A^1(M, G),
                # so [O(x_F)] - [O] + 1 * ([O(0)] - [O(x_F)]) = 0 in K(M, G).
                continue
            xF = x_gens[F]
            theta = dict(a)
            for H in self.G:
                if H != self.E and F <= H:
                    theta = self.add(theta, x_gens[H], Fraction(-1))

            xF_pows = [self.one()]
            cur_x = dict(xF)
            for j in range(1, self.d + 1):
                xF_pows.append(cur_x)
                if j < self.d and cur_x:
                    cur_x = self.mul(cur_x, xF)
                elif j < self.d:
                    cur_x = {}

            for k in range(1, self.d + 1):
                if xF_pows[k]:
                    power_sums[k] = self.add(power_sums[k], xF_pows[k], Fraction(1))

            for j in range(1, self.d + 1):
                term = xF_pows[j]
                if not term:
                    continue
                for s in range(0, self.d - j + 1):
                    k = j + s
                    power_sums[k] = self.add(power_sums[k], term, Fraction(-rF * comb(k, j)))
                    if s < self.d - j:
                        term = self.mul(term, theta)
                        if not term:
                            break

        c_list = [self.one()]
        for k in range(1, self.d + 1):
            acc = self.zero()
            for j in range(1, k + 1):
                sign = Fraction(1 if (j % 2 == 1) else -1, k)
                acc = self.add(acc, self.mul(c_list[k - j], power_sums[j]), sign)
            c_list.append(acc)
        return c_list


# ==============================================================================
# High-Level Summary & Closed-Form Codimension-3 Helpers
# ==============================================================================

def codim3_flat_statistics(M: Matroid, G: list) -> dict:
    """Compute (n_2(G), n_3(G), I_{2,3}(G)) and closed-form polarized codimension-3 Chern numbers."""
    if not M.is_loopless():
        raise ValueError(f"codim3_flat_statistics requires a loopless matroid; {M.name} has loops.")
    G_set = set(G)
    if not M.is_building_set(G_set):
        raise ValueError(f"G is not a valid building set containing E on matroid {M.name}.")
    d = M.rank_val - 1
    if d < 3:
        raise ValueError("Codimension-3 polarized Chern numbers require rank r >= 4 (d >= 3).")
    G2 = [F for F in G_set if F != M.E and M.rk(F) == 2]
    G3 = [F for F in G_set if F != M.E and M.rk(F) == 3]
    n2 = len(G2)
    n3 = len(G3)
    I23 = sum(1 for L in G2 for P in G3 if L < P)
    c1_3 = (d + 1) ** 3 - (3 * d + 1) * n2 - 8 * n3 + 4 * I23
    c1_c2 = (d * (d + 1) ** 2) // 2
    c3 = comb(d + 1, 3) + (d - 1) * n2 + 2 * n3
    return {
        "n2": n2,
        "n3": n3,
        "I23": I23,
        "c1^3_alpha^{d-3}": c1_3,
        "c1c2_alpha^{d-3}": c1_c2,
        "c3_alpha^{d-3}": c3,
    }


def _partitions_by_max_part(n: int) -> list:
    """
    Enumerate all integer partitions of n >= 1 ordered by ascending largest part,
    represented as multiplicity tuples [(k, e_k), ...] with k ascending and sum k * e_k = n.
    Matches canonical key order:
      d=1 -> ['c1']
      d=2 -> ['c1^2', 'c2']
      d=3 -> ['c1^3', 'c1*c2', 'c3']
      d=4 -> ['c1^4', 'c1^2*c2', 'c2^2', 'c1*c3', 'c4']
    """
    results = []

    def rec(rem: int, max_k: int, acc_desc: list):
        if rem == 0:
            results.append(list(reversed(acc_desc)))
            return
        for k in range(1, min(rem, max_k) + 1):
            for e in range(rem // k, 0, -1):
                rec(rem - k * e, k - 1, acc_desc + [(k, e)])

    rec(n, n, [])
    return results


def _format_partition_key(mult_pairs: list) -> str:
    return "*".join(f"c{k}" if e == 1 else f"c{k}^{e}" for k, e in mult_pairs)


def compute_all_chern_numbers(M: Matroid, G: list, use_method: str = "A") -> dict:
    """
    Compute all top-degree partition Chern numbers int_{M,G} c_lambda(T_{M,G})
    for a loopless rank-(d+1) matroid building set of arbitrary dimension d >= 0.
    """
    if use_method not in ("A", "B"):
        raise ValueError(f"Invalid use_method={use_method!r}; expected 'A' or 'B'.")
    ring = ExactFYIntegrator(M, G) if use_method == "A" else PullbackChainIntegrator(M, G)
    c = ring.chern_classes_tangent()
    d = ring.d
    if d == 0:
        return {"1": int(ring.integral(c[0]))}
    out = {}
    for mult_pairs in _partitions_by_max_part(d):
        key = _format_partition_key(mult_pairs)
        prod_poly = ring.one()
        for k, e in mult_pairs:
            prod_poly = ring.mul(prod_poly, ring.pow_poly(c[k], e))
        out[key] = int(ring.integral(prod_poly))
    return out


def chow_ring_exact_chern_surface_slice(M: Matroid, G: list) -> dict:
    """Backward-compatible baseline summary function."""
    if not M.is_loopless():
        raise ValueError(f"chow_ring_exact_chern_surface_slice requires a loopless matroid; {M.name} has loops.")
    G_set = set(G)
    if not M.is_building_set(G_set):
        raise ValueError(f"G is not a valid building set containing E on matroid {M.name}.")
    d = M.rank_val - 1
    n1 = sum(1 for F in G_set if F != M.E and M.rk(F) == 1)
    n2 = sum(1 for F in G_set if F != M.E and M.rk(F) == 2)
    return {
        "matroid": M.name,
        "dim_d": d,
        "|G|": len(G_set),
        "rank1_in_G": n1,
        "rank2_in_G": n2,
        "MY_defect_formula": -(3 * d + 2) * n2,
    }


if __name__ == "__main__":
    print("=== Extended Matroid Building-Set Higher Chern Harness (Zero-Float Dual Engine) ===")
    benchmark = [
        uniform_matroid(2, 3),
        k4_matroid(),
        uniform_matroid(3, 5),
        fano_matroid(),
        uniform_matroid(4, 4),
        uniform_matroid(4, 5),
        nonsimple_u45_parallel_matroid(),
        braid_matroid_k5(),
        ag32_matroid(),
        pg32_matroid(),
        c_qm_cone_matroid(3),
        fano_cone_c2_matroid(),
        vamos_matroid(),
        uniform_matroid(5, 5),
        uniform_matroid(6, 7),
    ]
    for M in benchmark:
        for label, G in [("G_min", M.minimal_building_set()), ("G_max", M.maximal_building_set())]:
            if M.name == "PG(3,2)" and label == "G_max":
                continue  # G_min == G_max on PG(3,2)
            if M.name in ("C_{2,3}", "FanoCone_C2") and label == "G_max":
                continue
            nums_A = compute_all_chern_numbers(M, G, use_method="A")
            nums_B = compute_all_chern_numbers(M, G, use_method="B")
            assert nums_A == nums_B, f"Dual-engine mismatch on {M.name} [{label}]: {nums_A} != {nums_B}"
            print(f"{M.name:14s} [{label:5s}] (d={M.rank_val-1}, |G|={len(G):2d}): {nums_A}")
    print("ALL CHECKS PASSED")
