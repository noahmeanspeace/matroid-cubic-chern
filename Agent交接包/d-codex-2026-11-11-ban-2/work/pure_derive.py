"""
Pure-Python exact symbolic derivation of one-step pushforward formulas
for matroid building set tangent classes up to codimension 4 (zero external dependencies).
Saved in 03_拟阵建筑集陈数/d-codex-2026-11-11-ban-2/work/pure_derive.py.
"""
from fractions import Fraction
from collections import defaultdict
from math import comb


def p_zero():
    return {}


def p_const(c):
    c = Fraction(c)
    return {(): c} if c != 0 else {}


def p_var(name):
    return {((name, 1),): Fraction(1)}


def p_add(a, b, scale_b=Fraction(1)):
    out = defaultdict(Fraction, a)
    for m, c in b.items():
        out[m] += scale_b * c
    return {k: v for k, v in out.items() if v != 0}


def p_mul(a, b, weights=None, max_w=None):
    out = defaultdict(Fraction)
    for m1, c1 in a.items():
        w1 = sum(weights[v] * e for v, e in m1) if weights else 0
        for m2, c2 in b.items():
            w2 = sum(weights[v] * e for v, e in m2) if weights else 0
            if max_w is not None and w1 + w2 > max_w:
                continue
            d = dict(m1)
            for v, e in m2:
                d[v] = d.get(v, 0) + e
            out[tuple(sorted(d.items()))] += c1 * c2
    return {k: v for k, v in out.items() if v != 0}


def p_pow(a, k, weights=None, max_w=None):
    res = p_const(1)
    for _ in range(k):
        res = p_mul(res, a, weights, max_w)
    return res


def p_inv_one_plus(u, weights, max_w):
    res = p_const(1)
    neg_u = {m: -c for m, c in u.items()}
    cur = dict(neg_u)
    for _ in range(1, max_w + 1):
        if not cur:
            break
        res = p_add(res, cur)
        cur = p_mul(cur, neg_u, weights, max_w)
    return res


def weight_part(p, weights, w):
    return {m: c for m, c in p.items() if sum(weights[v] * e for v, e in m) == w}


def express_in_elementary_symmetric(p, n_vars_names):
    """
    Rewrite polynomial symmetric in n_vars_names = ['n1', ..., 'nell']
    in terms of N1 = e_1(n), N2 = e_2(n), N3 = e_3(n), N4 = e_4(n).
    """
    n_set = set(n_vars_names)
    ell = len(n_vars_names)
    es = [p_const(1)]
    for name in n_vars_names:
        vn = p_var(name)
        nxt = [p_const(1)]
        for k in range(1, len(es)):
            nxt.append(p_add(es[k], p_mul(es[k - 1], vn)))
        nxt.append(p_mul(es[-1], vn))
        es = nxt

    rem = dict(p)
    ans = defaultdict(Fraction)
    while rem:
        def n_exp_vec(mon):
            d = dict(mon)
            return tuple(d.get(nm, 0) for nm in n_vars_names)

        best_mon = max(rem.keys(), key=lambda m: (n_exp_vec(m), m))
        coeff = rem[best_mon]
        vec = n_exp_vec(best_mon)
        assert all(vec[i] >= vec[i + 1] for i in range(ell - 1)), f"Not symmetric! vec={vec}, rem={rem}"
        other_part = tuple((v, e) for v, e in best_mon if v not in n_set)
        e_prod = p_const(1)
        N_mon = dict(other_part)
        for k in range(1, ell + 1):
            ak = vec[k - 1] - (vec[k] if k < ell else 0)
            if ak > 0:
                N_mon[f"N{k}"] = ak
                e_prod = p_mul(e_prod, p_pow(es[k], ak))
        N_mon_tup = tuple(sorted(N_mon.items()))
        ans[N_mon_tup] += coeff
        sub = p_mul({other_part: Fraction(1)}, e_prod)
        rem = p_add(rem, sub, -coeff)
    return {k: v for k, v in ans.items() if v != 0}


def fmt_poly(p):
    if not p:
        return "0"
    parts = []
    for mon in sorted(p.keys()):
        c = p[mon]
        m_str = "*".join(f"{v}^{e}" if e > 1 else v for v, e in mon)
        if not m_str:
            parts.append(str(c))
        elif c == 1:
            parts.append(m_str)
        elif c == -1:
            parts.append(f"-{m_str}")
        else:
            parts.append(f"{c}*{m_str}")
    return " + ".join(parts).replace("+ -", "- ")


def run_derivation(max_deg=4):
    for ell in [2, 3, 4]:
        n_names = [f"n{i}" for i in range(1, ell + 1)]
        weights = {"E": 1, "z1": 1, "z2": 2, "z3": 3, "z4": 4}
        for nm in n_names:
            weights[nm] = 1

        cZ = p_const(1)
        for k in range(1, max_deg + 1):
            cZ = p_add(cZ, p_var(f"z{k}"))

        cN = p_const(1)
        inv_cN = p_const(1)
        for nm in n_names:
            vn = p_var(nm)
            cN = p_mul(cN, p_add(p_const(1), vn), weights, max_deg)
            inv_cN = p_mul(inv_cN, p_inv_one_plus(vn, weights, max_deg), weights, max_deg)

        # Fulton Ch. 3.1: Segre class s(N_F) = c(N_F)^{-1} = prod_{i=1}^ell (1 + n_i)^{-1},
        # satisfying (p_F)_*(xi^{ell - 1 + q}) = s_q(N_F) and (rho_F)_*(x_F^m) = (-1)^{m-1} (iota_F)_* s_{m-ell}(N_F).
        segre = {q: weight_part(inv_cN, weights, q) for q in range(max_deg + 1)}
        cTB = p_mul(cZ, cN, weights, max_deg)

        E_var = p_var("E")
        ups = p_add(p_const(1), E_var)
        for nm in n_names:
            vn = p_var(nm)
            inv_1pn = p_inv_one_plus(vn, weights, max_deg)
            fac = p_add(p_const(1), p_mul(E_var, inv_1pn, weights, max_deg), Fraction(-1))
            ups = p_mul(ups, fac, weights, max_deg)

        cTBplus = p_mul(cTB, ups, weights, max_deg)
        c_plus = {k: weight_part(cTBplus, weights, k) for k in range(1, max_deg + 1)}

        def pushforward_diff(expr):
            res = p_zero()
            for mon, coeff in expr.items():
                d = dict(mon)
                m = d.get("E", 0)
                if m >= ell:
                    no_E = tuple((v, e) for v, e in mon if v != "E")
                    term = p_mul({no_E: coeff * ((-1) ** (m - 1))}, segre[m - ell], weights, max_deg)
                    res = p_add(res, term)
            return express_in_elementary_symmetric(res, n_names)

        print(f"================ ell = {ell} ================")
        for name, ex in [("c1^2", p_pow(c_plus[1], 2, weights, 2)), ("c2", c_plus[2])]:
            print(f"  deg 2 [{name:8s}]: {fmt_poly(pushforward_diff(ex))}")
        for name, ex in [
            ("c1^3", p_pow(c_plus[1], 3, weights, 3)),
            ("c1*c2", p_mul(c_plus[1], c_plus[2], weights, 3)),
            ("c3", c_plus[3]),
        ]:
            print(f"  deg 3 [{name:8s}]: {fmt_poly(pushforward_diff(ex))}")
        for name, ex in [
            ("c1^4", p_pow(c_plus[1], 4, weights, 4)),
            ("c1^2*c2", p_mul(p_pow(c_plus[1], 2, weights, 4), c_plus[2], weights, 4)),
            ("c2^2", p_pow(c_plus[2], 2, weights, 4)),
            ("c1*c3", p_mul(c_plus[1], c_plus[3], weights, 4)),
            ("c4", c_plus[4]),
        ]:
            print(f"  deg 4 [{name:8s}]: {fmt_poly(pushforward_diff(ex))}")


if __name__ == "__main__":
    run_derivation()
