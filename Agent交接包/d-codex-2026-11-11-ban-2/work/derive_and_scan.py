import sympy as sp

def symbolic_one_step_pushforward(max_deg=4):
    """
    Exact symbolic derivation of pushforward difference:
      Delta_F(P) = (rho_F)_* P(c(T_{B+})) - P(c(T_B))
    restricted to Z_F (i.e. written as (iota_F)_*( Q_P(z_1.., n_1..) ))
    where on Z_F:
      iota_F^* c(T_B) = c(T_Z) * c(N_F) = (1 + z1 + z2 + z3 + z4) * prod_{i=1}^ell (1 + n_i)
      iota_F^* D_i = n_i
      (rho_F)_*(E^m) = 0 for 1 <= m < ell, and (-1)^{m-1} (iota_F)_*( s_{m-ell}(N_F) ) for m >= ell!
    """
    E = sp.Symbol('E')
    z1, z2, z3, z4 = sp.symbols('z1 z2 z3 z4')
    cZ = {0: sp.Integer(1), 1: z1, 2: z2, 3: z3, 4: z4}

    for ell in [2, 3, 4]:
        n = sp.symbols(f'n1:{ell+1}')
        # Total Chern class of N_F on Z_F: prod (1 + n_i)
        cN_poly = sp.Integer(1)
        for ni in n:
            cN_poly = sp.expand(cN_poly * (1 + ni))
        # Segre classes s_q(N_F): [prod (1 + n_i)^{-1}]_q
        # Assign weight t to z_k (weight k) and n_i (weight 1)
        t = sp.Symbol('t')
        cN_t = sp.Integer(1)
        inv_cN_t = sp.Integer(1)
        for ni in n:
            cN_t = sp.expand(cN_t * (1 + t * ni))
            inv_cN_t = sp.series(inv_cN_t / (1 + t * ni), t, 0, max_deg + 1).removeO()
        inv_cN_t = sp.expand(inv_cN_t)
        segre = {q: inv_cN_t.coeff(t, q) for q in range(max_deg + 1)}

        # c(T_B)|_{Z_F} in graded parameter t
        cZ_t = 1 + t*z1 + t**2*z2 + t**3*z3 + t**4*z4
        cTB_t = sp.expand(cZ_t * cN_t)

        # Upsilon_F on Z_F with E -> t*E, D_i -> t*n_i:
        ups = 1 + t * E
        for ni in n:
            s_inv = sp.series((1 + t*ni - t*E) / (1 + t*ni), t, 0, max_deg + 1).removeO()
            ups = sp.series(ups * s_inv, t, 0, max_deg + 1).removeO()
        cTBplus_t = sp.series(cTB_t * ups, t, 0, max_deg + 1).removeO()
        cTBplus_t = sp.expand(cTBplus_t)

        c_plus = {k: sp.expand(cTBplus_t.coeff(t, k)) for k in range(1, max_deg + 1)}
        c_old = {k: sp.expand(cTB_t.coeff(t, k)) for k in range(1, max_deg + 1)}

        def pushforward_diff(expr_plus):
            # expr_plus is homogeneous of degree k in (z, n, E)
            # Expand in powers of E; drop E^0..E^{ell-1}; replace E^m (m >= ell) by (-1)^{m-1} * segre[m - ell]
            poly_E = sp.Poly(sp.expand(expr_plus), E)
            res = sp.Integer(0)
            for (m,), coeff_m in poly_E.terms():
                if m >= ell:
                    res += ((-1)**(m - 1)) * coeff_m * segre[m - ell]
            # Express in terms of elementary symmetric polynomials of n: N1, N2, N3!
            return sp.simplify(sp.expand(res))

        N1, N2, N3 = sp.symbols('N1 N2 N3')
        sym_subs = []
        e1 = sum(n)
        e2 = sum(n[i]*n[j] for i in range(ell) for j in range(i+1, ell))
        e3 = sum(n[i]*n[j]*n[k] for i in range(ell) for j in range(i+1, ell) for k in range(j+1, ell)) if ell >= 3 else 0

        print(f"================ ell = {ell} ================")
        # Degree 2 classes (on Z_F, degree is 2 - ell)
        for name, ex in [("c1^2", c_plus[1]**2), ("c2", c_plus[2])]:
            pf = pushforward_diff(ex)
            print(f"  deg 2 [{name}]: {pf}")

        # Degree 3 classes (on Z_F, degree is 3 - ell)
        for name, ex in [("c1^3", c_plus[1]**3), ("c1*c2", c_plus[1]*c_plus[2]), ("c3", c_plus[3])]:
            pf = pushforward_diff(ex)
            # Rewrite symmetric in n
            sym_res = sp.symmetrize(pf, n, formal=True)[0]
            print(f"  deg 3 [{name}]: {sym_res}")

        # Degree 4 classes (on Z_F, degree is 4 - ell)
        for name, ex in [
            ("c1^4", c_plus[1]**4),
            ("c1^2*c2", c_plus[1]**2 * c_plus[2]),
            ("c2^2", c_plus[2]**2),
            ("c1*c3", c_plus[1]*c_plus[3]),
            ("c4", c_plus[4]),
        ]:
            pf = pushforward_diff(ex)
            sym_res = sp.symmetrize(pf, n, formal=True)[0]
            print(f"  deg 4 [{name}]: {sym_res}")

if __name__ == "__main__":
    symbolic_one_step_pushforward()
