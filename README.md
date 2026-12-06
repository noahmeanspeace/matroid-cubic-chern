# Polarized Cubic Chern Numbers of Matroid Building Sets and Flat-Incidence Extremality

Verification scripts, exact rational Chow-ring integrators, and incidence/cone checks accompanying the manuscript:

> **Polarized Cubic Chern Numbers of Matroid Building Sets and Flat-Incidence Extremality**  
> Xuhao Yang  
> College of Physics, Sichuan University, Chengdu, China  
> ORCID: [0009-0004-8783-9788](https://orcid.org/0009-0004-8783-9788) · Email: `noahmeanspeace@gmail.com`

## Repository Structure

- `01_Matroid/checks/` — Primary zero-floating-point verification suite (`matroid_chern_harness.py`, `verify_results.py`, `check_cones.py`, `check_incidence.py`), using Python 3.10+ standard library only (`fractions.Fraction`, `int`, `itertools`, `math.comb`).
- `2026-11-26_li/work/` — Independent revision checks for cones and flat-incidence defect identities (`check_cones.py`, `revision/check_incidence.py`).
- `Agent交接包/` — Supporting derivation, symbolic exploration, and cross-check scripts (`fact_graph.json`, Chow-ring integrators, and rank-5 reversal scans).

## Setup

Core verification scripts require **Python 3.10+** (standard library only). To run exploratory symbolic scripts that import `sympy`:

```bash
python -m pip install -r requirements.txt
```

## Verification Commands

Run from the repository root:

```bash
# 1. Dual-engine Chow-ring verification suite (exact rational arithmetic)
python 01_Matroid/checks/verify_results.py

# 2. Exact projective-cone minor and basis-exchange checks over F_q(t)
python 01_Matroid/checks/check_cones.py

# 3. Exact integral pair-defect and plane-degree variance checks
python 01_Matroid/checks/check_incidence.py
```

## License

Released under the [MIT License](LICENSE).

## Citation

```bibtex
@article{yang2026matroidcubicchern,
  title   = {Polarized Cubic Chern Numbers of Matroid Building Sets and Flat-Incidence Extremality},
  author  = {Yang, Xuhao},
  journal = {Advances in Mathematics},
  year    = {2026}
}
```
