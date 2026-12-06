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
from matroid_chern_harness import uniform_matroid
from scan_rk5_reversals import rk5_chern_tuple
from explore_all_phenomena import is_building_set

M55 = uniform_matroid(5, 5)
gmin = set(M55.minimal_building_set())
F0 = frozenset({1, 2})
r4_sup = [H for H in M55.flats if M55.rk(H) == 4 and F0 < H] # 3 of them!
r3_sup = [H for H in M55.flats if M55.rk(H) == 3 and F0 < H] # 3 of them!

for k4 in range(len(r4_sup) + 1):
    B = gmin | set(r4_sup[:k4])
    assert is_building_set(M55, B)
    B_next = B | {F0}
    assert is_building_set(M55, B_next)
    v0 = rk5_chern_tuple(M55, B)
    v1 = rk5_chern_tuple(M55, B_next)
    print(f"U_{{5,5}} k4={k4} (no r3): diffs adding {{1,2}} = {{k: v1[k]-v0[k] for k in v0}} ->", {k: v1[k]-v0[k] for k in v0})

# Also with all 3 r4_sup and k3=1,2,3 r3_sup on U_{5,5}:
for k3 in range(1, len(r3_sup) + 1):
    B = gmin | set(r4_sup) | set(r3_sup[:k3])
    assert is_building_set(M55, B)
    B_next = B | {F0}
    assert is_building_set(M55, B_next)
    v0 = rk5_chern_tuple(M55, B)
    v1 = rk5_chern_tuple(M55, B_next)
    print(f"U_{{5,5}} k4=3, k3={k3}: diffs adding {{1,2}} ->", {k: v1[k]-v0[k] for k in v0})
