"""Kontrola prepočtu hybridného skóre na body (spustenie: python -m api.check_hybrid_points).

V prostredí nie je pytest, preto obyčajné asserty.
"""
from api.verdict import hybrid_points

from launcher.hybrid_fusion import FUSION_CONFIG as _C

_TC, _TP = _C["tau_cleaned"], _C["tau_partial"]
# Prípady sa odvodzujú od aktuálnych prahov, aby kontrola platila aj po ich zmene.
CASES = [
    ("cleaned", _TC, 85),
    ("cleaned", 1.0, 100),
    ("cleaned", _TC + (1 - _TC) * 0.6, 94),
    ("partially_cleaned", _TP, 40),
    ("partially_cleaned", (_TP + _TC) / 2, 55),
    ("partially_cleaned", _TC - 1e-4, 70),
    ("not_cleaned", _TP - 0.005, 0),
    ("not_cleaned", 0.0, 0),
]

for verdict, score, expected in CASES:
    got = hybrid_points(verdict, score)
    assert got == expected, (verdict, score, got, expected)

# Upratané so známym úbytkom plochy: 85 + 15·r, nezávisle od s; ostatné pásma bez zmeny.
AREA_CASES = [
    ("cleaned", 0.39, 1.0, 100),
    ("cleaned", 0.39, 0.0, 85),
    ("cleaned", 0.9, 0.5, 92),
    ("partially_cleaned", _TP, 1.0, 40),
    ("not_cleaned", 0.0, 1.0, 0),
]
for verdict, score, r, expected in AREA_CASES:
    got = hybrid_points(verdict, score, area_removal=r)
    assert got == expected, (verdict, score, r, got, expected)

# Monotónnosť naprieč pásmami: vyššie skóre nikdy nedá menej bodov.
from launcher.hybrid_fusion import FUSION_CONFIG as C


def verdict_for(s):
    return "cleaned" if s >= C["tau_cleaned"] else "partially_cleaned" if s >= C["tau_partial"] else "not_cleaned"


previous = -1
for i in range(0, 1001):
    s = i / 1000
    points = hybrid_points(verdict_for(s), s)
    assert points >= previous, (s, points, previous)
    previous = points

print("hybrid_points: ok (%d prípadov + monotónnosť)" % (len(CASES) + len(AREA_CASES)))
