"""Agreement between the manual answers and the automatic rule. Usage: py -3.13 review_agreement.py ../manual_check/answers.csv"""
import csv, sys
from pathlib import Path
rd = lambda p: {r["numero"]: r for r in csv.DictReader(open(p, encoding="utf-8-sig"), delimiter=";")}
key, ans = rd(Path(__file__).resolve().parent.parent / "manual_check/key.csv"), rd(sys.argv[1])
P = [(key[k]["regle_automatique"], ans[k]["reponse"]) for k in key if ans.get(k, {}).get("reponse") in ("oui", "non")]
print(f"{len(P)} answers used, {len(key) - len(P)} missing or unsure")
if P:
    po = sum(a == b for a, b in P) / len(P)
    pe = sum(sum(a == v for a, _ in P) * sum(b == v for _, b in P) for v in ("oui", "non")) / len(P) ** 2
    print(f"agreement {po:.1%}, Cohen's kappa {(po - pe) / (1 - pe):.2f}" if pe < 1 else f"agreement {po:.1%}")
    for k in key:
        r = ans.get(k, {})
        if r.get("reponse") != key[k]["regle_automatique"]:
            print(k, key[k]["strategie"], key[k]["code"], "rule:", key[k]["regle_automatique"], "manual:", r.get("reponse"), r.get("remarque"))
