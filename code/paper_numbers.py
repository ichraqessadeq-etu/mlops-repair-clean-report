"""Every number of the article, computed from data/ (free). Writes ../paper/numbers.json."""
import contextlib, difflib, io, json, random, statistics as st
from collections import Counter
from pathlib import Path
with contextlib.redirect_stdout(io.StringIO()):
    import compare_models as cm
from compare_models import R, E, O, corpus, before, same, ALL, ARMS, passes, new, orig, fair, preserved, self_tested, tests_edited, R0, GPT, HAIKU, R2X

import repair_study as rs
# The published corrector seeds NumPy under the alias `_np_seed`, which the detector does not follow. The seeds are real:
# they are rewritten with the usual names and the same detector is applied again.
ALIAS = (("import numpy as _np_seed\n_np_seed.random.seed(42)", "import numpy as np\nnp.random.seed(42)"),
         ("import random as _r_seed\n_r_seed.seed(42)", "import random\nrandom.seed(42)"))
for r in R["R2"].values():
    fs = dict(r["files"])
    for x, y in ALIAS:
        fs = {n: t.replace(x, y) for n, t in fs.items()}
    r["findings"] = rs.findings(fs)

NAME = {"R2": "R2", R2X: "R2x", R0: "R0", GPT: "R1G", HAIKU: "R1H"}
CL = ("RVH", "X1", "X2")
every = list(corpus.values())
gen = lambda i: corpus[i]["generator"]
flagged = [c["id"] for c in every if c["classes"]]
N = {"corpus": len(every), "flagged": len(flagged), "distinct_flagged": len({json.dumps(corpus[i]["files"], sort_keys=True) for i in flagged})}
works = lambda a, i: passes(O[a][i]) or (passes(E[a][i]) and preserved(a, i))      # fair measure, codes that passed before included


def lines(a, i):
    A, B = corpus[i]["files"], R[a][i]["files"]
    return sum(l[0] in "+-" and l[:3] not in ("+++", "---") for f in set(A) | set(B)
               for l in difflib.unified_diff(A.get(f, "").splitlines(), B.get(f, "").splitlines(), lineterm="", n=0))


def nv(fd, c=None):
    return sum(f["cls"] == c if c else f["cls"] in CL for f in fd)


for g in sorted({c["generator"] for c in every}):
    S = [i for i in flagged if gen(i) == g]
    N[f"corpus_{g}"] = {"n": sum(c["generator"] == g for c in every), "flagged": len(S), "several": sum(len(corpus[i]["classes"]) > 1 for i in S),
        "artifacts": {c: sum(c in corpus[i]["classes"] for i in S) for c in CL}, "defects": {c: sum(nv(corpus[i]["findings"], c) for i in S) for c in CL},
        "before": Counter(before[i]["category"] for i in S), "loc_median": st.median(sum(len(x.splitlines()) for x in corpus[i]["files"].values()) for i in S),
        "generation": Counter(corpus[i]["generation"] for i in S)}

rng = random.Random(42)
draws = [[rng.choice(same) for _ in same] for _ in range(4000)]
FAIR = {a: {i: fair(a, i) for i in same} for a in ARMS}


def ci(a, b):
    d = sorted(sum(FAIR[a][i] - FAIR[b][i] for i in s) / len(same) * 100 for s in draws)
    return [round(d[int(.025 * len(d))], 1), round(d[int(.975 * len(d)) - 1], 1)]


for a in ARMS:
    r = {}
    for lab, ids in (("149", same),) + ((("181", ALL),) if len(R[a]) == 181 else ()):
        clean = [i for i in ids if not R[a][i]["findings"]]
        r[lab] = {"defects_before": {c: sum(nv(corpus[i]["findings"], c) for i in ids) for c in CL}, "defects_after": {c: sum(nv(R[a][i]["findings"], c) for i in ids) for c in CL},
                  "syntax": sum(any(f["cls"] == "PARSE" for f in R[a][i]["findings"]) for i in ids), "clean": len(clean), "usd": round(sum(R[a][i].get("usd", 0) for i in ids), 4),
                  "own": sum(new(a, i) for i in ids), "own_passlost": sum(passes(before[i]) and not passes(E[a][i]) for i in ids),
                  "rounds": Counter(R[a][i].get("rounds") for i in ids), "median_lines": st.median(lines(a, i) for i in ids)}
    s = r["149"]; n = sum(FAIR[a].values())
    s |= {"orig": sum(orig(a, i) for i in same), "fair": n, "fair_broken": sum(passes(before[i]) and not works(a, i) for i in same),
          "orig_broken": sum(passes(before[i]) and not passes(O[a][i]) for i in same), "edited_in_own": sum(tests_edited(a, i) and new(a, i) for i in same),
          "preserved": sum(preserved(a, i) for i in same), "self_tested": sum(self_tested(a, i) for i in same), "self_tested_own": sum(self_tested(a, i) and new(a, i) for i in same),
          "clean_not_working": sum(not R[a][i]["findings"] and not works(a, i) for i in same), "dirty_success": sum(FAIR[a][i] and bool(R[a][i]["findings"]) for i in same),
          "fair_by_class": {c: sum(FAIR[a][i] for i in same if c in corpus[i]["classes"]) for c in CL},
          "fair_single_class": {c: [sum(FAIR[a][i] for i in same if corpus[i]["classes"] == [c]), sum(corpus[i]["classes"] == [c] and not passes(before[i]) for i in same)] for c in CL},
          }
    s |= {"usd_per_fair": round(s["usd"] / n, 5) if n else None, "usd_per_own": round(s["usd"] / s["own"], 5) if s["own"] else None,
          "usd_per_orig": round(s["usd"] / s["orig"], 5) if s["orig"] else None, "usd_per_clean": round(s["usd"] / s["clean"], 5),
          "new_files": sum(bool(set(R[a][i]["files"]) - set(corpus[i]["files"])) for i in same), "new_files_orig": sum(orig(a, i) and bool(set(R[a][i]["files"]) - set(corpus[i]["files"])) for i in same)}
    tk = [u for i in same for u in (R[a][i].get("log") or []) if isinstance(u, dict)]
    s["tokens"] = {k: sum((u.get("usage") or u).get(k, 0) or 0 for u in tk) for k in ("prompt_tokens", "completion_tokens")}
    N[NAME[a]] = r
N["pairs"] = {}
for lab, f in (("fair", fair), ("own", new), ("orig", orig)):
    P = [(a, b, *cm.mcnemar(f, a, b)) for a, b in ((HAIKU, GPT), (HAIKU, R0), (HAIKU, R2X), (GPT, R2X), (R0, R2X), (R0, GPT))]
    order, m, run = sorted(P, key=lambda x: x[4]), len(P), 0
    holm = {}
    for k, x in enumerate(order):
        run = max(run, min(1, (m - k) * x[4])); holm[x[:2]] = run
    N["pairs"][lab] = [{"a": NAME[a], "b": NAME[b], "a_only": x, "b_only": y, "p": p, "holm": holm[a, b]} | ({"diff_points": round((sum(FAIR[a].values()) - sum(FAIR[b].values())) / len(same) * 100, 1), "ci": ci(a, b)} if lab == "fair" else {}) for a, b, x, y, p in P]
C = [i for i in ALL if i not in set(same)]
N["claude32"] = {NAME[a]: {"clean": sum(not R[a][i]["findings"] for i in C), "loads": sum(E[a][i]["category"] in ("all_pass", "some_fail") for i in C), "own": sum(new(a, i) for i in C),
    "passed": sum(E[a][i]["n_passed"] for i in C), "tests": sum(E[a][i]["n_tests"] for i in C), "defects": sum(nv(R[a][i]["findings"]) for i in C),
    "outcomes": Counter(v for i in C for v in E[a][i]["outcomes"].values()), "cats": Counter(E[a][i]["category"] for i in C), "usd": round(sum(R[a][i].get("usd", 0) for i in C), 3)} for a in ARMS if len(R[a]) == 181}
out = Path(__file__).resolve().parent.parent / "paper"; out.mkdir(exist_ok=True)
(out / "numbers.json").write_text(json.dumps(N, indent=1), encoding="utf-8")
print(json.dumps(N))
