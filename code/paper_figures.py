"""Figures and tables of the article, from ../paper/numbers.json (paper_numbers.py)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
P = Path(__file__).resolve().parent.parent / "paper"
N = json.loads((P / "numbers.json").read_text(encoding="utf-8"))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666", "hatch.linewidth": .5})
ORDER = ["R2", "R2x", "R0", "R1G", "R1H"]
LAB = {"R2": "R2\npublished rules", "R2x": "R2x\nextended rules", "R0": "R0 Haiku\nno information", "R1G": "R1 GPT-4o\nguided", "R1H": "R1 Haiku\nguided"}
S = {k: N[k]["149"] for k in ORDER}

fig, ax = plt.subplots(figsize=(6.3, 2.7))
C = (("own", "Returned tests", "#a9cbea"), ("orig", "Original tests", "#4a8ccc"), ("fair", "Content-preserving", "#12406f"))
for j, (k, lab, col) in enumerate(C):
    x = [i + (j - 1) * .27 for i in range(5)]
    ax.bar(x, [S[a][k] for a in ORDER], .25, color=col, label=lab)
    for xi, a in zip(x, ORDER):
        ax.text(xi, S[a][k] + 1, S[a][k], ha="center", va="bottom", fontsize=8, color="#222")
ax.set_xticks(range(5), [LAB[a] for a in ORDER]); ax.set_ylabel("New successes (of 133)"); ax.set_ylim(0, 125)
ax.tick_params(axis="x", length=0); ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8.5)
fig.tight_layout(); fig.savefig(P / "fig_criteria.pdf"); fig.savefig(P / "fig_criteria.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.3, 2.3))
for i, a in enumerate(reversed(ORDER)):
    s = S[a]; ok = s["clean"] - s["clean_not_working"]; left = 0
    for v, col, tc in ((ok, "#12406f", "white"), (s["clean_altered"], "#a9cbea", "#222"),
                       (s["clean_not_working"] - s["clean_altered"], "#e8943a", "#222"), (149 - s["clean"], "#dcdcdc", "#222")):
        ax.barh(i, v, .62, left=left, color=col, edgecolor="white", linewidth=1.5)
        if v:
            ax.text(left + v / 2, i, v, ha="center", va="center", fontsize=8.5, color=tc)
        left += v
ax.set_yticks(range(5), [LAB[a].replace("\n", ", ") for a in reversed(ORDER)]); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 149); ax.set_xlabel("Artifacts (149)")
h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#12406f", "#a9cbea", "#e8943a", "#dcdcdc")]
fig.legend(h, ["Clean and working", "Clean, passes only with altered tests", "Clean, fails", "Still flagged"], frameon=False, ncol=4, loc="upper center", fontsize=8.5)
fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig(P / "fig_clean.pdf"); fig.savefig(P / "fig_clean.png", dpi=150)

# ---------------------------------------------------------------- tables
g, c = N["corpus_gpt-4o"], N["corpus_claude-sonnet-4-5"]
T = "".join(f"{n} & {g['artifacts'][k]} & {g['defects'][k]} & {c['artifacts'][k]} & {c['defects'][k]}\\\\\n" for k, n in
            (("RVH", "RVH: missing seed"), ("X1", "X1: project module that does not exist"), ("X2", "X2: package outside the environment")))
T += f"\\midrule\nAny defect & {g['flagged']} & {sum(g['defects'].values())} & {c['flagged']} & {sum(c['defects'].values())}\\\\\n"
(P / "tab_corpus.tex").write_text(T, encoding="utf-8")

n2 = {"R2": "R2, published rules", "R2x": "R2x, extended rules", "R0": "R0, Haiku", "R1G": "R1, GPT-4o", "R1H": "R1, Haiku"}
T = f"Before repair & {' & '.join(str(S['R2']['defects_before'][k]) for k in ('RVH', 'X1', 'X2'))} & 0 & 0\\\\\n\\midrule\n"
for a in ORDER:
    s = S[a]; T += f"{n2[a]} & {' & '.join(str(s['defects_after'][k]) for k in ('RVH', 'X1', 'X2'))} & {s['clean']} & {s['median_lines']:g}\\\\\n"
(P / "tab_repair.tex").write_text(T, encoding="utf-8")

usd = lambda v, d=4: "n/a" if v is None else "0" if v == 0 else f"{v:.{d}f}"
rows = [("New successes, returned tests", "own", str), ("New successes, original tests", "orig", str), ("New successes, content-preserving", "fair", str),
        ("Regressions, content-preserving", "fair_broken", str), ("Test content preserved (of 149)", "preserved", str), ("Tests that check their own copy", "self_tested", str), None,
        ("Total cost (USD)", "usd", lambda v: usd(v, 2)), ("Cost per clean artifact", "usd_per_clean", usd), ("Cost per success, returned tests", "usd_per_own", usd),
        ("Cost per success, content-preserving", "usd_per_fair", usd)]
(P / "tab_success.tex").write_text("".join("\\midrule\n" if r is None else f"{r[0]} & {' & '.join(r[2](S[a][r[1]]) for a in ORDER)}\\\\\n" for r in rows), encoding="utf-8")

n3 = {"R2x": "R2x", "R0": "R0 Haiku", "R1G": "R1 GPT-4o", "R1H": "R1 Haiku"}
pv = lambda p: "$<0.001$" if p < .001 else f"{p:.3f}" if p < .1 else f"{p:.2f}"
q = {k: {(x["a"], x["b"]): x for x in v} for k, v in N["pairs"].items()}
T = ""
for (a, b), x in q["fair"].items():
    T += f"{n3[a]} vs {n3[b]} & {x['a_only']}/{x['b_only']} & ${x['diff_points']:+.1f}$ (${x['ci'][0]:.1f}$ to ${x['ci'][1]:.1f}$) & {pv(x['holm'])}"
    T += "".join(f" & {q[k][a, b]['a_only']}/{q[k][a, b]['b_only']} & {pv(q[k][a, b]['holm'])}" for k in ("own", "orig")) + "\\\\\n"
(P / "tab_pairs.tex").write_text(T, encoding="utf-8")

# successes by defect class (content-preserving criterion); an artifact counts in every class that it carries
C3 = (("RVH", "RVH: missing seed"), ("X1", "X1: project module that does not exist"), ("X2", "X2: package outside the environment"))
T = "".join(f"{lab} & {N['by_class'][c]['possible']} & " + " & ".join(str(N["by_class"][c][a]) for a in ORDER) + "\\\\\n" for c, lab in C3)
(P / "tab_class.tex").write_text(T, encoding="utf-8")

# causes of the failures that remain in clean artifacts
F = N["failures"]; A3 = ("R2x", "R1G", "R1H")
T = "".join(f"{k} & " + " & ".join(f"{F[a]['tests'].get(k, 0)} & {F[a]['artifacts'].get(k, 0)}" for a in A3) + "\\\\\n" for k in F["order"])
T += "\\midrule\nAll & " + " & ".join(f"{F[a]['n_tests']} & {F[a]['n_artifacts']}" for a in A3) + "\\\\\n"
(P / "tab_failures.tex").write_text(T, encoding="utf-8")
