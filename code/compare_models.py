"""Haiku vs GPT-4o vs rules, on the same codes. Free, reads data/ only.
Strict success = all tests pass after repair, not before, and no collected test was removed or lost assertions."""
import ast, json, re
from functools import cache
from math import comb
from pathlib import Path

D = Path(__file__).resolve().parent / "data"
load = lambda p: json.loads(p.read_text(encoding="utf-8"))
folder = lambda p: {r["id"]: r for r in map(load, sorted(p.glob("*.json")))}
GPT, HAIKU, R2X = "R1_gpt-4o", "R1_claude-haiku-5-5", "R2x"
corpus = {c["id"]: c for c in load(D / "corpus.json")}
before = folder(D / "execution/before")
R = {a: folder(D / "repairs" / a) for a in (R2X, GPT, HAIKU)}
E = {a: folder(D / "execution" / a) for a in R}
same = sorted(R[GPT])                                   # the 149 codes repaired by both models


def tests(files):
    """name -> number of assertions, in the files that pytest collects (duplicates in source files never run)."""
    t = {}
    for f, s in files.items():
        if re.match(r"(test_.*|.*_test)\.py$", f.split("/")[-1]):
            try:
                tree = ast.parse(s)
            except SyntaxError:
                continue
            for n in ast.walk(tree):
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test"):
                    t[n.name] = t.get(n.name, 0) + sum(isinstance(m, ast.Assert) for m in ast.walk(n))
    return t


@cache
def weakened(a, i):
    x, y = tests(corpus[i]["files"]), tests(R[a][i]["files"])
    return any(k not in y or y[k] < x[k] for k in x)


passes = lambda e: e["category"] == "all_pass"
new = lambda a, i: passes(E[a][i]) and not passes(before[i])
strict = lambda a, i: new(a, i) and not weakened(a, i)


def mcnemar(f, a, b):
    x, y = sum(f(a, i) and not f(b, i) for i in same), sum(f(b, i) and not f(a, i) for i in same)
    n = x + y
    return x, y, min(1, 2 * sum(comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n) if n else 1


for a in R:
    usd, n, s = sum(R[a][i].get("usd", 0) for i in same), sum(new(a, i) for i in same), sum(strict(a, i) for i in same)
    print(f"{a}: {len(same)} codes, clean {sum(not R[a][i]['findings'] for i in same)}, new successes {n}, strict {s}, "
          f"weakened (all) {sum(weakened(a, i) for i in same)}, {usd:.3f} USD, per code {usd/len(same):.4f}, "
          f"per success {usd/n:.4f}, per strict success {usd/s:.4f}")
for a, b in ((HAIKU, GPT), (HAIKU, R2X), (GPT, R2X)):
    print(a, "vs", b, "| new: %d/%d p=%.3g" % mcnemar(new, a, b), "| strict: %d/%d p=%.3g" % mcnemar(strict, a, b))


# ---------------------------------------------------------------- R0 (no information) vs R1 (guided), same model
R0 = "R0_claude-haiku-5-5"
R[R0], E[R0] = folder(D / "repairs" / R0), folder(D / "execution" / R0)
ALL = sorted(R[R0])
is_test = lambda f: bool(re.match(r"(test_.*|.*_test|conftest)\.py$", f.split("/")[-1]))


@cache
def tests_edited(a, i):
    """Any change to a test file, even if no test or assertion was lost."""
    o, n = corpus[i]["files"], R[a][i]["files"]
    return any(o.get(f) != n.get(f) for f in set(o) | set(n) if is_test(f))


print("\nR0 vs R1, Haiku")
for name, ids in (("all", ALL), ("gpt-4o codes", same), ("claude codes", [i for i in ALL if i not in set(same)])):
    print(f" {name} ({len(ids)})")
    for a in (R0, HAIKU):
        f = [i for i in ids if new(a, i)]
        dirty = sum(bool(R[a][i]["findings"]) for i in f)
        usd = sum(R[a][i].get("usd", 0) for i in ids)
        st = sum(strict(a, i) for i in ids)
        print(f"  {a}: defects {sum(len(R[a][i]['findings']) for i in ids)}, clean {sum(not R[a][i]['findings'] for i in ids)}, "
              f"new successes {len(f)} (still flagged {dirty}, test files edited {sum(tests_edited(a, i) for i in f)}), strict {st}, "
              f"strict and clean {sum(strict(a, i) and not R[a][i]['findings'] for i in ids)}, "
              f"test files untouched {sum(new(a, i) and not tests_edited(a, i) for i in ids)}, "
              f"broken {sum(passes(before[i]) and not passes(E[a][i]) for i in ids)}, "
              f"weakened {sum(weakened(a, i) for i in ids)}, usd {usd:.3f}")
    keep = same
    same = ids                                          # mcnemar() reads this list
    for lab, f in (("new", new), ("strict", strict), ("strict+clean", lambda a, i: strict(a, i) and not R[a][i]["findings"]),
                   ("tests untouched", lambda a, i: new(a, i) and not tests_edited(a, i))):
        print(f"  {lab}: R0 only/R1 only %d/%d p=%.3g" % mcnemar(f, R0, HAIKU))
    same = keep


# ---------------------------------------------------------------- same repairs, ORIGINAL test files (original_tests.py)
O = {a: folder(D / "original_tests" / a) for a in (R0, HAIKU)}
print("\nOriginal test files, 149 codes")
orig = lambda a, i: passes(O[a][i]) and not passes(before[i])
for a in O:
    cats = {}
    for i in same:
        cats[O[a][i]["category"]] = cats.get(O[a][i]["category"], 0) + 1
    print(f"  {a}: n {len(O[a])}, new successes {sum(orig(a, i) for i in same)}, "
          f"broken {sum(passes(before[i]) and not passes(O[a][i]) for i in same)}, "
          f"tests passed {sum(O[a][i]['n_passed'] for i in same)}, {cats}")
print("  tests passed before repair", sum(before[i]["n_passed"] for i in same))
print("  new: R0 only/R1 only %d/%d p=%.3g" % mcnemar(orig, R0, HAIKU))
print("  success with final tests but not with original: R0 %d, R1 %d" % tuple(
    sum(new(a, i) and not orig(a, i) for i in same) for a in (R0, HAIKU)))
okt = [i for i in same if not any(f["cls"] == "X1" and is_test(f["file"]) for f in corpus[i]["findings"])]
keep, same = same, okt                                  # original tests that import only modules that exist
print(f"  subset whose original tests import only existing modules: {len(okt)} codes, new successes R0 "
      f"{sum(orig(R0, i) for i in okt)}, R1 {sum(orig(HAIKU, i) for i in okt)}, R0 only/R1 only %d/%d p=%.3g" % mcnemar(orig, R0, HAIKU))
same = keep


# ---------------------------------------------------------------- all strategies, original test files
print("\nAll strategies, original test files, 149 codes")
R["R2"], E["R2"] = folder(D / "repairs/R2"), folder(D / "execution/R2")
ARMS = ("R2", R2X, R0, GPT, HAIKU)
for a in ARMS:
    O[a] = folder(D / "original_tests" / a)
    n, usd = sum(orig(a, i) for i in same), sum(R[a][i].get("usd", 0) for i in same)
    print(f"  {a}: n {len(O[a])}, new successes own tests {sum(new(a, i) for i in same)}, original {n}, broken "
          f"{sum(passes(before[i]) and not passes(O[a][i]) for i in same)}, tests passed {sum(O[a][i]['n_passed'] for i in same)}, "
          f"clean {sum(not R[a][i]['findings'] for i in same)}, clean but failing original "
          f"{sum(not R[a][i]['findings'] and not passes(O[a][i]) for i in same)}, usd {usd:.3f}, per success "
          f"{usd / n if n else float('nan'):.4f}, loads {sum(O[a][i]['category'] in ('all_pass', 'some_fail') for i in same)}")
for a, b in ((HAIKU, GPT), (HAIKU, R2X), (GPT, R2X), (R0, R2X), (R0, GPT)):
    print("  ", a, "vs", b, "%d/%d p=%.3g" % mcnemar(orig, a, b))


# ---------------------------------------------------------------- fair measure: test content preserved
class Norm(ast.NodeTransformer):
    """Drop what a legitimate repair may change in a test: import lines and seeds."""
    def visit_Import(self, n): return None
    visit_ImportFrom = visit_Import

    def visit_Call(self, n):
        self.generic_visit(n)
        n.keywords = [k for k in n.keywords if k.arg not in ("random_state", "seed")]
        return n

    def visit_Expr(self, n):
        self.generic_visit(n)
        return None if isinstance(n.value, ast.Call) and "seed" in ast.unparse(n.value.func).split(".")[-1] else n


def content(files):
    """Non-import statements of the test files, as a multiset (a test file may be renamed)."""
    out = []
    for f, s in files.items():
        if is_test(f):
            try:
                out += [ast.dump(n) for n in Norm().visit(ast.parse(s)).body]
            except SyntaxError:
                out.append(s)
    return out


@cache
def preserved(a, i):
    x, y = content(corpus[i]["files"]), content(R[a][i]["files"])
    return all(y.count(k) >= x.count(k) for k in set(x)) and not self_tested(a, i)


def bound(files):
    """(names imported, names defined or assigned outside test functions) in the test files."""
    imp, own = set(), set()
    for f, s in files.items():
        if is_test(f):
            try:
                tree = ast.parse(s)
            except SyntaxError:
                continue
            stack = list(tree.body)
            while stack:
                n = stack.pop()
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    imp |= {(k.asname or k.name).split(".")[0] for k in n.names}
                elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    own.add(n.name)
                elif isinstance(n, ast.Assign):
                    own |= {t.id for g in n.targets for t in ast.walk(g) if isinstance(t, ast.Name)}
                else:                                   # try / if / with blocks
                    stack += [m for m in ast.iter_child_nodes(n) if isinstance(m, (ast.stmt, ast.ExceptHandler))]
    return imp, own


@cache
def self_tested(a, i):
    """The test file now defines itself a name that it used to import from the project."""
    (imp, own), (_, own2) = bound(corpus[i]["files"]), bound(R[a][i]["files"])
    return bool(imp & (own2 - own))


# success = the original tests pass, or the returned tests pass and only imports, seeds or additions differ
fair = lambda a, i: not passes(before[i]) and (passes(O[a][i]) or (passes(E[a][i]) and preserved(a, i)))
print("\nFair measure (original tests, imports and seeds may be repaired), 149 codes")
for a in ARMS:
    n, usd = sum(fair(a, i) for i in same), sum(R[a][i].get("usd", 0) for i in same)
    lost = sum(passes(before[i]) and not (passes(O[a][i]) or passes(E[a][i]) and preserved(a, i)) for i in same)
    print(f"  {a}: successes {n}, broken {lost}, usd per success {usd / n if n else float('nan'):.4f}, "
          f"test content preserved {sum(preserved(a, i) for i in same)}, "
          f"tests that test their own copy {sum(self_tested(a, i) for i in same)} (own-test successes: "
          f"{sum(self_tested(a, i) and new(a, i) for i in same)})")
for a, b in ((R0, HAIKU), (HAIKU, GPT), (HAIKU, R2X), (GPT, R2X), (R0, R2X), (R0, GPT)):
    print("  ", a, "vs", b, "%d/%d p=%.3g" % mcnemar(fair, a, b))
