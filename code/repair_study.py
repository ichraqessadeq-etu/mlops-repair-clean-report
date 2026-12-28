# -*- coding: utf-8 -*-
"""Repair of operational hallucinations by defect class, and what "clean" is worth (extension of ICAIS 2026).

Input : the artifacts already generated for ICBDAIA (GPT-4o and Claude Sonnet 4.5). No new generation.
Unit  : each artifact is first written as named files (same layout rules as shared/execute_artifacts.py);
        the detectors read exactly the files that pytest executes.
Classes: RVH (missing seed), X1 (first-party module that does not exist), X2 (package outside the environment).
Strategies
    R2  : rule-based corrector of the ICAIS paper, unchanged (icais_rules.py)
    R2x : corrected rules: seeds only the calls that are flagged, rewrites an unresolved import when one
          single module of the artifact defines every imported name
    R0  : naive LLM re-prompt, no feedback, one call
    R1  : detector report + allowed environment + list of existing files, up to 3 rounds
Oracles: (1) detectors v2, (2) pytest in the pinned environment, before and after repair,
         (3) what the repair removed (tests, assertions, functions).

    py -3.13 repair_study.py --prepare                       corpus + flagged artifacts   (free)
    py -3.13 repair_study.py --rules                         R2 and R2x                   (free)
    py -3.13 repair_study.py --estimate                      cost estimate of the API arms (free)
    py -3.13 repair_study.py --llm openai --strategy R1 --limit 10 --budget-usd 1         (PAID)
    py -3.13 repair_study.py --llm fake --strategy R1 --limit 5                            (offline check)
    py -3.13 repair_study.py --execute                       pytest, before and after     (free, resumable)
    py -3.13 repair_study.py --report                        tables                       (free)
"""
import argparse, ast, contextlib, csv, json, os, re, sys, tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "shared"          # modules of the generation study, copied unchanged
sys.path[:0] = [str(HERE), str(SRC)]
import execute_artifacts as ex
from detectors_v2 import (detect_rvh_v2, detect_iih_v2, PINNED_THIRD_PARTY, KNOWN_THIRD_PARTY,
                          ENV_SENSITIVE)
from icais_rules import repair_code as icais_r2
from source_edit import add_seed

# The published list also names xgboost, which is not installed in the environment that runs the tests. No artifact of
# the corpus imports it, but a repair could: the declared environment must be the real one.
PINNED_THIRD_PARTY.discard("xgboost")
ENVIRONMENT = ("Python 3.7.7, pandas 1.3.5, numpy 1.21.6, sklearn (scikit-learn) 1.0.2, scipy 1.7.3, mlflow 1.30.1, "
               "pytest 7.4.4, joblib 1.3.2, matplotlib 3.5.3, yaml (PyYAML) 6.0.1")
DATA = HERE / "data"
CORPUS, REPAIRS, EXEC = DATA / "corpus.json", DATA / "repairs", DATA / "execution"
CLASSES = ("RVH", "X1", "X2")
MODELS = {"openai": "gpt-4o", "haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-6", "fake": "fake"}
# Claude Sonnet 4.5, which wrote 40 artifacts, was retired from the Claude API on 30 Nov. 2026: it cannot repair.
MAX_TOKENS = {"openai": 16000, "haiku": 64000, "sonnet": 64000, "fake": 1000}
MAX_ROUNDS = 3
TEMPERATURE = 0.3            # GPT-4o only, as in the ICAIS repair calls; recent Claude models take no temperature


# ------------------------------------------------------------------ corpus
def files_of(text):
    """Named files of an artifact, as ICBDAIA's layout() writes them (data files not copied)."""
    with tempfile.TemporaryDirectory() as t:
        folder, orig = Path(t), ex.shutil.copy
        ex.shutil.copy = lambda *a, **k: None
        try:
            lay = ex.layout(text, folder)
        finally:
            ex.shutil.copy = orig
        return {n.replace("\\", "/"): (folder / n).read_text(encoding="utf-8") for n in lay["files"]}


def unresolved(name, code, files):
    """X1, full-path version. The published detector (ICBDAIA) looks at the first segment only and accepts
    `pipeline.trainer` as soon as a folder `pipeline` exists; here the whole path must lead to a file."""
    known = set(sys.stdlib_module_names) | PINNED_THIRD_PARTY | KNOWN_THIRD_PARTY | ENV_SENSITIVE
    here = Path(name).parent.as_posix()
    for n in ast.walk(ast.parse(code)):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
               [n.module] if isinstance(n, ast.ImportFrom) and n.module and n.level == 0 else []
        if isinstance(n, ast.ImportFrom) and n.level and n.module:        # from .module import x
            base = Path(name).parent
            for _ in range(n.level - 1):
                base = base.parent
            q = (base / n.module.replace(".", "/")).as_posix()
            if not any(f == f"{q}.py" or f.startswith(f"{q}/") for f in files):
                yield {"file": name, "cls": "X1", "rule": "X1_unresolved_module", "detail": "." * n.level + n.module,
                       "line": n.lineno}
        for m in mods:
            if m.split(".")[0] in known:
                continue
            path = m.replace(".", "/")
            roots = [path] + ([f"{here}/{path}"] if here != "." and not Path(name).name.startswith("test") else [])
            if not any(f == f"{q}.py" or f.startswith(f"{q}/") for q in roots for f in files):
                yield {"file": name, "cls": "X1", "rule": "X1_unresolved_module", "detail": m, "line": n.lineno}


def findings(files):
    out = []
    for n, c in files.items():
        r, i = detect_rvh_v2(c), detect_iih_v2(c, set())
        if not r["parses"]:
            out.append({"file": n, "cls": "PARSE", "rule": "syntax_error", "detail": r["parse_error"], "line": 0})
            continue
        for f in r["findings"]:
            if f["kind"] == "RVH":
                out.append({"file": n, "cls": "RVH", "rule": f["rule"], "detail": f["detail"], "line": f["lineno"]})
        for f in i["findings"]:
            if f["rule"].startswith("X1"):
                continue                                            # replaced by the full-path rule below
            out.append({"file": n, "cls": "X2", "rule": f["rule"], "detail": f["detail"], "line": f["lineno"]})
        out += unresolved(n, c, files)
    return out


def content_stats(files):
    s = Counter()
    for c in files.values():
        try:
            t = ast.parse(c)
        except SyntaxError:
            s["parse_fail"] += 1
            continue
        s["statements"] += sum(isinstance(n, ast.stmt) for n in ast.walk(t))
        for n in ast.walk(t):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                s["tests" if n.name.startswith("test") else "functions"] += 1
            elif isinstance(n, ast.Assert) or (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                                               and (n.func.attr == "raises" or n.func.attr.startswith("assert"))):
                s["asserts"] += 1
    return dict(s)


def load(p, default=None):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else default


def save(p, o):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(o, indent=1), encoding="utf-8"); tmp.replace(p)


def prepare():
    corpus = []
    for r in csv.DictReader(open(SRC / "artifacts_v2.csv", encoding="utf-8")):
        d = SRC / r["artifact"]
        f = d / "final_artifact.txt"
        text = (f if f.exists() else d / "response.txt").read_text(encoding="utf-8")
        files = files_of(text)
        fd = findings(files)
        corpus.append({"id": r["artifact"], "generator": r["model"], "generation": r["strategy"], "prompt": r["prompt"],
                       "files": files, "findings": fd, "classes": sorted({x["cls"] for x in fd} & set(CLASSES)),
                       "parses": not any(x["cls"] == "PARSE" for x in fd), "stats": content_stats(files)})
    save(CORPUS, corpus)
    fl = [c for c in corpus if c["classes"]]
    print(f"{len(corpus)} artifacts, {len(fl)} with at least one defect, "
          f"{sum(not c['parses'] for c in corpus)} with a file that does not parse")
    for g in sorted({c["generator"] for c in corpus}):
        s = [c for c in fl if c["generator"] == g]
        print(f"  {g}: {len(s)} flagged;", {k: sum(k in c["classes"] for c in s) for k in CLASSES},
              "several classes:", sum(len(c["classes"]) > 1 for c in s))


def flagged():
    return [c for c in load(CORPUS) if c["classes"]]


# ------------------------------------------------------------------ rules
def r2(files, fd):
    return {n: (icais_r2(c)["repaired"]) for n, c in files.items()}


def defined_names(code):
    try:
        t = ast.parse(code)
    except SyntaxError:
        return set()
    s = set()
    for n in t.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            s.add(n.name)
        elif isinstance(n, ast.Assign):
            s |= {x.id for x in n.targets if isinstance(x, ast.Name)}
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            s |= {(a.asname or a.name).split(".")[0] for a in n.names}
    return s


def r2x(files, fd):
    out, by = {}, defaultdict(list)
    for f in fd:
        by[f["file"]].append(f)
    pipes = {n: defined_names(c) for n, c in files.items() if not Path(n).name.startswith("test")}
    for n, c in files.items():
        if not by[n] or any(f["cls"] == "PARSE" for f in by[n]):
            out[n] = c
            continue
        t = ast.parse(c)
        lines = {f["line"] for f in by[n] if f["rule"] == "unseeded_estimator" or f["rule"] == "unseeded_sample"}
        rng = [f["detail"] for f in by[n] if f["rule"] == "unseeded_rng"]
        x1 = {f["detail"] for f in by[n] if f["cls"] == "X1"}
        names = {f["detail"].split("(")[0] for f in by[n] if f["rule"] == "unseeded_estimator"} | {"sample"}
        calls, renamed = [], []
        for node in ast.walk(t):
            if isinstance(node, ast.Call) and node.lineno in lines:
                f = node.func
                nm = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
                if nm in names and not any(k.arg == "random_state" for k in node.keywords):
                    calls.append(node)
            elif isinstance(node, ast.ImportFrom) and node.module in x1 and node.level == 0:
                want = {a.name for a in node.names}
                cand = [p for p, d in pipes.items() if p != n and (want <= d or want == {"*"})]
                if len(cand) == 1:
                    renamed.append((node, cand[0][:-3].replace("/", ".")))
        seeds = []
        if any(d.startswith(("np.", "numpy.")) for d in rng):
            seeds += ["import numpy as np", "np.random.seed(42)"]
        if any(d.startswith("random.") for d in rng):
            seeds += ["import random", "random.seed(42)"]
        if seeds:
            k = max([i + 1 for i, s in enumerate(t.body) if isinstance(s, (ast.Import, ast.ImportFrom))
                     or (i == 0 and isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))] or [0])
            at = t.body[k - 1].end_lineno if k else 0
        c = add_seed(c, calls).split("\n")        # never adds a line, so the line numbers below stay valid
        for node, new in renamed:
            c[node.lineno - 1] = re.sub(r"(\bfrom\s+)" + re.escape(node.module) + r"(\s+import\b)",
                                        r"\g<1>" + new + r"\g<2>", c[node.lineno - 1], count=1)
        if seeds:
            c[at:at] = seeds
        out[n] = "\n".join(c)
        ast.parse(out[n])
    return out


# ------------------------------------------------------------------ LLM strategies
FORMAT = ("Return every file that you change, in full, each in its own ```python block whose first line is a comment "
          "with the file path, for example `# src/train.py`. Do not return the files that you leave unchanged, and "
          "write no other text.")


def show(files):
    return "\n\n".join(f"```python\n# {n}\n{c}\n```" for n, c in files.items())


def prompt_r0(files, fd):
    return f"Improve the following MLOps Python project.\n{FORMAT}\n\n{show(files)}"


def prompt_r1(files, fd):
    rep = "\n".join(f"- {f['file']}, line {f['line']}: [{f['rule']}] {f['detail']}" for f in fd)
    return ("You are repairing an MLOps Python project. A static analyzer reports these violations:\n" + rep +
            "\n\nThe target environment provides only the Python standard library and these packages: " +
            ENVIRONMENT + ".\nThe project contains only these modules: " +
            ", ".join(files) + ".\nRepair exactly these violations and keep the purpose of the code. " + FORMAT +
            "\n\n" + show(files))


BLOCK = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S)


def merge(files, answer):
    """Apply the returned files. A block without a usable file name is used only if the project has one file."""
    new, unknown = dict(files), 0
    for b in BLOCK.findall(answer):
        first, _, rest = b.lstrip().partition("\n")
        m = re.match(r"#\s*(?:file(?:name)?:\s*)?([\w./-]+\.py)\s*$", first.strip())
        if m and ".." not in m.group(1):
            new[m.group(1).lstrip("./")] = rest
        elif len(files) == 1:
            new[next(iter(files))] = b
        else:
            unknown += 1
    return new, unknown


class Fake:
    """Offline stand-in: answers with the rule-based repair, in the requested format."""
    def __init__(self):
        self.ctx = None

    def __call__(self, prompt, temperature):
        files, fd = self.ctx
        new = r2x(files, fd)
        t = show({n: c for n, c in new.items() if c != files[n]}) or "nothing to change"
        return t, {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(t) // 4}


class Claude:
    """Recent Claude models: no sampling parameter, adaptive thinking and default effort (billed as output)."""
    def __init__(self, model, max_tokens):
        import anthropic
        if not os.environ.get("ANTHROPIC_API_KEY"):
            from getpass import getpass
            os.environ["ANTHROPIC_API_KEY"] = getpass("ANTHROPIC_API_KEY (invisible): ")
        self.api, self.model, self.cap = anthropic.Anthropic(max_retries=3), model, max_tokens

    def _send(self, prompt, cap):
        with self.api.messages.stream(model=self.model, max_tokens=cap, system="You are an expert MLOps engineer.",
                                      messages=[{"role": "user", "content": prompt}]) as st:
            return st.get_final_message()

    def check(self):
        try:
            self._send("Reply with OK.", 64)
        except Exception as e:
            sys.exit(f"API check failed, nothing was run: {type(e).__name__}: {e}")

    def __call__(self, prompt, temperature):
        import anthropic
        try:
            m = self._send(prompt, self.cap)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.BadRequestError,
                anthropic.NotFoundError) as e:
            sys.exit(f"Fatal API error, run stopped (finished artifacts are saved): {e}")
        except anthropic.APIError as e:
            return "", {"error": f"{type(e).__name__}: {e}"}
        return "".join(b.text for b in m.content if b.type == "text"), {
            "prompt_tokens": m.usage.input_tokens, "completion_tokens": m.usage.output_tokens,
            "truncated": m.stop_reason == "max_tokens", "stop_reason": m.stop_reason, "snapshot": m.model}


def client(provider):
    if provider == "fake":
        return Fake()
    from dotenv import load_dotenv
    load_dotenv(HERE / ".env", override=True)      # keys of this study, never the older ones of ICBDAIA
    import structure_first_study as sfs        # same API clients and key handling as ICBDAIA
    sfs.MAX_TOKENS = MAX_TOKENS[provider]
    c = sfs.OpenAILLM(MODELS[provider]) if provider == "openai" else Claude(MODELS[provider], MAX_TOKENS[provider])
    c.check()
    return c


def price(provider):
    return {"openai": (2.5, 10.0), "haiku": (0.10, 0.50), "sonnet": (2.0, 10.0), "fake": (0, 0)}[provider]


def out_file(arm, aid):
    return REPAIRS / arm / (aid.replace("/", "__") + ".json")


def record(arm, c, files, extra):
    fd = findings(files)
    save(out_file(arm, c["id"]), {"id": c["id"], "arm": arm, "files": files, "findings": fd,
                                  "stats": content_stats(files), "changed": files != c["files"], **extra})


def select(items, limit):
    """--limit takes a balanced pilot: generators and defect classes in turn."""
    limit = limit or len(items)      # full runs use the same rotation, so a run stopped by the budget stays balanced
    groups = defaultdict(list)
    for c in items:
        groups[(c["generator"], "+".join(c["classes"]))].append(c)
    out = []
    while len(out) < min(limit, len(items)):
        for g in sorted(groups):
            if groups[g] and len(out) < limit:
                out.append(groups[g].pop(0))
    return out


def run_llm(provider, strategy, limit, budget, generator=None):
    arm = f"{strategy}_{MODELS[provider]}"
    items = select([c for c in flagged() if generator in (None, c["generator"])], limit)
    todo = [c for c in items if not out_file(arm, c["id"]).exists()]
    print(f"{arm}: {len(todo)} artifacts to repair, budget {budget} USD")
    if not todo:
        return
    llm, spent, worst, (pi, po) = client(provider), 0.0, 0.0, price(provider)
    for k, c in enumerate(todo, 1):
        if budget and spent + 1.25 * worst > budget:
            print(f"budget guard: {spent:.2f} USD spent, stop. Run the same command again to continue."); break
        files, fd, log, cost, failed = c["files"], c["findings"], [], 0.0, False
        for rnd in range(1, (MAX_ROUNDS if strategy == "R1" else 1) + 1):
            if provider == "fake":
                llm.ctx = (files, fd)
            text, u = llm((prompt_r1 if strategy == "R1" else prompt_r0)(files, fd), TEMPERATURE)
            if u.get("error"):
                failed = True; print("   API error, artifact skipped:", u["error"][:150]); break
            cost += (u["prompt_tokens"] * pi + u["completion_tokens"] * po) / 1e6
            files, unknown = merge(files, text) if not u.get("truncated") else (files, 0)
            fd = findings(files)
            log.append({"round": rnd, **u, "answer": text, "blocks_without_name": unknown, "left": len(fd)})
            if not fd or u.get("truncated"):
                break
        spent += cost; worst = max(worst, cost)
        if not failed:
            record(arm, c, files, {"rounds": len(log), "usd": round(cost, 5), "log": log})
        print(f"[{k}/{len(todo)}] {c['id']} {c['classes']}: {len(c['findings'])} -> {len(fd)} defects, "
              f"{len(log)} round(s), total {spent:.2f} USD", flush=True)


def estimate():
    """One round, from the size of the code (3.6 characters per token, +30 % for the recent Claude tokenizer).
    Not counted: extra rounds of R1 and the thinking tokens of Claude; the pilot measures them."""
    for prov in ("openai", "haiku", "sonnet"):
        (pi, po), k = price(prov), (1.0 if prov == "openai" else 1.3) / 3.6
        for gen in ("gpt-4o", "claude-sonnet-4-5"):
            for strat in ("R0", "R1"):
                usd = 0.0
                for c in (c for c in flagged() if c["generator"] == gen):
                    bad = {f["file"] for f in c["findings"]}
                    inp = len((prompt_r1 if strat == "R1" else prompt_r0)(c["files"], c["findings"]))
                    out = sum(len(x) for n, x in c["files"].items() if strat == "R0" or n in bad)
                    usd += k * (inp * pi + out * po) / 1e6
                print(f"{strat} by {MODELS[prov]:17} on code written by {gen:17}: {usd:6.2f} USD")


# ------------------------------------------------------------------ execution
def real_tests(oc):
    """The shared parser also reads log lines such as `ERROR    pipeline:pipeline.py:21 ...` as test outcomes: drop them."""
    return {k: v for k, v in oc.items() if ".py::" in k or re.fullmatch(r"\S+\.py", k)}


def run_one(arm, aid, files, keep=None):
    base = Path(tempfile.gettempdir()) / f"icais_ext_{os.getpid()}" / arm / aid.replace("/", "__")
    ex.shutil.rmtree(base, ignore_errors=True)
    for n, c in files.items():
        p = base / n; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(c, encoding="utf-8")
        for q in p.parents:
            if q == base:
                break
            (q / "__init__.py").touch()
    for rel in ("creditcard.csv", "data/creditcard.csv", "data/raw/creditcard.csv"):
        q = base / rel; q.parent.mkdir(parents=True, exist_ok=True); ex.shutil.copy(ex.DATA, q)
    r = ex.run_pytest(base, 600)
    if keep is not None:
        keep["out"] = r.get("tail_full") or r.get("tail", "")
    ex.shutil.rmtree(base, ignore_errors=True)
    oc = real_tests(r["outcomes"])
    ok = sum(v == "PASSED" for v in oc.values())
    if r["timeout"]:
        cat = "timeout"
    elif r.get("interrupted") or (not oc and r.get("returncode") not in (0, 5)):
        cat = ex.classify_collection_error(r.get("tail_full", ""))
    elif not oc:
        cat = "no_tests_collected"
    else:
        cat = "all_pass" if all(v in ("PASSED", "SKIPPED", "XFAIL") for v in oc.values()) else "some_fail"
    return {"id": aid, "category": cat, "n_tests": len(oc), "n_passed": ok, "seconds": r["seconds"],
            "outcomes": oc, "tail": r.get("tail", "")[-1500:]}


def execute(workers):
    jobs = [("before", c["id"], c["files"]) for c in flagged()]
    for d in sorted(REPAIRS.glob("*")) if REPAIRS.exists() else []:
        jobs += [(d.name, r["id"], r["files"]) for r in map(load, sorted(d.glob("*.json")))]
    p = lambda arm, aid: EXEC / arm / (aid.replace("/", "__") + ".json")
    todo = [j for j in jobs if not p(j[0], j[1]).exists()]
    print(f"{len(jobs)} executions, {len(todo)} to run", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(run_one, *j): j for j in todo}
        for k, f in enumerate(as_completed(futs), 1):
            arm, aid, _ = futs[f]
            r = f.result(); save(p(arm, aid), r)
            print(f"[{k}/{len(todo)}] {arm} {aid}: {r['category']} {r['n_passed']}/{r['n_tests']}", flush=True)


# ------------------------------------------------------------------ report
def report():
    base = {c["id"]: c for c in flagged()}
    before = {i: load(EXEC / "before" / (i.replace("/", "__") + ".json")) for i in base}
    rows = []
    for d in sorted(REPAIRS.glob("*")):
        R = [load(f) for f in sorted(d.glob("*.json"))]
        for cls in ("all",) + CLASSES:
            S = [r for r in R if cls == "all" or cls in base[r["id"]]["classes"]]
            if not S:
                continue
            nv = lambda fd: sum(f["cls"] in CLASSES if cls == "all" else f["cls"] == cls for f in fd)
            b, a = sum(nv(base[r["id"]]["findings"]) for r in S), sum(nv(r["findings"]) for r in S)
            clean = [r for r in S if not r["findings"]]
            E = {r["id"]: load(EXEC / d.name / (r["id"].replace("/", "__") + ".json")) for r in S}
            done = [r for r in S if E[r["id"]] and before[r["id"]]]
            cat = lambda e: e["category"]
            load_ok = lambda e: cat(e) in ("all_pass", "some_fail")
            cd = [r for r in clean if E[r["id"]]]
            rows.append({"arm": d.name, "class": cls, "n": len(S), "defects_before": b, "defects_after": a,
                         "repair_rate": round(1 - a / b, 3) if b else None, "clean": len(clean),
                         "broken_syntax": sum(any(f["cls"] == "PARSE" for f in r["findings"]) and base[r["id"]]["parses"] for r in S),
                         "tests_lost": sum(r["stats"].get("tests", 0) < base[r["id"]]["stats"].get("tests", 0) for r in S),
                         "asserts_lost": sum(r["stats"].get("asserts", 0) < base[r["id"]]["stats"].get("asserts", 0) for r in S),
                         "executed": len(done),
                         "load_before": sum(load_ok(before[r["id"]]) for r in done), "load_after": sum(load_ok(E[r["id"]]) for r in done),
                         "pass_before": sum(cat(before[r["id"]]) == "all_pass" for r in done),
                         "pass_after": sum(cat(E[r["id"]]) == "all_pass" for r in done),
                         "pass_lost": sum(cat(before[r["id"]]) == "all_pass" and cat(E[r["id"]]) != "all_pass" for r in done),
                         "clean_executed": len(cd), "clean_not_loading": sum(not load_ok(E[r["id"]]) for r in cd),
                         "clean_not_passing": sum(cat(E[r["id"]]) != "all_pass" for r in cd),
                         "usd": round(sum(r.get("usd", 0) for r in S), 2)})
    if not rows:
        return print("no repair yet")
    with open(DATA / "report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    keys = [k for k in rows[0]]
    print(" | ".join(keys))
    for r in rows:
        print(" | ".join(str(r[k]) for k in keys))


def main():
    ap = argparse.ArgumentParser()
    for f in ("prepare", "rules", "estimate", "execute", "report"):
        ap.add_argument("--" + f, action="store_true")
    ap.add_argument("--llm", choices=list(MODELS)); ap.add_argument("--strategy", choices=("R0", "R1"), default="R1")
    ap.add_argument("--limit", type=int); ap.add_argument("--budget-usd", type=float, default=2.0)
    ap.add_argument("--generator", choices=("gpt-4o", "claude-sonnet-4-5"), help="repair only the code written by this model")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.prepare: prepare()
    if a.rules:
        for arm, fn in (("R2", r2), ("R2x", r2x)):
            for c in flagged():
                record(arm, c, fn(c["files"], c["findings"]), {})
        print("R2 and R2x done")
    if a.estimate: estimate()
    if a.llm: run_llm(a.llm, a.strategy, a.limit, a.budget_usd, a.generator)
    if a.execute: execute(a.workers)
    if a.report: report()


if __name__ == "__main__":
    main()
