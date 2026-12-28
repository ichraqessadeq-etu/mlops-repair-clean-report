"""Neutral check, free: run the ORIGINAL test files on the repaired source code (149 codes written by GPT-4o).
Test files added or edited by the repair are ignored. Results in data/original_tests/<arm>/."""
import re, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
import repair_study as rs

is_test = lambda f: bool(re.match(r"(test_.*|.*_test|conftest)\.py$", f.split("/")[-1]))
OUT = rs.DATA / "original_tests"
path = lambda arm, i: OUT / arm / (i.replace("/", "__") + ".json")
corpus = {c["id"]: c for c in rs.flagged() if c["generator"] == "gpt-4o"}


def main(workers=4):
    jobs, reused = [], 0
    for arm in ("R0_claude-haiku-5-5", "R1_claude-haiku-5-5", "R1_gpt-4o", "R2x", "R2"):
        for i, c in corpus.items():
            if path(arm, i).exists():
                continue
            rep = rs.load(rs.out_file(arm, i))["files"]
            files = {f: s for f, s in rep.items() if not is_test(f)} | {f: s for f, s in c["files"].items() if is_test(f)}
            if files == rep:                         # tests untouched: the recorded run is already the answer
                rs.save(path(arm, i), rs.load(rs.EXEC / arm / path(arm, i).name)); reused += 1
            else:
                jobs.append((arm, i, files))
    print(f"{reused} reused, {len(jobs)} to run", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(rs.run_one, a + "_orig", i, f): (a, i) for a, i, f in jobs}
        for k, f in enumerate(as_completed(futs), 1):
            a, i = futs[f]; r = f.result(); rs.save(path(a, i), r)
            print(f"[{k}/{len(jobs)}] {a} {i}: {r['category']} {r['n_passed']}/{r['n_tests']}", flush=True)


if __name__ == "__main__":
    main()
