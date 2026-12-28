"""Why clean artifacts still fail, free: runs again the clean artifacts whose returned tests do not all pass, and keeps one
message per failed test. Writes data/failure_messages.json."""
import contextlib, io, os, re
from concurrent.futures import ThreadPoolExecutor, as_completed
os.environ["COLUMNS"] = "400"                     # pytest cuts its summary lines at the width of the terminal
import repair_study as rs
with contextlib.redirect_stdout(io.StringIO()):
    from compare_models import R, E, same, passes, GPT, HAIKU, R2X

OUT = rs.DATA / "failure_messages.json"


def one(arm, i):
    keep = {}
    r = rs.run_one(arm + "_msg", i, R[arm][i]["files"], keep=keep)
    lines = re.findall(r"^(?:FAILED|ERROR) (\S+\.py\S*)(?: - (.*))?$", keep.get("out", ""), re.M)
    return {"arm": arm, "id": i, "recorded": E[arm][i]["category"], "category": r["category"], "n_tests": r["n_tests"],
            "n_passed": r["n_passed"], "messages": [[a, b[:300]] for a, b in dict(lines).items()], "tail": keep.get("out", "")[-6000:]}


if __name__ == "__main__":
    jobs = [(a, i) for a in (R2X, GPT, HAIKU) for i in same if not R[a][i]["findings"] and not passes(E[a][i])]
    res = []
    with ThreadPoolExecutor(4) as pool:
        for k, f in enumerate(as_completed([pool.submit(one, *j) for j in jobs]), 1):
            res.append(f.result()); print(k, len(jobs), res[-1]["arm"], res[-1]["id"], res[-1]["category"], len(res[-1]["messages"]), flush=True)
    res.sort(key=lambda r: (r["arm"], r["id"])); rs.save(OUT, res)
