"""Set up a workspace and grade it stage by stage. Supplied code, written by Claude.

python3 grade.py --init PATH          copy the starter files, keeping any that already exist
python3 grade.py --stage 2            run the tests of stages 1 and 2 on ./ppe
python3 grade.py --stage 2 --only     run stage 2 alone
python3 grade.py --all --report completion.json
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = json.loads((ROOT / "project.json").read_text(encoding="utf-8"))["stages"]


def init(target):
    for s in STAGES:
        start = ROOT / "stages" / s["id"] / "starter"
        for src in sorted(p for p in start.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
            dst = target / src.relative_to(start)
            if dst.exists():
                print("kept   ", dst)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            print("created", dst)


def grade(stage, workspace):
    tests = ROOT / "stages" / stage["id"] / "tests"
    env = {**os.environ, "PYTHONPATH": f"{workspace}{os.pathsep}{ROOT}", "PYTHONDONTWRITEBYTECODE": "1"}
    start = time.time()
    try:
        r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(tests)], cwd=tests, env=env,
                           capture_output=True, text=True, timeout=120)
        log, code = r.stderr, r.returncode
    except subprocess.TimeoutExpired:
        log, code = "timed out after 120 s", 1
    ran = re.search(r"^Ran (\d+) test", log, re.M)
    n = int(ran[1]) if ran else 0
    passed = code == 0 and n > 0 and "skipped=" not in log
    return {"id": stage["id"], "status": "pass" if passed else "fail", "tests": n,
            "seconds": round(time.time() - start, 2), "log": "" if passed else log}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", type=Path, metavar="PATH")
    p.add_argument("--stage", type=int, choices=range(1, len(STAGES) + 1))
    p.add_argument("--only", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--solution", action="store_true")
    p.add_argument("--path", type=Path, default=ROOT, help="folder that contains ppe/ (default: this project)")
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.init:
        return init(a.init.resolve())
    if not (a.stage or a.all):
        p.error("choose --stage N or --all")
    workspace = ROOT / "solution" if a.solution else a.path.resolve()
    if not (workspace / "ppe" / "__init__.py").is_file():
        p.error(f"no ppe/ package in {workspace}; run --init first")
    last = len(STAGES) if a.all else a.stage
    chosen = STAGES[last - 1:last] if a.only and not a.all else STAGES[:last]
    with ThreadPoolExecutor() as pool:
        results = list(pool.map(lambda s: grade(s, workspace), chosen))
    for r in results:
        print(f"{r['status'].upper():4}  {r['id']}  ({r['tests']} tests, {r['seconds']} s)")
    for r in results:
        if r["log"]:
            print(f"\n--- {r['id']}\n{r['log']}")
    ok = all(r["status"] == "pass" for r in results)
    if a.report:
        a.report.write_text(json.dumps({"mode": "reference" if a.solution else "learner", "stages": results,
                                        "complete": ok and len(chosen) == len(STAGES) and not a.solution}, indent=1))
    sys.exit(not ok)


if __name__ == "__main__":
    main()
