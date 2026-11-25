"""Timed re-implementation drills.

    python drill.py list                     # algorithms and their test names
    python drill.py start knn                # blank copy in practice/, timer starts
    python drill.py check knn                # test your latest practice file + time taken
    python drill.py check knn practice/knn_20261125_1830.py
    python drill.py progress                 # your private progress table

Your practice files and progress log live in practice/ (git-ignored), so the
tested implementation in mlscratch/ is never overwritten and your progress
stays on your machine.
"""
import csv
import glob
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
TIME_LIMIT_MIN = 25

ALGOS = {
    "linear_regression": "linear_regression",
    "logistic_regression": "logistic_regression",
    "knn": "knn",
    "naive_bayes": "naive_bayes",
    "kmeans": "kmeans",
    "decision_tree": "decision_tree",
    "random_forest": "random_forest",
    "gradient_boosting": "gradient_boosting",
    "svm": "svm",
    "pca": "pca",
    "mlp": "mlp",
    "attention": "attention",
}


def start(algo):
    stub = os.path.join(ROOT, "mlscratch", f"{algo}.py")
    os.makedirs(os.path.join(ROOT, "practice"), exist_ok=True)
    dest = os.path.join(ROOT, "practice", f"{algo}_{datetime.now():%Y%m%d_%H%M}.py")
    # Keep only the docstring and signatures: strip bodies to NotImplementedError.
    src = open(stub).read()
    if algo == "linear_regression":  # the worked example: give a blank version
        src = src.split("import numpy as np")[0] + (
            "import numpy as np\n\n\nclass LinearRegression:\n"
            "    def __init__(self, method=\"closed_form\", lr=0.1, n_iters=5000, l2=0.0):\n"
            "        raise NotImplementedError\n\n"
            "    def fit(self, X, y):\n        raise NotImplementedError\n\n"
            "    def predict(self, X):\n        raise NotImplementedError\n")
    shutil.copy(stub, dest) if algo != "linear_regression" else open(dest, "w").write(src)
    print(f"Drill started {datetime.now():%H:%M}. Limit: {TIME_LIMIT_MIN} min.")
    print(f"Edit: {os.path.relpath(dest, ROOT)}")
    print(f"Then: python drill.py check {algo}")


def check(algo, path=None):
    if path is None:
        files = sorted(glob.glob(os.path.join(ROOT, "practice", f"{algo}_*.py")))
        if not files:
            sys.exit(f"No practice file for {algo}. Run: python drill.py start {algo}")
        path = files[-1]
    minutes = (time.time() - os.path.getctime(path)) / 60
    env = dict(os.environ, DRILL_FILE=os.path.abspath(path), DRILL_ALGO=algo)
    test_key = ALGOS[algo]
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          "-W", "ignore", "-k", test_key, os.path.join(ROOT, "tests")],
                         env=env, capture_output=True, text=True)
    print(run.stdout[-3000:], run.stderr[-1000:], sep="")
    code = run.returncode
    if code == 0 and "skipped" in run.stdout.splitlines()[-1]:
        code = 1  # an unfinished attempt (NotImplementedError) is not a pass
    verdict = "within" if minutes <= TIME_LIMIT_MIN else "OVER"
    log = os.path.join(ROOT, "practice", "progress_log.csv")
    new = not os.path.exists(log)
    with open(log, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["date", "algorithm", "passed", "minutes", "file"])
        w.writerow([f"{datetime.now():%Y-%m-%d %H:%M}", algo, code == 0,
                    round(minutes), os.path.basename(path)])
    print(f"\nTime since start: {minutes:.0f} min ({verdict} the {TIME_LIMIT_MIN}-min limit).")
    print("PASSED" if code == 0 else "Not passed yet ('skipped' = a method still raises NotImplementedError).")
    sys.exit(code)


def progress():
    log = os.path.join(ROOT, "practice", "progress_log.csv")
    rows = list(csv.DictReader(open(log))) if os.path.exists(log) else []
    print(f"{'algorithm':20s} {'attempts':>8s} {'passed':>7s} {'best min':>9s} {'last':>17s}")
    for a in ALGOS:
        r = [x for x in rows if x["algorithm"] == a]
        ok = [int(x["minutes"]) for x in r if x["passed"] == "True"]
        print(f"{a:20s} {len(r):8d} {len(ok):7d} {(min(ok) if ok else '-'):>9} "
              f"{(r[-1]['date'] if r else '-'):>17s}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in {"list", "start", "check", "progress"}:
        sys.exit(__doc__)
    if sys.argv[1] == "list":
        for a in ALGOS:
            print(a)
        sys.exit(0)
    if sys.argv[1] == "progress":
        progress()
        sys.exit(0)
    if len(sys.argv) < 3 or sys.argv[2] not in ALGOS:
        sys.exit(f"Pick one of: {', '.join(ALGOS)}")
    if sys.argv[1] == "start":
        start(sys.argv[2])
    else:
        check(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
