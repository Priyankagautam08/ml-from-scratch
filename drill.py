"""Timed re-implementation drills.

    python drill.py list                     # algorithms and their test names
    python drill.py start knn                # blank copy in practice/, timer starts
    python drill.py check knn                # test your latest practice file + time taken
    python drill.py check knn practice/knn_20261125_1830.py

Your practice files live in practice/ (git-ignored), so the tested
implementation in mlscratch/ is never overwritten.
"""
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
    code = subprocess.call([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                            "-W", "ignore", "-k", test_key, os.path.join(ROOT, "tests")], env=env)
    verdict = "within" if minutes <= TIME_LIMIT_MIN else "OVER"
    print(f"\nTime since start: {minutes:.0f} min ({verdict} the {TIME_LIMIT_MIN}-min limit).")
    if code == 0:
        print("Note: 'skipped' means a method still raises NotImplementedError.")
    sys.exit(code)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in {"list", "start", "check"}:
        sys.exit(__doc__)
    if sys.argv[1] == "list":
        for a in ALGOS:
            print(a)
        sys.exit(0)
    if len(sys.argv) < 3 or sys.argv[2] not in ALGOS:
        sys.exit(f"Pick one of: {', '.join(ALGOS)}")
    if sys.argv[1] == "start":
        start(sys.argv[2])
    else:
        check(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
