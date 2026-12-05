"""Screen one training variant on selected holdouts (fast LOO probe).

Usage:
    python3 screen.py --holdouts p01,p04 -- [extra train.py args...]

For each holdout, trains with the extra args, runs the resulting model
on the held-out snapshot, and scores it with the official checker.
Prints one line per holdout. Scratch files live under .validate-tmp/
and are removed at the end.
"""

import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validate  # noqa: E402


def main(argv):
    holdouts = ["p01", "p04"]
    extra = []
    i = 0
    while i < len(argv):
        if argv[i] == "--holdouts":
            i += 1
            holdouts = argv[i].split(",")
        elif argv[i] == "--":
            extra = argv[i + 1:]
            break
        else:
            raise SystemExit("unknown argument: %s" % argv[i])
        i += 1
    os.makedirs(validate.TMP, exist_ok=True)
    try:
        for holdout in holdouts:
            model_path = os.path.join(validate.TMP, "main-screen.py")
            cmd = [sys.executable, os.path.join(HERE, "train.py"),
                   "--holdout", holdout, "--out", model_path] + extra
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=600)
            if proc.returncode != 0:
                raise RuntimeError("train.py failed: %s"
                                   % proc.stderr[-500:])
            answer = validate.run_main(model_path, holdout)
            score, passed = validate.check(holdout, answer)
            print("  %s  score %.2f  %s   [%s]"
                  % (holdout, score, "pass" if passed else "FAIL",
                     " ".join(extra) or "baseline"), flush=True)
    finally:
        shutil.rmtree(validate.TMP, ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1:])
