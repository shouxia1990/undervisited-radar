"""Validate the regenerated main.py with the kit's official checker.

* Leave-one-snapshot-out: for each practice snapshot p01..p12, train on
  the other 11 (train.py --holdout), run the resulting main.py on the
  held-out snapshot, and score it with the official checker at bar 0.4.
* Self-test: run the shipped main.py (fitted on all 12) on all 12 practice
  snapshots plus the brief's ex1 example.

Usage: python3 validate.py [--kit KITDIR] [-- <extra train.py args...>]
Prints a per-case score table and a pass/fail summary. Only the standard
library is used; scratch files live under .validate-tmp/ and are removed
at the end.
"""

import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.environ.get(
    "RADAR_KIT",
    "/home/hatch/workspace/makefun/radar-roblox-kit"
    "/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit",
)
CHECKER = os.path.join(KIT, "examples", "reference", "checker", "pack",
                       "main.ts")
SNAP_IDS = ["p%02d" % i for i in range(1, 13)]
TMP = os.path.join(HERE, ".validate-tmp")


def run_main(main_py, case_id):
    """Run main.py on one case via env-dir overrides; return output path."""
    in_dir = os.path.join(TMP, "in")
    out_dir = os.path.join(TMP, "out")
    for d in (in_dir, out_dir):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    shutil.copy(os.path.join(KIT, "examples", "input", case_id + ".in"),
                os.path.join(in_dir, case_id + ".in"))
    env = dict(os.environ)
    env["MAKEFUN_INPUT_DIR"] = in_dir
    env["MAKEFUN_OUTPUT_DIR"] = out_dir
    proc = subprocess.run(
        [sys.executable, main_py], env=env,
        capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError("main.py failed on %s: %s"
                           % (case_id, proc.stderr[-500:]))
    return os.path.join(out_dir, case_id + ".out")


def check(case_id, answer_path):
    """Score an answer with the official checker; return (score, passed)."""
    proc = subprocess.run(
        ["node", CHECKER,
         os.path.join(KIT, "examples", "input", case_id + ".in"),
         os.path.join(KIT, "examples", "reference", case_id + ".out"),
         answer_path],
        capture_output=True, text=True, timeout=60)
    m = re.search(r"score ([0-9.]+), bar ([0-9.]+): (pass|fail)",
                  proc.stdout)
    if not m:
        raise RuntimeError("checker gave no score for %s: %r %r"
                           % (case_id, proc.stdout, proc.stderr))
    return float(m.group(1)), m.group(3) == "pass"


def main(argv):
    kit = KIT
    extra = []
    i = 0
    while i < len(argv):
        if argv[i] == "--kit":
            i += 1
            kit = argv[i]
        elif argv[i] == "--":
            extra = argv[i + 1:]
            break
        else:
            raise SystemExit("unknown argument: %s" % argv[i])
        i += 1
    globals()["KIT"] = kit
    os.makedirs(TMP, exist_ok=True)
    try:
        print("== leave-one-snapshot-out (bar 0.4) ==")
        print("   train args: %s" % (" ".join(extra) or "(defaults)"))
        loo_pass = 0
        for holdout in SNAP_IDS:
            model_path = os.path.join(TMP, "main-%s.py" % holdout)
            proc = subprocess.run(
                [sys.executable, os.path.join(HERE, "train.py"),
                 "--holdout", holdout, "--out", model_path] + extra,
                capture_output=True, text=True, timeout=600)
            if proc.returncode != 0:
                raise RuntimeError("train.py --holdout %s failed: %s"
                                   % (holdout, proc.stderr[-500:]))
            answer = run_main(model_path, holdout)
            score, passed = check(holdout, answer)
            loo_pass += passed
            print("  %s  score %.2f  %s" % (holdout, score,
                                            "pass" if passed else "FAIL"))
        print("leave-one-out: %d/12 pass at 0.4" % loo_pass)

        print("== self-test: full-fit model on all 13 cases ==")
        full_path = os.path.join(TMP, "main-full.py")
        proc = subprocess.run(
            [sys.executable, os.path.join(HERE, "train.py"),
             "--out", full_path] + extra,
            capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError("train.py (full fit) failed: %s"
                               % proc.stderr[-500:])
        self_pass = 0
        for case_id in SNAP_IDS + ["ex1"]:
            answer = run_main(full_path, case_id)
            score, passed = check(case_id, answer)
            self_pass += passed
            print("  %s  score %.2f  %s" % (case_id, score,
                                            "pass" if passed else "FAIL"))
        print("self-test: %d/13 pass" % self_pass)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1:])
