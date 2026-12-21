"""Every article experiment must run, print a TITLE line, and be deterministic
(identical output on two runs), so embedded results never churn."""
import subprocess
import sys
from pathlib import Path

import pytest

EXP = sorted(p for p in (Path(__file__).resolve().parent.parent / "experiments").glob("*/experiment.py")
             if not p.parent.name.startswith("_"))


@pytest.mark.parametrize("path", EXP, ids=lambda p: p.parent.name)
def test_experiment_runs_and_is_deterministic(path):
    a = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=120)
    assert a.returncode == 0, a.stderr or a.stdout
    assert a.stdout.startswith("TITLE: ")
    assert "|---|" in a.stdout                     # at least one results table
    b = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=120)
    assert a.stdout == b.stdout
