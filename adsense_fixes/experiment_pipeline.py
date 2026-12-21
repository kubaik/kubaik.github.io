"""
adsense_fixes/experiment_pipeline.py — every new post ships with a measured experiment.

Why: Google indexed the 22 posts' peers no better than any other explainer until
they carried original, reproducible results. From 2026-12 the generator only
picks topics with a measurable mechanism, has the LLM write a seeded,
standard-library simulation FIRST, runs and validates it, and then writes the
article around the real output. A post without a passing experiment is refused
at save time (BlogSystem.save_post). The experiment is published to the public
repo github.com/kubaik/kubailabs-experiments by the workflow before the blog
deploys, so the post's "How this was measured" link always resolves.

Validation is strict because LLM-written simulations fail in quiet ways:
  static : stdlib + _lib.sim imports only; no file/network/process/clock/eval;
           seeded random.Random; >= 2 check() calls; TITLE/SCOPE lines
  dynamic: exits 0 (its claim checks pass), prints a markdown table, identical
           output across two runs with different PYTHONHASHSEED, < 60 s, and no
           "illustrative/hypothetical" wording
"""
from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional, Tuple

MEASURABLE = re.compile(
    r"\b(retr(y|ies|ying)|backoff|idempoten\w*|queue\w*|dead.letter|dlq|locks?|leases?|fencing|"
    r"cach(e|es|ing)|stampede\w*|rate.?limit\w*|token bucket|throttl\w*|replicas?|replication|lag|"
    r"pool(s|ing|er|ers)?|connections?|migrations?|backfill\w*|reconcil\w*|callbacks?|webhooks?|"
    r"ledgers?|double.entry|sagas?|compensat\w*|timeouts?|circuit.breakers?|bulkheads?|consisten\w*|"
    r"shard\w*|partition\w*|batch\w*|throughput|latency|load.shedding|autoscal\w*|evictions?|"
    r"checkpoint\w*|deduplicat\w*|duplicates?|exactly.once|at.least.once|ordering|clock skew|"
    r"leader election|backpressure|settlement|clearing|rounding|minor units|currenc(y|ies)|retention|"
    r"ttl|expiry|revocation|canar(y|ies)|rollbacks?|flaky|sampling|concurren\w*|race conditions?|"
    r"outbox|cdc|change data capture|spot instances?|cold starts?|tail latency|p99|failover|quorum|"
    r"split.brain|offline.first|sync|conflict\w*|multi.region|capacity planning)\b",
    re.I,
)

ALLOWED_IMPORTS = {
    "random", "math", "statistics", "sys", "pathlib", "collections", "decimal", "fractions",
    "json", "hashlib", "itertools", "heapq", "bisect", "dataclasses", "typing", "functools",
    "string", "enum", "__future__", "_lib", "_lib.sim",
}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals"}
# os/time/datetime/subprocess/socket are already blocked as imports; these catch file
# writes through pathlib (which experiments import only to fix sys.path).
FORBIDDEN_ATTRS = {"unlink", "rmtree", "write_text", "write_bytes", "mkdir", "rmdir", "chmod",
                   "touch", "symlink_to", "open"}
BANNED_WORDS = re.compile(r"illustrative|hypothetical|composite scenario|for illustration", re.I)
RUN_TIMEOUT_S = 60
REPO_NAME = "kubailabs-experiments"


def topic_is_measurable(topic: str) -> bool:
    return bool(MEASURABLE.search(topic or ""))


def required(config: dict) -> bool:
    return bool((config.get("experiments") or {}).get("required_for_new_posts", False))


def experiments_dir(repo_root: Path) -> Optional[Path]:
    for cand in (os.environ.get("EXPERIMENTS_DIR"), repo_root / "experiments",
                 repo_root.parent / REPO_NAME):
        if cand and (Path(cand) / "_lib" / "sim.py").exists():
            return Path(cand)
    return None


def publish_blocker(repo_root: Path) -> Optional[str]:
    """Reason new posts cannot be published right now, else None (fail closed)."""
    if experiments_dir(repo_root) is None:
        return f"{REPO_NAME} checkout not found (needed to write the post's experiment)"
    if os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("EXPERIMENTS_PUSH") != "true":
        return ("EXPERIMENTS_REPO_TOKEN secret not configured: CI could publish a post whose "
                "experiment it cannot push")
    return None


# ── static validation ────────────────────────────────────────────────────────
def static_problems(code: str) -> list:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    problems, checks = [], 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    problems.append(f"import {a.name} not allowed (stdlib allowlist only)")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod not in ALLOWED_IMPORTS and mod.split(".")[0] not in ALLOWED_IMPORTS:
                problems.append(f"from {mod} import ... not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"use of {node.id}() not allowed")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            problems.append(f"use of .{node.attr} not allowed (no file access)")
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "check":
            checks += 1
    if checks < 2:
        problems.append("needs at least two check(...) calls that test the article's claim")
    if "random.Random(" not in code and re.search(r"\brandom\.(random|randint|choice|uniform)\(", code):
        problems.append("use a seeded random.Random(SEED) instance, not the global random module")
    if '"TITLE: ' not in code or '"SCOPE: ' not in code:
        problems.append('must print "TITLE: ..." then "SCOPE: ..." as its first two lines')
    return problems


# ── dynamic validation ───────────────────────────────────────────────────────
def run_candidate(code: str, exp_root: Path) -> Tuple[Optional[str], list]:
    """Run the candidate inside a temp copy of the experiments repo layout."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copytree(exp_root / "_lib", root / "_lib")
        (root / "candidate").mkdir()
        path = root / "candidate" / "experiment.py"
        path.write_text(code, "utf-8")
        outs = []
        for seed in ("0", "1"):
            env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": seed}
            try:
                r = subprocess.run([sys.executable, "-s", str(path)], capture_output=True, text=True,
                                   timeout=RUN_TIMEOUT_S, cwd=tmp, env=env)
            except subprocess.TimeoutExpired:
                return None, [f"took longer than {RUN_TIMEOUT_S}s"]
            if r.returncode != 0:
                return None, [f"exited {r.returncode}: {(r.stderr or r.stdout).strip()[-600:]}"]
            outs.append(r.stdout)
    out, problems = outs[0], []
    if outs[0] != outs[1]:
        problems.append("output differs between runs (non-deterministic)")
    lines = out.splitlines()
    if len(lines) < 4 or not lines[0].startswith("TITLE: Measured: ") or not lines[1].startswith("SCOPE: "):
        problems.append('first lines must be "TITLE: Measured: ..." and "SCOPE: ..."')
    if "|---|" not in out:
        problems.append("output must contain a markdown results table")
    if BANNED_WORDS.search(out):
        problems.append("output uses 'illustrative/hypothetical' wording")
    if len(out) > 3500:
        problems.append("output too long (max 3500 chars)")
    return (out if not problems else None), problems


# ── generation ───────────────────────────────────────────────────────────────
def _example(exp_root: Path) -> str:
    for name in ("idempotency-keys-what-they-fix-what-they-dont", "stop-assuming-payment-apis-never-fail"):
        p = exp_root / name / "experiment.py"
        if p.exists():
            return p.read_text("utf-8")
    return ""


def build_prompt(topic: str, exp_root: Path, feedback: str = "") -> list:
    sim_api = (exp_root / "_lib" / "sim.py").read_text("utf-8")
    system = ("You write small, honest Python simulations that test one claim a backend "
              "engineering article makes. Output ONLY one ```python code block.")
    user = f"""Article topic: "{topic}"

Write experiment.py: a deterministic simulation of the CLIENT-SIDE or system logic this
topic is about, comparing 2-4 strategies on the same generated workload, and measuring
the outcome that matters (duplicates, lost updates, rejected requests, stale reads,
wrong balances, recovery time...).

Hard rules (the file is rejected otherwise):
- Python standard library only, plus `from _lib.sim import ...` (helpers shown below).
  No file, network, subprocess, environment or wall-clock access. Simulated time only.
- All randomness from seeded random.Random(SEED) instances. Same output every run.
- Line 1 printed: "TITLE: Measured: <what was measured>". Line 2: "SCOPE: simulates ...;
  <which numbers> are inputs, not measurements of any real system/provider." Then one
  paragraph describing the setup with its input rates, a table via table(...), and a
  short paragraph stating the result using the computed numbers (f-strings only).
- Call check(condition, message) at least twice to assert the article's claim on the
  computed results, comparing strategies (never a constant). If the honest result
  contradicts the usual advice, report it and check what actually holds.
- Never name a real company's internal behaviour or rates. Failure rates are labelled inputs.
- Never use the words "illustrative" or "hypothetical". Under 200 lines. Runs in < 10 s.

Helpers available (_lib/sim.py):
```python
{sim_api}
```

A complete accepted example:
```python
{_example(exp_root)}
```
{feedback}"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def extract_code(raw: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", raw or "", re.S)
    code = (m.group(1) if m else raw or "").strip()
    header = ("import sys\nfrom pathlib import Path\n\n"
              "sys.path.insert(0, str(Path(__file__).resolve().parent.parent))\n")
    if "sys.path.insert(0, str(Path(__file__).resolve().parent.parent))" not in code:
        # place the path fix right after the module docstring / __future__ imports
        code = re.sub(r"^((?:\"\"\"[\s\S]*?\"\"\"\s*)?(?:from __future__ import [^\n]+\n)?)",
                      lambda mm: mm.group(1) + header, code, count=1)
    return code + "\n"


async def generate(bs, topic: str, exp_root: Path, attempts: int = 3) -> Tuple[Optional[str], Optional[str], list]:
    """Returns (code, output, errors). code/output are None when every attempt failed."""
    feedback, errors = "", []
    for n in range(1, attempts + 1):
        raw = await bs._call_api_with_fallback(build_prompt(topic, exp_root, feedback), max_tokens=6000)
        code = extract_code(raw)
        errors = static_problems(code)
        out = None
        if not errors:
            out, errors = run_candidate(code, exp_root)
        if not errors:
            return code, out, []
        print(f"  ✗ experiment attempt {n}: " + "; ".join(errors)[:400])
        feedback = ("\nYOUR PREVIOUS ATTEMPT WAS REJECTED. Fix exactly these problems and resend the "
                    "whole file:\n- " + "\n- ".join(errors) + "\n")
    return None, None, errors


def article_context(output: str) -> str:
    """Appended to the article prompt so the article is written around the real result."""
    return f"""

MEASURED RESULT FOR THIS ARTICLE. A simulation was written and run for this topic. Its
output below will be embedded verbatim near the end of your article as a section titled
"{output.splitlines()[0][len('TITLE: '):]}", with a link to the code. Use it:
- Build the article's argument around what was measured. You may cite these numbers
  exactly as shown, always as results of the simulation in that section ("in the
  simulation below, ..."). Do not invent any other numbers.
- Do not present them as measurements of a real provider or system, and do not write
  your own "Measured" section, table of these results, or code for the simulation.
---
{output}
---
"""


def save(exp_root: Path, slug: str, code: str) -> Path:
    d = exp_root / slug
    d.mkdir(parents=True, exist_ok=True)
    (d / "experiment.py").write_text(code, "utf-8")
    return d
