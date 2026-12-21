#!/usr/bin/env python3
"""
run_experiments.py — run experiments/<slug>/experiment.py and embed the measured
output in docs/<slug>/post.json as a clearly labelled section.

Why: Google declined to index fintech posts that were well sourced but had
nothing a reader could not find elsewhere. Each experiment is a small,
standard-library, seeded simulation of the client-side behaviour the post
argues about (retries, idempotency, callbacks, reconciliation, rounding...).
Its output is real and reproducible, and it fails (non-zero exit) when the
article's claim stops holding, which fails the build.

Contract for an experiment: print "TITLE: <heading>" on the first line,
optionally "SCOPE: <what is simulated and what is an input>" on the second, then
markdown. Deterministic: two runs must print identical output.

  python scripts/run_experiments.py            # dry run: run + report
  python scripts/run_experiments.py --apply    # embed in posts (only rewrites on change)
  python scripts/run_experiments.py --check    # CI: fail on error or non-determinism

Experiments: https://github.com/kubaik/kubailabs-experiments (see experiments_dir()).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
# Experiments live in their own public repo. CI checks it out into ./experiments
# (git-ignored here); locally, point EXPERIMENTS_DIR at your clone, or keep a
# sibling checkout named kubailabs-experiments next to this repo.
REPO_NAME = "kubailabs-experiments"
REPO_URL = f"https://github.com/kubaik/{REPO_NAME}/blob/main"
STATE_FILE = ROOT / "adsense_recovery" / "experiment_results.json"   # sha256 + changed_on per slug


def experiments_dir() -> Path:
    for cand in (os.environ.get("EXPERIMENTS_DIR"), ROOT / "experiments",
                 ROOT.parent / REPO_NAME, ROOT.parent / REPO_NAME / REPO_NAME):
        if cand and (Path(cand) / "_lib" / "sim.py").exists():
            return Path(cand)
    raise SystemExit(f"experiments repo not found: clone github.com/kubaik/{REPO_NAME} "
                     "into ./experiments or set EXPERIMENTS_DIR")
START, END = "<!-- experiment:start -->", "<!-- experiment:end -->"
BLOCK_RX = re.compile(re.escape(START) + r".*?" + re.escape(END), re.S)
# insert before the first closing-type section; otherwise append
CLOSING_RX = re.compile(
    r"^## +(FAQ|Frequently Asked Questions|What to do next|Where to go from here|Related reading|"
    r"Official documentation|Do this in the next|What to check in the next|Your next 30 minutes|"
    r"Action for the next|One thing to do|Next step|A decision checklist|Decision checklist|"
    r"Escalation when|When none of these work|The next 30 minutes|What to do in the next|"
    r"The check to run|Common questions)", re.M | re.I)
DEFAULT_SCOPE = ("simulates the client-side logic above against a local mock provider, not a live payment "
                 "API, so the failure rates are inputs, not observations of any real provider.")


def run(path: Path) -> str:
    r = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"{path.parent.name}: exit {r.returncode}: {(r.stderr or r.stdout).strip()[-400:]}")
    return r.stdout


def section(slug: str, output: str, changed_on: str) -> str:
    first, _, body = output.partition("\n")
    if not first.startswith("TITLE: "):
        raise RuntimeError(f"{slug}: first line must be 'TITLE: ...'")
    title = first[len("TITLE: "):].strip()
    scope = DEFAULT_SCOPE
    if body.startswith("SCOPE: "):                       # optional second line
        scope_line, _, body = body.partition("\n")
        scope = scope_line[len("SCOPE: "):].strip()
    note = (f"*How this was measured: [`{REPO_NAME}/{slug}/experiment.py`]({REPO_URL}/{slug}/experiment.py) "
            f"{scope} It uses only the Python standard library, runs on every build of this site in GitHub Actions, and fails "
            f"the build if the result stops supporting this article. Results last changed {changed_on}.*")
    return f"{START}\n## {title}\n\n{body.strip()}\n\n{note}\n{END}"


def embed(content: str, block: str) -> str:
    if BLOCK_RX.search(content):
        return BLOCK_RX.sub(lambda _: block, content, count=1)
    m = CLOSING_RX.search(content)
    if m:
        return content[: m.start()].rstrip() + "\n\n" + block + "\n\n" + content[m.start():]
    return content.rstrip() + "\n\n" + block + "\n"


def embed_result(slug: str, output: str, content: str) -> str:
    """Used by BlogSystem.save_post for a NEW post: embed an already-validated
    experiment output and record it in the state file. Returns the new content."""
    today = datetime.now(timezone.utc).date().isoformat()
    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    state[slug] = {"sha256": hashlib.sha256(output.encode()).hexdigest(), "changed_on": today}
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")
    return embed(content, section(slug, output, today))


def sync_readme(exp_dir: Path) -> bool:
    """Regenerate the experiments table in the experiments repo README (between
    markers). Returns True if the README changed."""
    readme = exp_dir / "README.md"
    if not readme.exists():
        return False
    text = readme.read_text("utf-8")
    start, end = "<!-- experiments:start -->", "<!-- experiments:end -->"
    if start not in text or end not in text:
        return False
    rows = []
    for exp in sorted(exp_dir.glob("*/experiment.py")):
        slug = exp.parent.name
        if slug.startswith("_"):
            continue
        title = run(exp).splitlines()[0][len("TITLE: "):].replace("Measured: ", "")
        pj = DOCS / slug / "post.json"
        art = slug
        if pj.exists():
            p = json.loads(pj.read_text("utf-8"))
            art = f"[{p.get('full_title') or p.get('title')}](https://kubailabs.com/{slug}/)"
        rows.append(f"| [`{slug}/`]({slug}/experiment.py) | {title[:1].upper() + title[1:]} | {art} |")
    block = (f"{start}\n| Code | What it measures | Article |\n|---|---|---|\n" + "\n".join(rows) + f"\n{end}")
    new = re.sub(re.escape(start) + r".*?" + re.escape(end), lambda _: block, text, flags=re.S)
    if new != text:
        readme.write_text(new, "utf-8")
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--sync-readme", action="store_true",
                   help="regenerate the experiments table in the experiments repo README")
    a = ap.parse_args()
    if a.sync_readme:
        changed = sync_readme(experiments_dir())
        print("README updated" if changed else "README already up to date")
        return 0
    failures, changed = 0, 0
    exp_dir = experiments_dir()
    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    print(f"experiments: {exp_dir}")
    for exp in sorted(exp_dir.glob("*/experiment.py")):
        slug = exp.parent.name
        if slug.startswith("_"):
            continue
        try:
            out = run(exp)
            if a.check and run(exp) != out:
                raise RuntimeError(f"{slug}: output differs between two runs (non-deterministic)")
        except Exception as e:  # report every failure, then exit non-zero
            print(f"✗ {e}")
            failures += 1
            continue
        digest = hashlib.sha256(out.encode()).hexdigest()
        meta = state.get(slug, {})
        today = datetime.now(timezone.utc).date().isoformat()
        changed_on = meta.get("changed_on", today) if meta.get("sha256") == digest else today
        pj = DOCS / slug / "post.json"
        if not pj.exists():
            print(f"• {slug}: ran OK (no post at docs/{slug}/ — skipped embedding)")
            continue
        post = json.loads(pj.read_text("utf-8"))
        new_content = embed(post["content"], section(slug, out, changed_on))
        if new_content == post["content"]:
            print(f"✓ {slug}: up to date")
            continue
        changed += 1
        print(f"{'↻' if a.apply else '~'} {slug}: {'embedded' if a.apply else 'would embed'} new result")
        if a.apply:
            post["content"] = new_content
            post["updated_at"] = datetime.now(timezone.utc).isoformat()
            pj.write_text(json.dumps(post, indent=2, ensure_ascii=False), "utf-8")
            md = pj.parent / "index.md"
            title = post.get("full_title") or post.get("title", "")
            md.write_text(f"# {title}\n\n{new_content}\n", "utf-8")
            state[slug] = {"sha256": digest, "changed_on": changed_on}
            STATE_FILE.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")
    print(f"\n{changed} post(s) {'updated' if a.apply else 'need updating'}, {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
