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

Contract for an experiment: print "TITLE: <heading>" on the first line, then
markdown. Deterministic: two runs must print identical output.

  python scripts/run_experiments.py            # dry run: run + report
  python scripts/run_experiments.py --apply    # embed in posts (only rewrites on change)
  python scripts/run_experiments.py --check    # CI: fail on error or non-determinism
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR, DOCS = ROOT / "experiments", ROOT / "docs"
REPO_URL = "https://github.com/kubaik/kubaik.github.io/blob/main/experiments"
START, END = "<!-- experiment:start -->", "<!-- experiment:end -->"
BLOCK_RX = re.compile(re.escape(START) + r".*?" + re.escape(END), re.S)
# insert before the first closing-type section; otherwise append
CLOSING_RX = re.compile(
    r"^## +(FAQ|Frequently Asked Questions|What to do next|Where to go from here|Related reading|"
    r"Official documentation|Do this in the next|What to check in the next|Your next 30 minutes|"
    r"Action for the next|One thing to do|Next step|A decision checklist|Decision checklist|"
    r"Escalation when|When none of these work)", re.M | re.I)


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
    note = (f"*How this was measured: [`experiments/{slug}/experiment.py`]({REPO_URL}/{slug}/experiment.py) "
            "simulates the client-side logic above against a local mock provider, not a live payment "
            "API, so the failure rates are inputs, not observations of any real provider. It uses only "
            "the Python standard library, runs on every build of this site in GitHub Actions, and fails "
            f"the build if the result stops supporting this article. Results last changed {changed_on}.*")
    return f"{START}\n## {title}\n\n{body.strip()}\n\n{note}\n{END}"


def embed(content: str, block: str) -> str:
    if BLOCK_RX.search(content):
        return BLOCK_RX.sub(lambda _: block, content, count=1)
    m = CLOSING_RX.search(content)
    if m:
        return content[: m.start()].rstrip() + "\n\n" + block + "\n\n" + content[m.start():]
    return content.rstrip() + "\n\n" + block + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args()
    failures, changed = 0, 0
    for exp in sorted(EXP_DIR.glob("*/experiment.py")):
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
        meta_path = exp.parent / "result.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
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
            meta_path.write_text(json.dumps({"sha256": digest, "changed_on": changed_on}, indent=1) + "\n")
    print(f"\n{changed} post(s) {'updated' if a.apply else 'need updating'}, {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
