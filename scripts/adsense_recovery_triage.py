#!/usr/bin/env python3
"""
adsense_recovery_triage.py — deterministic DELETE / IMPROVE verdicts for every post.

Why: AdSense rejected kubailabs.com for "Low value content" with 446 AI-drafted posts.
Earlier triage scripts (triage.py, post_verdicts.py, content_triage.py) only looked at
per-post hygiene and returned DELETE=0. Low-value is a SITE-level judgement: topic
sprawl, many pages answering the same query, money/career advice with invented
figures, and titles that promise first-hand results the body never delivers. This
script scores those site-level signals. No LLM, no network, reproducible.

Usage:
  python scripts/adsense_recovery_triage.py --docs docs --out adsense_recovery
  python scripts/adsense_recovery_triage.py --docs docs --out adsense_recovery --apply --max 0
      (--apply hands delete.txt to delete_posts.py: backup, remove, block topic,
       repair internal links. Dry run without --apply.)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))
# Rules live in ONE place so the corpus triage, the publish gate and the
# build-time probation filter can never disagree.
from adsense_fixes.editorial_policy import (  # noqa: E402
    CAREER_MONEY, CLICKBAIT, EVENT_CLAIM, FIRST_PERSON, NON_POST_DIRS as SKIP_DIRS,
    QUANT_CLAIM, QUANT_CLAIM_2, illustrative_count, index_problem, source_domains,
    MAX_PROBATION_ATTEMPTS, load_probation_attempts,
)

_ATTEMPTS = load_probation_attempts()

CLUSTER_DISTANCE = 0.80   # cosine distance; lower = stricter "same intent"
MAX_ILLUSTRATIVE = 5
MIN_SOURCE_DOMAINS_KEEP = 2


def load_posts(docs: Path):
    posts = []
    for pj in sorted(docs.glob("*/post.json")):
        if pj.parent.name in SKIP_DIRS:
            continue
        try:
            d = json.loads(pj.read_text("utf-8"))
        except ValueError:
            continue
        d["_slug"] = pj.parent.name
        d["_path"] = f"{docs.name}/{pj.parent.name}/"
        posts.append(d)
    return posts


def features(p):
    c = p.get("content") or ""
    title = p.get("full_title") or p.get("title") or ""
    slug_words = p["_slug"].replace("-", " ")
    domains = source_domains(c)
    body_lc = c.lower()
    tags = p.get("tags") or []
    return {
        "slug": p["_slug"],
        "path": p["_path"],
        "title": title,
        "words": len(c.split()),
        "code_blocks": c.count("```") // 2,
        "tables": len(re.findall(r"^\|\s*:?-{3,}", c, re.M)),
        "source_domains": len(domains),
        "illustrative": illustrative_count(c),
        "h2": len(re.findall(r"^##\s", c, re.M)),
        "tags_missing": sum(1 for t in tags if t.lower() not in body_lc),
        # Title/URL only: post.tags were machine-derived and are too noisy to act on.
        "career_money": bool(CAREER_MONEY.search(title) or CAREER_MONEY.search(slug_words)),
        "first_person_title": bool(FIRST_PERSON.search(title) or FIRST_PERSON.search(slug_words)),
        "quant_title": bool(QUANT_CLAIM.search(title) or QUANT_CLAIM.search(slug_words)
                            or QUANT_CLAIM_2.search(title) or QUANT_CLAIM_2.search(slug_words)),
        "event_title": bool(EVENT_CLAIM.search(title) or EVENT_CLAIM.search(slug_words)),
        "clickbait": bool(CLICKBAIT.search(title) or CLICKBAIT.search(slug_words)),
        "_index_problem": index_problem(p),
        "_text": (title + " ") * 3 + slug_words + " "
                 + " ".join(re.findall(r"^##\s+(.+)$", c, re.M)) + " "
                 + " ".join(c.split()[:350]),
    }


def quality_score(f) -> float:
    """Higher = more evidence of unique, checkable value."""
    return (
        3.0 * min(f["source_domains"], 5)
        + 1.0 * min(f["code_blocks"], 10)
        + 2.0 * min(f["tables"], 2)
        - 2.0 * f["illustrative"]
        - 3.0 * f["clickbait"]
        - 4.0 * (f["quant_title"] or f["first_person_title"])
        + f["words"] / 1000.0
    )


def cluster(feats):
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.feature_extraction.text import TfidfVectorizer

    X = TfidfVectorizer(stop_words="english", max_df=0.3, min_df=2,
                        sublinear_tf=True).fit_transform([f["_text"] for f in feats]).toarray()
    labels = AgglomerativeClustering(
        n_clusters=None, metric="cosine", linkage="average",
        distance_threshold=CLUSTER_DISTANCE,
    ).fit(X).labels_
    groups = defaultdict(list)
    for f, lab in zip(feats, labels):
        f["cluster"] = int(lab)
        groups[int(lab)].append(f)
    return groups


SURVIVORS_FILE = ROOT / "adsense_recovery" / "dedup_survivors.json"


def load_survivors(path: Path) -> set:
    try:
        return set(json.loads(path.read_text("utf-8")))
    except (OSError, ValueError):
        return set()


def verdicts(feats, survivors: set = frozenset()):
    for f in feats:
        f["score"] = round(quality_score(f), 2)
        f["reasons"] = []

    # Pass 1 — per-post disqualifiers
    for f in feats:
        r = f["reasons"]
        if f["career_money"]:
            r.append("Off-expertise YMYL/career advice with invented figures")
        if f["first_person_title"] or f["quant_title"]:
            r.append("Misleading title/URL: unsupported first-person or numeric claim")
        if f["event_title"] and f["source_domains"] < 2:
            r.append("Unsourced event claim in title (hallucination risk)")
        if f["illustrative"] >= MAX_ILLUSTRATIVE:
            r.append(f"Substance is invented scenarios ({f['illustrative']} 'illustrative' markers)")
        if f["source_domains"] == 0 and f["code_blocks"] == 0:
            r.append("Unsourced opinion: no primary sources, no code")
        if f["clickbait"] and f["source_domains"] == 0:
            r.append("Clickbait title with zero sources")
        if (f["_index_problem"] and int(_ATTEMPTS.get(f["slug"], {}).get("attempts", 0))
                >= MAX_PROBATION_ATTEMPTS):
            r.append(f"Could not be sourced after {MAX_PROBATION_ATTEMPTS} automated rewrites")

    # Pass 2 — redundancy: one URL per search intent; survivor = best scorer
    # among posts that passed pass 1 (else nobody in the cluster survives).
    # Posts that already survived an applied dedup pass (dedup_survivors.json)
    # are never re-flagged as duplicates: removing a sibling changes TF-IDF and
    # re-forms clusters, which otherwise cascaded 191 -> 20 -> 6 -> 2 -> 2 ...
    # deletions on every rerun. Only posts published after the pass compete.
    for members in cluster(feats).values():
        if len(members) < 2:
            continue
        alive = [m for m in members if not m["reasons"]] or []
        settled = [m for m in alive if m["slug"] in survivors]
        keeper = max(settled or alive, key=lambda m: m["score"]) if alive else None
        for m in members:
            if m["slug"] in survivors:
                continue
            if keeper is not None and m is not keeper and not m["reasons"]:
                m["reasons"].append(f"Duplicate search intent (kept /{keeper['slug']}/)")

    for f in feats:
        if f["reasons"]:
            f["verdict"] = "DELETE"
            continue
        f["verdict"] = "IMPROVE"
        fixes = []
        f["probation"] = bool(f["_index_problem"])
        if f["source_domains"] < MIN_SOURCE_DOMAINS_KEEP:
            fixes.append("add_primary_sources")
        if f["tags_missing"]:
            fixes.append("retag")
        if f["clickbait"]:
            fixes.append("retitle_descriptive")
        if f["illustrative"] >= 3:
            fixes.append("reduce_illustrative_scenarios")
        if f["probation"]:
            fixes.append("noindex_probation_until_fixed")
        fixes.append("template_eeat_schema")  # applied to every kept post at build
        f["fixes"] = fixes
    return feats


def write_reports(feats, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    cols = ["verdict", "path", "title", "score", "words", "source_domains", "code_blocks",
            "tables", "illustrative", "cluster", "probation", "reasons", "fixes"]
    with open(out / "verdicts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for f in sorted(feats, key=lambda x: (x["verdict"], -x["score"])):
            row = dict(f)
            row["reasons"] = "; ".join(f.get("reasons", []))
            row["fixes"] = ",".join(f.get("fixes", []))
            w.writerow(row)
    dels = [f for f in feats if f["verdict"] == "DELETE"]
    keeps = [f for f in feats if f["verdict"] == "IMPROVE"]
    (out / "delete.txt").write_text(
        # delete_posts.targets_from_list() takes Path(col1).parent.name as the
        # slug, so col1 must be a FILE inside the post dir (same format as
        # final_triage.py). "docs/<slug>/" resolved to slug "docs" -> 0 deletions.
        "".join(f"{f['path']}index.html\t{f['reasons'][0]}\n"
                for f in sorted(dels, key=lambda x: x["score"])),
        "utf-8")
    (out / "improve.txt").write_text(
        "".join(f"{f['path']}\t{','.join(f['fixes'])}\n" for f in sorted(keeps, key=lambda x: -x["score"])),
        "utf-8")
    by_reason = defaultdict(int)
    for f in dels:
        by_reason[re.sub(r"\(.*\)", "", f["reasons"][0]).strip()] += 1
    prob = sum(1 for f in keeps if f.get("probation"))
    summary = [f"posts={len(feats)} DELETE={len(dels)} IMPROVE={len(keeps)} "
               f"(indexed={len(keeps) - prob}, noindex probation={prob})"]
    summary += [f"  {n:4d}  {k}" for k, n in sorted(by_reason.items(), key=lambda kv: -kv[1])]
    (out / "summary.txt").write_text("\n".join(summary) + "\n", "utf-8")
    print("\n".join(summary))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="docs")
    ap.add_argument("--out", default="adsense_recovery")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--max", type=int, default=0, help="max deletions when --apply (0=all)")
    ap.add_argument("--survivors", default=str(SURVIVORS_FILE),
                    help="committed list of posts that survived an applied dedup pass")
    a = ap.parse_args()
    docs, out = Path(a.docs), Path(a.out)
    survivors_path = Path(a.survivors)
    survivors = load_survivors(survivors_path)
    feats = verdicts([features(p) for p in load_posts(docs)], survivors)
    write_reports(feats, out)
    if a.apply:
        cmd = [sys.executable, str(ROOT / "delete_posts.py"), "--docs", str(docs),
               "--list", str(out / "delete.txt"), "--max", str(a.max),
               "--backup-dir", ".triage_backups", "--confirm"]
        rc = subprocess.call(cmd)
        if rc == 0:
            # Only slugs that still exist: deleted posts must not linger as
            # "survivors" or keep probation-attempt entries.
            live = {p.parent.name for p in docs.glob("*/post.json")}
            keep = {f["slug"] for f in feats if f["verdict"] == "IMPROVE"}
            new_survivors = sorted((survivors | keep) & live)
            survivors_path.parent.mkdir(parents=True, exist_ok=True)
            survivors_path.write_text(json.dumps(new_survivors, indent=1) + "\n", "utf-8")
            print(f"dedup survivors recorded: {len(new_survivors)} -> {survivors_path}")
            attempts = load_probation_attempts()
            stale = [s for s in attempts if s not in live]
            if stale:
                from adsense_fixes.editorial_policy import PROBATION_ATTEMPTS_FILE
                for slug in stale:
                    attempts.pop(slug)
                PROBATION_ATTEMPTS_FILE.write_text(
                    json.dumps(dict(sorted(attempts.items())), indent=1) + "\n", "utf-8")
                print(f"probation attempts: dropped {len(stale)} deleted post(s)")
        sys.exit(rc)


if __name__ == "__main__":
    main()
