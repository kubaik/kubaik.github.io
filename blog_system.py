import re as _re
import os
import json
import math
import random
import re
import yaml
import asyncio
import aiohttp
import requests
import hashlib
import subprocess
import sys

from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

try:
    from PIL import Image, ImageDraw, ImageFont

    PILLOW_AVAILABLE = True
except ImportError:
    PILLOW_AVAILABLE = False

from blog_post import BlogPost
from monetization_manager import MonetizationManager
from seo_optimizer import SEOOptimizer
from visibility_automator import VisibilityAutomator
from static_site_generator import StaticSiteGenerator
from hashtag_manager import HashtagManager, add_hashtags_to_post
from taxonomy import derive_site_tags
from utils import dedup_similarity

from adsense_fixes.internal_linker import build_posts_index, inject_internal_links

from velocity_controller import VelocityController
from adsense_fixes import editorial_policy
from adsense_fixes import experiment_pipeline as xp


def _experiments_required() -> bool:
    """config.yaml experiments.required_for_new_posts (read fresh; cheap)."""
    try:
        with open("config.yaml", "r", encoding="utf-8") as _f:
            return xp.required(yaml.safe_load(_f) or {})
    except Exception:
        return False


def eligible_topics(topics):
    """Topics the picker may use: policy-safe, and measurable when every new post
    must ship with an experiment (adsense_fixes/experiment_pipeline.py)."""
    safe = filter_safe_topics(topics)
    if _experiments_required():
        safe = [t for t in safe if xp.topic_is_measurable(t)]
    return safe
import generation_guards as gg
import entity_gate
import quality_gate
from adsense_fixes.link_validator import validate_post_links
from adsense_fixes.similarity_guard import SimilarityGuard
from adsense_fixes.image_optimizer import inject_alt_text, generate_og_card
from adsense_fixes.canonical_guard import validate_canonical, audit_duplicate_slugs
from adsense_fixes.schema_validator import extract_and_build_faq_schema
from adsense_fixes.topic_diversity_gate import is_too_similar
from adsense_fixes.content_freshness import (
    inject_freshness_footer,
    get_publishing_schedule_status,
)
from adsense_fixes.claim_gate import check_claims, ClaimGateError
from adsense_fixes.topic_dedup import check_topic_duplicate
from adsense_fixes.policy_risk import (
    filter_safe_topics as _policy_filter_safe_topics,
    topic_policy_violation,
)


def filter_safe_topics(topics):
    """policy_risk filter + first-person/numeric-claim topics + topics matching deleted posts (blocked_topics.json)."""
    # editorial_policy.filter_topics: site scope (no career/money advice, no
    # first-person / numeric / incident claims) — shared with the save gate.
    return editorial_policy.filter_topics(
        quality_gate.filter_topics(_policy_filter_safe_topics(topics))
    )


try:
    from title_validator import (
        generate_display_title,
        validate_title,
        is_truncated as _title_is_truncated,
        MAX_DISPLAY_TITLE as _VALIDATOR_MAX_DISPLAY_TITLE,
    )
except ImportError:
    from scripts.title_validator import (
        generate_display_title,
        validate_title,
        is_truncated as _title_is_truncated,
        MAX_DISPLAY_TITLE as _VALIDATOR_MAX_DISPLAY_TITLE,
    )
from pre_save_gate import pre_save_gate, check_before_save

# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────
# Duplicate-detection helpers
# ─────────────────────────────────────────────────────────────────

_STOP_WORDS = {
    "a",
    "an",
    "the",
    "to",
    "in",
    "of",
    "for",
    "and",
    "or",
    "is",
    "are",
    "with",
    "how",
    "your",
    "my",
    "our",
    "its",
    "on",
    "at",
    "by",
    "from",
    "this",
    "that",
    "best",
    "using",
    "guide",
    "complete",
    "introduction",
    "overview",
    "tutorial",
    "tips",
    "top",
    "ways",
    "ways",
    "tricks",
    "steps",
    "things",
    "methods",
    "approach",
    "ace",
    "pass",
    "nail",
    "master",
    "learn",
    "know",
    "add",
    "build",
    "get",
    "make",
    "use",
    "do",
    "without",
    "beyond",
    "instead",
    "heres",
    "here",
    "real",
    "actually",
    "truly",
    "really",
    "quick",
    "fast",
    "simple",
    "easy",
    "practical",
    "vs",
    "versus",
}

DUPLICATE_TITLE_THRESHOLD = 0.35

MIN_WORD_COUNT = 2000
MIN_WORD_PURGE = 1800

MAX_GENERATION_ATTEMPTS = 5
# Generation must not accept a draft that the audit/purge would delete afterwards.
# Same unit everywhere (len(text.split()), code included): adsense_compliance_audit.py
# MIN_WORDS_DELETE and MIN_WORD_PURGE are both 1800. Was 1500, which let 1500-1799 word
# posts save and then be flagged DELETE.
MIN_ACCEPTABLE_WORDS = MIN_WORD_PURGE

_MAX_REPAIR_ATTEMPTS = 2

MAX_DUPLICATE_REGENERATION_ATTEMPTS = 3

_HASHTAG_MAX_SOURCE_WORDS = 3
_HASHTAG_MAX_CHARS = 20

STALE_THRESHOLD_DAYS = 90

_QUESTION_STARTERS = {
    "how",
    "what",
    "why",
    "when",
    "where",
    "which",
    "who",
    "is",
    "are",
    "does",
    "do",
    "can",
    "should",
    "will",
    "would",
    "could",
}


def _to_single_word_tags(tags: List[str]) -> List[str]:
    result = []
    seen: set = set()

    _VERSION_TOKEN_RE = re.compile(r"^v?\d+(\.\d+)*$", re.IGNORECASE)

    for tag in tags:
        tag = tag.lstrip("#").strip()
        if not tag:
            continue

        words = [w for w in re.split(r"[\s\-_/.]+", tag) if w]
        words = [w for w in words if not _VERSION_TOKEN_RE.match(w)]
        if not words:
            continue

        if words and words[0].lower() in _QUESTION_STARTERS:
            continue

        if len(words) > _HASHTAG_MAX_SOURCE_WORDS:
            continue

        camel = "".join(w.capitalize() for w in words if w)

        if len(camel) > _HASHTAG_MAX_CHARS:
            camel = words[0].capitalize() if words else ""

        if not camel or len(camel) > _HASHTAG_MAX_CHARS or len(camel) < 2:
            continue

        key = camel.lower()
        if camel and key not in seen:
            seen.add(key)
            result.append(camel)

    return result


def _normalise_title(text: str) -> str:
    text = text.lower()
    _VARIANTS = [
        (r"\bpostgresql\b", "postgres"),
        (r"\bpostgres\b", "postgres"),
        (r"\bmysql\b", "sql"),
        (r"\bwebsockets?\b", "websocket"),
        (r"\breal[\-\s]time\b", "realtime"),
        (r"\bcs\s*degree\b", "csdegree"),
        (r"\bno[\-\s]code\b", "nocode"),
        (r"\bai[\-\s]generated\b", "aigenerated"),
        (r"\bfull[\-\s]stack\b", "fullstack"),
        (r"\bback[\-\s]end\b", "backend"),
        (r"\bfront[\-\s]end\b", "frontend"),
        (r"\bopen[\-\s]source\b", "opensource"),
        (r"\b\d+x\b", "Nx"),
        (r"\b\d+%\b", "PCT"),
    ]
    for pattern, replacement in _VARIANTS:
        text = re.sub(pattern, replacement, text)
    return text


def _tokenise(text: str) -> set:
    text = _normalise_title(text)
    words = re.sub(r"[^\w\s]", "", text.lower()).split()
    tokens = {w for w in words if w not in _STOP_WORDS and len(w) > 2}

    word_list = [w for w in words if w not in _STOP_WORDS and len(w) > 2]
    for i in range(len(word_list) - 1):
        tokens.add(f"{word_list[i]}_{word_list[i+1]}")

    return tokens


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    base_score = intersection / union

    overlap_vs_shorter = intersection / min(len(a), len(b))
    return max(base_score, overlap_vs_shorter * 0.7)


def _is_duplicate_title(
    new_title: str,
    existing_titles: List[str],
    threshold: float = DUPLICATE_TITLE_THRESHOLD,
) -> tuple:
    new_tokens = _tokenise(new_title)
    best_score = 0.0
    best_match = ""
    for title in existing_titles:
        score = _jaccard(new_tokens, _tokenise(title))
        if score > best_score:
            best_score = score
            best_match = title
    return best_score >= threshold, best_match, best_score


def _load_existing_titles(docs_dir: Path) -> List[str]:
    titles = []
    if not docs_dir.exists():
        return titles
    for post_dir in docs_dir.iterdir():
        if not post_dir.is_dir() or post_dir.name == "static":
            continue
        post_json = post_dir / "post.json"
        if post_json.exists():
            try:
                with open(post_json, "r", encoding="utf-8") as f:
                    data = json.load(f)
                title = data.get("title", "")
                if title:
                    titles.append(title)
            except Exception:
                pass
    return titles


def _parse_topic_array(raw: str) -> List[str]:
    """Parse the LLM's JSON array of topic strings.

    Falls back to salvaging every complete "quoted string" when the reply is
    truncated or malformed (large N can hit the provider's output limit), so a
    cut-off answer still yields all topics that arrived intact.
    """
    raw = raw or ""
    m = re.search(r"\[.*\]", raw, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, list):
                return [str(x).strip() for x in data if str(x).strip()]
        except json.JSONDecodeError:
            pass
    start = raw.find("[")
    body = raw[start + 1 :] if start != -1 else raw
    salvaged: List[str] = []
    for s in re.findall(r'"((?:[^"\\]|\\.)*)"', body):
        try:
            salvaged.append(json.loads(f'"{s}"').strip())
        except json.JSONDecodeError:
            continue
    return [s for s in salvaged if s]


def _load_recent_hook_styles(docs_dir: Path, limit: int = 3) -> List[str]:
    entries = []
    if not docs_dir.exists():
        return []
    for post_dir in docs_dir.iterdir():
        if not post_dir.is_dir() or post_dir.name in ("static", "tag", "author"):
            continue
        post_json = post_dir / "post.json"
        if not post_json.exists():
            continue
        try:
            with open(post_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            style = data.get("tweet_hook_style", "")
            created_at = data.get("created_at", "")
            if style:
                entries.append((created_at, style))
        except Exception:
            continue
    entries.sort(key=lambda pair: pair[0], reverse=True)
    return [style for _created_at, style in entries[:limit]]


def _count_words(text: str) -> int:
    return len(text.split())


def _twitter_posting_enabled() -> bool:
    raw = os.getenv("ENABLE_TWITTER_POSTING", "false").strip().lower()
    enabled = raw == "true"
    if not enabled:
        print(
            f"Twitter posting DISABLED "
            f"(ENABLE_TWITTER_POSTING={os.getenv('ENABLE_TWITTER_POSTING', '<not set>')})"
        )
    return enabled


def _extract_numbers(text: str) -> str:
    patterns = [
        r"\d+\s*%",
        r"\d+x\s+(?:faster|cheaper|more|improvement)",
        r"(?:cut|reduce|save|improve)\w*\s+(?:by\s+)?\d+",
        r"\d+\s*ms",
        r"\d+\s*(?:seconds?|minutes?)\s+(?:faster|saved)",
        r"under\s+\d+\s*ms",
        r"\d+\s*(?:req|requests?)(?:/|\s+per\s+)(?:s|sec|second|min|minute)",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            start = max(0, m.start() - 10)
            end = min(len(text), m.end() + 30)
            snippet = text[start:end].strip()
            snippet = re.sub(r"\s+", " ", snippet)
            snippet = re.sub(r"[,;:\s]+$", "", snippet)
            return snippet
    return ""


# ─────────────────────────────────────────────────────────────────
# PATCH (2026-09-21): two-tier incident detection.
#
# The previous single-tier _SKIP_PATTERNS put "The short version" and
# "Most tutorials" in the same alternation as the "I spent X" family.
# That flagged legitimate expository framing ("The short version: the
# conventional advice on caching is incomplete") as a fabricated
# incident, producing ~50% false positives during the AdSense rewrite
# run — 12 of 18 rejects in a single batch were this shape.
#
# The fix splits into two tiers:
#
#   TIER 1 — phrases that always indicate a fabricated incident when
#   they open a sentence. "I spent three days...", "A colleague asked
#   me...", "cost us three weeks...".
#
#   TIER 2 — phrases that only indicate a fabricated incident when the
#   SAME sentence also contains a first-person pronoun. "The short
#   version: the tradeoff comes down to X" is fine; "The short version:
#   I spent three days on this" is not.
#
# _SKIP_PATTERNS is kept as an alias for the tier-1 regex so existing
# call sites in _derive_description() don't need updating; those sites
# want conservative behaviour (avoid picking anything incident-shaped
# as a meta description) and can safely be stricter than the gating
# check.
# ─────────────────────────────────────────────────────────────────

_INCIDENT_OPENERS_RE = re.compile(
    r"^("
    r"A colleague\b|This took me\b|Writing this\b|"
    r"This is a topic\b|"
    r"I(?:'ve|'m|\s+have)?\s+(?:spent|built|shipped|deployed|migrated|"
    r"worked\s+(?:on|with|at)|ran\s+into|debugged|broke|fixed|caught|"
    r"hit\s+a|dealt\s+with|went\s+through|had\s+to|ended\s+up|"
    r"kept\s+seeing|was\s+surprised|watched|witnessed|saw\s+firsthand)\b"
    r"|"
    r"(?:cost|saved|burned|wasted|lost|survived|spent|dropped|cut)\s+"
    r"(?:us|me|our|my|the\s+team)?\s*"
    r"(?:three|two|four|five|six|seven|eight|nine|ten|\d+)\s+"
    r"(?:hours?|days?|weeks?|months?|years?)\b"
    r"|"
    r"(?:burned|saved|cost|spent|dropped|cut)\s+\$\d+(?:k|K|,\d+)?\b"
    r"|"
    r"survived\s+(?:[\d,]+|\d+k|\d+\s+thousand)\s+\w+"
    r")",
    re.IGNORECASE,
)

# TIER 2 — only an incident when the sentence also has a first-person
# pronoun. Word-bounded so "try" doesn't match "I", and second-person
# pronouns ("you", "your") are excluded — those are direct address, not
# an incident claim.
_AMBIGUOUS_OPENERS_RE = re.compile(
    r"^(?:The short version|Most of the answers|Most tutorials)\b",
    re.IGNORECASE,
)

_FIRST_PERSON_MARKER_RE = re.compile(
    r"\b(?:I|I've|I'm|I'd|I'll|me|my|mine|myself|"
    r"we|we've|we're|we'd|we'll|us|our|ours|ourselves)\b"
)

# Backward-compat alias. Existing call sites in _derive_description()
# use this to skip incident-shaped sentences when deriving a meta
# description; they can safely use the stricter tier-1 regex without
# changing behaviour, since a meta description that omits the tier-2
# openers is still fine.
_SKIP_PATTERNS = _INCIDENT_OPENERS_RE


def _is_incident_sentence(sent: str) -> bool:
    """Two-tier check: tier-1 openers are always an incident; tier-2
    openers only count when paired with a first-person marker."""
    if _INCIDENT_OPENERS_RE.match(sent):
        return True
    if _AMBIGUOUS_OPENERS_RE.match(sent) and _FIRST_PERSON_MARKER_RE.search(sent):
        return True
    return False


def _flag_fabricated_anecdotes(content: str) -> List[str]:
    """
    Scan a full post body for unverifiable first-person anecdote openers.
    Returns the offending sentences (truncated to 80 chars) for logging
    and gating.

    Uses the two-tier _is_incident_sentence() check so legitimate
    expository framing ("The short version: the tradeoff comes down to
    X") is not flagged, while genuine fabricated incidents ("The short
    version: I spent three days on this") still are.
    """
    text = re.sub(r"```[\s\S]*?```", " ", content)
    text = re.sub(r"`[^`]+`", " ", text)
    hits = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        sent = sent.strip()
        if len(sent) < 15:
            continue
        if _is_incident_sentence(sent):
            hits.append(sent[:80])
    return hits


def _derive_description(content: str, title: str, max_len: int = 155) -> str:
    text = re.sub(r"```[\s\S]*?```", " ", content)
    text = re.sub(r"`[^`]+`", " ", text)
    text = re.sub(r"#{1,6}\s+", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    text = re.sub(r"[*_]{1,3}", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    sentences = re.split(r"(?<=[.!?])\s+", text)

    _NUMBER_RE = re.compile(
        r"\b(\d+\s*%|\d+x\b|\$\d|\d+\s*ms|\d+\s*req|p\d{2}|"
        r"\d+,\d{3}|\d+\s*min\b|\d+\s*sec\b|cut\s+\w+\s+by)",
        re.IGNORECASE,
    )
    for sent in sentences:
        sent = sent.strip()
        if len(sent) < 40 or len(sent) > max_len * 2:
            continue
        if _is_incident_sentence(sent):
            continue
        if _NUMBER_RE.search(sent):
            if len(sent) > max_len:
                sent = sent[:max_len].rsplit(" ", 1)[0].rstrip(".,;:") + "…"
            return sent

    _TOOL_RE = re.compile(
        r"\b(Python|Node\.js|TypeScript|PostgreSQL|Redis|AWS|Lambda|Docker|"
        r"FastAPI|Django|React|Next\.js|Kubernetes|Kafka|MongoDB|MySQL|"
        r"SQLite|Terraform|GitHub|M-Pesa|Paystack|Flutterwave|LLM|GPT|Claude)\b"
    )
    for sent in sentences:
        sent = sent.strip()
        if len(sent) < 40:
            continue
        if _is_incident_sentence(sent):
            continue
        if _TOOL_RE.search(sent):
            if len(sent) > max_len:
                sent = sent[:max_len].rsplit(" ", 1)[0].rstrip(".,;:") + "…"
            return sent

    for sent in sentences:
        sent = sent.strip()
        if len(sent) < 40:
            continue
        if _is_incident_sentence(sent):
            continue
        if len(sent) > max_len:
            sent = sent[:max_len].rsplit(" ", 1)[0].rstrip(".,;:") + "…"
        return sent

    keyword = title.replace(":", " —").replace(" vs ", " versus ")
    fallback = (
        f"Practical guide to {keyword} — with code examples and production notes."
    )
    return fallback[:max_len]


def _truncate_description(desc: str, max_len: int = 155) -> str:
    desc = desc.strip()
    if len(desc) <= max_len:
        return desc

    sentences = re.split(r"(?<=[.!?])\s+", desc)
    built = ""
    for sentence in sentences:
        candidate = (built + " " + sentence).strip() if built else sentence
        if len(candidate) <= max_len:
            built = candidate
        else:
            break
    if len(built) >= 40:
        return built

    budget = max_len - 1
    truncated = desc[:budget]
    last_space = truncated.rfind(" ")
    if last_space > 40:
        truncated = truncated[:last_space]
    return truncated.rstrip(" ,;:-") + "…"


BOILERPLATE_FALLBACK_MARKERS = [
    "class {topic_slug}Client",
    "class Client:",
    "max_retries = config.get",
    "{topic_slug}",
    "{topic}",
    "topic_slug",
]


def audit_posts(docs_dir: Path) -> Dict:
    results = {"fallback": [], "short": [], "ok": []}
    if not docs_dir.exists():
        return results
    for post_dir in docs_dir.iterdir():
        if not post_dir.is_dir() or post_dir.name == "static":
            continue
        post_json = post_dir / "post.json"
        if not post_json.exists():
            continue
        try:
            with open(post_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            content = data.get("content", "")
            wc = _count_words(content)
            is_fallback = data.get("monetization_data", {}).get(
                "used_fallback", False
            ) or any(marker in content for marker in BOILERPLATE_FALLBACK_MARKERS)
            if is_fallback:
                results["fallback"].append(post_dir.name)
            elif wc < MIN_WORD_PURGE:
                results["short"].append((post_dir.name, wc))
            else:
                results["ok"].append(post_dir.name)
        except Exception as e:
            print(f"Audit error for {post_dir.name}: {e}")
    return results


def _validate_content_quality(content: str, title: str):
    warnings = []
    hard_failures = []
    word_count = len(content.split())
    lower = content.lower()

    if word_count < 1800:
        hard_failures.append(
            f"Word count {word_count} is below the absolute minimum of 1800. "
            "Google AdSense reviewers reject thin content immediately."
        )

    for marker in BOILERPLATE_FALLBACK_MARKERS:
        if marker in content:
            hard_failures.append(
                f"Template boilerplate detected: '{marker[:40]}'. "
                "This post will be rejected as low-value/AI-generated content."
            )

    critical_filler = [
        "in today's rapidly evolving",
        "in the ever-changing landscape",
        "in today's fast-paced",
        "in the ever-evolving",
        "as an ai language model",
        "as a large language model",
        "i cannot provide",
        "i don't have access",
        "harness the power of",
        "unlock the potential of",
        "paradigm shift",
        "game-changer",
        "revolutionize",
        "transformative",
        "state-of-the-art",
        "cutting-edge technology",
    ]
    for phrase in critical_filler:
        if phrase in lower:
            hard_failures.append(f"Critical AI-filler phrase: '{phrase}'")

    _VERSION_DENYLIST = (
        "top",
        "step",
        "part",
        "chapter",
        "figure",
        "table",
        "section",
        "hour",
        "hours",
        "minute",
        "minutes",
        "day",
        "days",
        "week",
        "weeks",
        "month",
        "months",
        "year",
        "years",
        "point",
        "points",
        "item",
        "items",
        "for",
        "with",
        "and",
        "or",
        "in",
        "on",
        "at",
        "is",
        "are",
        "a",
        "an",
        "the",
        "of",
        "to",
        "by",
        "over",
        "under",
        "about",
        "than",
        "after",
        "before",
        "around",
        "roughly",
        "nearly",
        "almost",
        "up",
        "down",
    )
    has_versioned_tool = False
    for m in re.finditer(
        r"\b([A-Za-z][A-Za-z0-9+.#_-]{1,24})\s+v?(\d{1,3}(?:\.\d{1,3}){0,2})"
        r"(?:\s*(?:LTS|lts))?\b",
        content,
    ):
        name = m.group(1).lower()
        if name in _VERSION_DENYLIST:
            continue
        has_versioned_tool = True
        break
    has_metric = bool(
        re.search(
            r"\b(\d+%|\d+\s*ms|\d+\s*rps|\d+[kKmM]?\s*(?:req|request|call|token)s?\b|"
            r"\$\d+|\d+\s*(?:hour|day|week)s?\s*(?:of|to)\s*(?:downtime|latency|cost)|"
            r"p\d{2}|\d+,\d{3})\b",
            content,
        )
    )
    has_code = content.count("```") >= 2

    if not has_versioned_tool:
        hard_failures.append(
            "Missing version-pinned tool or library reference "
            "(e.g. Python 3.12, Redis 7.2, Kubernetes 1.29). "
            "Required for AdSense-quality technical content."
        )
    if not has_metric:
        warnings.append(
            "No concrete metric (ms, rps, cost). Prefer a documented figure "
            "or omit the number — do not invent one."
        )
    if not has_code:
        hard_failures.append(
            "Fewer than two fenced code blocks. "
            "Technical posts without code are low-value for AdSense review."
        )

    title_violation = topic_policy_violation(title)
    if title_violation:
        hard_failures.append(f"Policy-risk title: {title_violation}")

    claim_result = check_claims(content, title)
    if claim_result.blocked:
        for reason in claim_result.reasons:
            hard_failures.append(f"Claim gate: {reason}")

    if word_count < 2200:
        warnings.append(f"Word count low: {word_count} (preferred target ≥ 2200)")

    title_words = set(re.sub(r"[^\w\s]", "", title.lower()).split())
    title_words -= {"the", "a", "an"}
    if title_words and word_count < 2000:
        first_para_words = set(re.sub(r"[^\w\s]", "", content[:500].lower()).split())
        title_overlap = len(title_words & first_para_words) / max(len(title_words), 1)
        if title_overlap > 0.95:
            warnings.append(
                f"Opening section may be a near-verbatim restatement of the title "
                f"({title_overlap:.0%} title word overlap in first 500 chars)."
            )

    concrete_marker_re = re.compile(
        r"\b(for example|a common (pattern|trap|mistake|failure)|typically|"
        r"in practice|this usually|often shows up|a known issue|documented "
        r"behavior)\b",
        re.IGNORECASE,
    )
    if not concrete_marker_re.search(content):
        warnings.append(
            "No concrete illustrative examples found. Prefer specific, "
            "well-documented patterns over pure abstraction."
        )

    if "frequently asked questions" not in lower and "## faq" not in lower:
        warnings.append(
            "No FAQ section found. FAQ structured data improves AdSense signals."
        )

    if "|" not in content:
        warnings.append(
            "No markdown table found. A comparison table signals substantive content."
        )

    if "### About this article" not in content:
        warnings.append(
            "E-E-A-T author footer missing. Run inject_eeat_signals() before saving."
        )

    milder_filler = [
        "dive into",
        "delve into",
        "it's important to note",
        "needless to say",
        "comprehensive guide",
        "this article will",
        "we will explore",
        "in conclusion",
        "let's explore",
        "let's dive",
        "look no further",
        "in this blog post",
        "stay tuned",
    ]
    detected = [p for p in milder_filler if p in lower]
    if detected:
        warnings.append(
            f"AI-pattern filler phrases detected: {', '.join(repr(p) for p in detected[:4])}"
        )

    title_filler_re = re.compile(
        r"^(a |an |the |complete |ultimate |comprehensive |introduction to |"
        r"guide to |overview of |everything you need)",
        re.IGNORECASE,
    )
    if title_filler_re.match(title.strip()):
        warnings.append(f"Title starts with filler word: '{title[:40]}'")

    if len(title) > 60:
        warnings.append(
            f"Title too long ({len(title)} chars). Target ≤ 60 for SERP display."
        )

    first_200 = content[:200].lower()
    generic_openers = [
        "in this",
        "today we",
        "welcome to",
        "this guide covers",
        "if you're looking",
        "are you looking",
        "have you ever",
        "whether you're a beginner",
        "this post will",
    ]
    for opener in generic_openers:
        if first_200.startswith(opener) or f"\n{opener}" in first_200:
            warnings.append(
                f"Generic opener detected in first 200 chars: '{opener}'. "
                "Start with a specific claim, number, or observation instead."
            )
            break

    return warnings, hard_failures


_HOOK_STOP_WORDS = {
    "a",
    "an",
    "the",
    "to",
    "in",
    "of",
    "for",
    "and",
    "or",
    "is",
    "are",
    "with",
    "how",
    "your",
    "my",
    "our",
    "its",
    "on",
    "at",
    "by",
    "from",
    "this",
    "that",
    "best",
    "using",
    "guide",
    "complete",
    "introduction",
    "overview",
    "tutorial",
    "tips",
    "top",
    "ways",
    "actually",
    "really",
    "without",
    "beyond",
    "vs",
    "why",
    "when",
    "where",
    "which",
    "who",
    "most",
    "every",
    "what",
    "will",
    "does",
    "behind",
    "inside",
    "between",
    "about",
    "after",
    "before",
    "during",
    "through",
    "across",
    "big",
    "new",
    "old",
    "bad",
    "good",
    "great",
    "real",
    "true",
    "key",
    "main",
    "full",
    "last",
    "next",
    "part",
    "each",
    "both",
    "many",
    "much",
    "more",
    "less",
    "few",
    "own",
    "same",
    "other",
    "another",
    "such",
    "sure",
    "just",
    "also",
    "even",
    "still",
    "yet",
    "well",
    "back",
    "dark",
    "side",
    "deep",
    "fast",
    "slow",
    "hard",
    "easy",
    "smart",
    "hidden",
    "ultimate",
    "simple",
    "practical",
    "essential",
    "advanced",
    "modern",
    "wrong",
    "right",
    "never",
    "always",
    "common",
    "say",
    "says",
    "fail",
    "fails",
    "work",
    "works",
    "make",
    "makes",
    "get",
    "gets",
    "know",
    "use",
    "need",
    "want",
    "find",
    "give",
    "take",
    "show",
    "tell",
    "look",
    "come",
    "keep",
    "let",
    "put",
    "think",
    "help",
    "earn",
    "wins",
    "win",
    "lose",
    "beat",
    "buy",
    "sell",
    "run",
    "start",
    "people",
    "person",
    "developer",
    "developers",
    "engineer",
    "engineers",
    "company",
    "companies",
    "team",
    "teams",
    "user",
    "users",
    "way",
}

_TOPIC_OVERRIDES = {
    "database index": "Database Indexing",
    "indexing": "Database Indexing",
    "query optimiz": "Query Optimization",
    "sql ": "SQL Optimization",
    "redis": "Redis",
    "kafka": "Apache Kafka",
    "postgres": "PostgreSQL",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "system design": "System Design",
    "machine learning": "Machine Learning",
    "deep learning": "Deep Learning",
    "neural network": "Neural Networks",
    "large language": "LLMs",
    "llm": "LLMs",
    "generative ai": "Generative AI",
    "prompt engineer": "Prompt Engineering",
    "rag ": "RAG",
    "vector db": "Vector Databases",
    "microservice": "Microservices",
    "serverless": "Serverless",
    "ci/cd": "CI/CD",
    "devops": "DevOps",
    "terraform": "Terraform",
    "passive income": "Passive Income",
    "side hustle": "Side Hustle",
    "side project": "Side Projects",
    "indie hacker": "Indie Hacking",
    "saas": "SaaS",
    "web performance": "Web Performance",
    "core web vital": "Core Web Vitals",
    "websocket": "WebSockets",
    "graphql": "GraphQL",
    "typescript": "TypeScript",
    "react native": "React Native",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "cybersecurity": "Cybersecurity",
    "penetration": "Pen Testing",
    "zero trust": "Zero Trust",
    "rate limit": "Rate Limiting",
    "caching": "Caching",
    "load balanc": "Load Balancing",
    "data pipeline": "Data Pipelines",
    "data engineer": "Data Engineering",
    "mlops": "MLOps",
    "burnout": "Developer Burnout",
    "remote work": "Remote Work",
    "tech salar": "Tech Salaries",
    "negotiate": "Salary Negotiation",
    "ai ethics": "AI Ethics",
    "ai tool": "AI Tools",
    "ai agent": "AI Agents",
    "ai model": "AI Models",
    "ai workflow": "AI Workflows",
    "ai skill": "AI Skills",
    "ai-powered": "AI-Powered Apps",
    "chatgpt": "ChatGPT",
    "openai": "OpenAI",
    "fine-tun": "Fine-Tuning LLMs",
    "artificial int": "Artificial Intelligence",
}


def _extract_topic_phrase(title: str, max_words: int = 3) -> str:
    import re as _re

    title_lower = f" {title.lower()} "
    for key, phrase in _TOPIC_OVERRIDES.items():
        if key in title_lower:
            return phrase
    cleaned = _re.sub(r"[^\w\s\-]", " ", title)
    words = cleaned.split()
    meaningful = []
    for w in words:
        if w.lower() in _HOOK_STOP_WORDS:
            continue
        if _re.match(r"^\d{4}$", w):
            continue
        if w.isupper() and len(w) >= 2:
            meaningful.append(w)
        elif len(w) >= 3:
            meaningful.append(w)
    if not meaningful:
        return title[:40]
    return " ".join(meaningful[:max_words])


_HASHTAG_TIERS = {
    "broad": {
        " ai ": ["AI", "ArtificialIntelligence"],
        "artificial int": ["AI", "ArtificialIntelligence"],
        "python": ["Python", "Python3"],
        "javascript": ["JavaScript", "JS"],
        "typescript": ["TypeScript"],
        "react": ["ReactJS"],
        "frontend": ["WebDev", "Frontend"],
        "backend": ["Backend", "SoftwareEngineering"],
        " web ": ["WebDev"],
        "web dev": ["WebDev"],
        "devops": ["DevOps"],
        "cloud": ["CloudComputing"],
        "security": ["CyberSecurity", "InfoSec"],
        "hacker": ["CyberSecurity", "EthicalHacking"],
        "data ": ["DataEngineering"],
        "data science": ["DataScience"],
        "machine learn": ["MachineLearning"],
        " ml ": ["MachineLearning"],
        "llm": ["LLM", "GenerativeAI"],
        "generat": ["GenerativeAI"],
        " tech ": ["Tech", "Technology"],
        "coding": ["Coding", "Programming"],
        "programming": ["Programming"],
        "software": ["SoftwareEngineering"],
        "startup": ["Startups", "Entrepreneurship"],
        " api ": ["APIs"],
        "apis": ["APIs"],
        "database": ["Database"],
        "performance": ["Performance"],
        "mobile": ["MobileDev"],
        "android": ["AndroidDev"],
        " ios ": ["iOSDev"],
        "profit": ["Entrepreneurship", "Tech"],
        "income": ["PassiveIncome", "Entrepreneurship"],
        "salary": ["TechCareer"],
        "career": ["TechCareer"],
        "developer": ["SoftwareEngineering", "Coding"],
        "engineer": ["SoftwareEngineering"],
    },
    "niche": {
        "kubernetes": ["Kubernetes", "K8s"],
        "docker": ["Docker", "Containers"],
        "container": ["Docker", "Containers"],
        "rustlang": ["RustLang"],
        " rust ": ["RustLang"],
        "golang": ["Golang"],
        " go ": ["Golang"],
        "java ": ["Java"],
        "rest api": ["REST", "APIDesign"],
        "graphql": ["GraphQL"],
        " sql ": ["SQL"],
        "postgres": ["PostgreSQL"],
        "mysql": ["MySQL"],
        "mongodb": ["MongoDB"],
        "redis": ["Redis"],
        "kafka": ["ApacheKafka"],
        "system design": ["SystemDesign"],
        "open source": ["OpenSource"],
        "cloud native": ["CloudNative"],
        "terraform": ["Terraform", "IaC"],
        "github": ["GitHub"],
        "swift": ["Swift", "iOSDev"],
        "kotlin": ["Kotlin", "AndroidDev"],
        "flutter": ["Flutter"],
        "react native": ["ReactNative"],
        "next.js": ["NextJS"],
        "nextjs": ["NextJS"],
        "tailwind": ["TailwindCSS"],
        "serverless": ["Serverless"],
        "microservice": ["Microservices"],
        "rag": ["RAG", "VectorSearch"],
        "vector": ["VectorDB"],
        "saas": ["SaaS"],
        "mlops": ["MLOps"],
        "fine-tun": ["FineTuning"],
        "gpt": ["ChatGPT", "OpenAI"],
        "chatgpt": ["ChatGPT"],
        "prompt engineer": ["PromptEngineering"],
        "penetration": ["PenTesting"],
        "zero trust": ["ZeroTrust"],
        "ci/cd": ["CICD", "DevOps"],
        "gitops": ["GitOps"],
        "websocket": ["WebSockets", "RealTime"],
        "webassembly": ["WebAssembly", "WASM"],
        "wasm": ["WebAssembly"],
        "platform eng": ["PlatformEngineering"],
        "devsecops": ["DevSecOps"],
        "agentic": ["AgenticAI"],
        "multi-agent": ["MultiAgent"],
        "vibe cod": ["VibeCoding"],
        "claude code": ["ClaudeCode"],
        "cursor": ["CursorAI"],
    },
    "monetization": {
        "passive income": ["PassiveIncome"],
        "side hustle": ["SideHustle"],
        "indie hacker": ["IndieHacker"],
        " indie ": ["IndieHacker"],
        "freelance": ["Freelancing"],
        "build in public": ["BuildInPublic"],
        "building in publi": ["BuildInPublic"],
        "bootstrapp": ["BootstrappedFounder"],
        "product launch": ["ProductLaunch"],
        " mvp": ["BuildInPublic", "IndieHacker"],
        "monetize": ["Monetization"],
        "affiliate": ["AffiliateMarketing"],
        " blog": ["Blogging", "ContentCreator"],
        "content creator": ["ContentCreator"],
        "learn to code": ["LearnToCode", "100DaysOfCode"],
        "get hired": ["GetHired", "TechJobs"],
        " job": ["TechJobs"],
        "remote work": ["RemoteWork"],
        "digital nomad": ["DigitalNomad"],
        "profit": ["Entrepreneurship", "BuildInPublic"],
        "make money": ["MakeMoneyOnline"],
        "10k": ["IndieHacker", "MicroSaaS"],
        "150k": ["TechSalary"],
        "negotiate": ["CareerAdvice"],
        "promoted": ["CareerAdvice", "TechCareer"],
        "burnout": ["DevWellbeing"],
        "burn out": ["DevWellbeing"],
        "andela": ["TechCareer", "AfricaTech"],
        "africa tech": ["AfricaTech"],
        "nairobi": ["AfricaTech", "NairobiTech"],
    },
}


def _is_valid_hashtag(tag: str) -> bool:
    if not tag:
        return False
    if not re.match(r"^[A-Za-z0-9]+$", tag):
        return False
    if len(tag) > _HASHTAG_MAX_CHARS:
        return False
    return True


def _hashtag_key_matches(key: str, haystack: str) -> bool:
    """Boundary-aware match. Raw `key in text` made 'rag' hit 'storage',
    'coding' hit 'encoding', 'ai' hit 'maintain', 'ml' hit 'html'.
    Keys of <=3 chars must match a whole word; longer keys may be stems
    ('machinelearn', 'fine-tun') so only the left edge is anchored."""
    k = key.strip()
    if not k:
        return False
    left = r"(?<![a-z0-9])"
    right = r"(?![a-z0-9])" if (len(k) <= 3 or key.endswith(" ")) else ""
    return re.search(left + re.escape(k) + right, haystack) is not None


def _derive_hashtags_from_keywords(
    keywords: List[str],
    topic: str = "",
    title: str = "",
    max_hashtags: int = 5,
) -> List[str]:
    combined = f" {' '.join([title, topic] + keywords).lower()} "
    selected: Dict[str, List[str]] = {"broad": [], "niche": [], "monetization": []}

    for tier, mapping in _HASHTAG_TIERS.items():
        for keyword, tags in mapping.items():
            if _hashtag_key_matches(keyword, combined):
                for tag in tags:
                    if _is_valid_hashtag(tag) and tag not in selected[tier]:
                        selected[tier].append(tag)

    result: List[str] = []
    result.extend(selected["broad"][:2])
    result.extend(selected["niche"][:2])
    result.extend(selected["monetization"][:1])

    if len(result) < max_hashtags:
        question_starters = {"how", "what", "why", "when", "where", "which", "who"}
        for kw in keywords:
            kw = kw.strip().lower()
            if not kw:
                continue
            words = [w for w in re.split(r"[\s\-_/]+", kw) if w]

            if words and words[0] in question_starters:
                continue
            if len(words) > _HASHTAG_MAX_SOURCE_WORDS:
                continue

            tag = "".join(w.capitalize() for w in words)
            tag = re.sub(r"[^\w]", "", tag)

            if _is_valid_hashtag(tag) and tag not in result:
                result.append(tag)

            if len(result) >= max_hashtags:
                break

    seen: set = set()
    final: List[str] = []
    for tag in result:
        key = tag.lower()
        if key not in seen:
            seen.add(key)
            final.append(tag)

    return final[:max_hashtags]


_OPENROUTER_FALLBACK_MODELS = [
    "minimax/minimax-m3:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-nano-9b-v2:free",
]

_OPENROUTER_FREE_MODEL_EXCLUDE_SUBSTRINGS = (
    "safety",
    "safeguard",
    "guard",
    "moderat",
    "-mt",
    "content-safety",
    "thinkingmachines",
)

_NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
_NVIDIA_MODEL = "meta/llama-3.3-70b-instruct"

_GROQ_MODEL = "openai/gpt-oss-120b"
_MISTRAL_MODEL = "mistral-small-latest"
_GEMINI_MODEL = "gemini-2.5-flash"
_HF_MODEL = "Qwen/Qwen2.5-72B-Instruct"
_ZAI_MODEL = "glm-4.7-flash"
_LLM7_MODEL = "default"

_DEEPSEEK_MODEL = "deepseek-flash"

_CF_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"


_STRUCTURE_SETS = [
    (
        "deep_dive",
        [
            "## The gap between what the docs say and what production needs",
            "## How {topic} actually works under the hood",
            "## Step-by-step implementation with real code",
            "## How to measure performance, and what to expect",
            "## The failure modes nobody warns you about",
            "## Tools and libraries worth your time",
            "## When this approach is the wrong choice",
            "## Common production pitfalls and what they cost",
            "## What to do next",
        ],
        (
            "Write like a practitioner explaining to a colleague, not a textbook author. "
            "Include at least one moment where you say what surprised you or contradicted your expectations — "
            "phrase it as an observation about the domain ('the counterintuitive part is...'), not as a personal incident."
        ),
    ),
    (
        "tutorial",
        [
            "## The problem this solves",
            "## Prerequisites and what you'll build",
            "## Step 1 — set up the environment",
            "## Step 2 — core implementation",
            "## Step 3 — handle edge cases and errors",
            "## Step 4 — add observability and tests",
            "## How to verify it works",
            "## Common questions and variations",
            "## Where to go from here",
        ],
        (
            "Write in tutorial voice — direct, numbered, action-oriented. "
            "Each step should explain WHY before showing HOW. "
            "Include at least one 'gotcha' that is well-documented in the community — "
            "described as 'this is a common trap' rather than 'I discovered this'."
        ),
    ),
    (
        "opinion",
        [
            "## The conventional wisdom (and why it's incomplete)",
            "## What actually happens when you follow the standard advice",
            "## A different mental model",
            "## Documented evidence and typical examples",
            "## The cases where the conventional wisdom IS right",
            "## How to decide which approach fits your situation",
            "## Common objections, and responses",
            "## What the alternative approach would change",
            "## Summary",
        ],
        (
            "This is an opinion piece. Take a clear, defensible stance in the opening paragraph. "
            "Steelman the opposing view before rebutting it. "
            "Ground every claim in publicly documented behavior, established tradeoffs, or "
            "well-known failure modes — do NOT invent a specific personal incident to support the argument. "
            "Avoid hedging — readers come to opinion pieces for conviction."
        ),
    ),
    (
        "comparison",
        [
            "## Why this comparison matters right now",
            "## Option A — how it works and where it shines",
            "## Option B — how it works and where it shines",
            "## Head-to-head: performance characteristics",
            "## Head-to-head: developer experience",
            "## Head-to-head: cost model",
            "## A decision framework",
            "## Recommendation and caveats",
            "## Final verdict",
        ],
        (
            "Structure this as a genuine comparison, not a sponsored review. "
            "Lead each 'head-to-head' section with a concrete number or test result "
            "from published benchmarks or documented behavior — not from your own hypothetical testing. "
            "The recommendation must be conditional — 'use X if Y, use Z if W'. "
            "Acknowledge weaknesses in the preferred option."
        ),
    ),
    (
        "case_study",
        [
            "## The problem, in general terms",
            "## The approaches that commonly fail, and why",
            "## The approach that works in practice",
            "## Implementation details",
            "## What outcomes to expect, and their limits",
            "## What to watch out for",
            "## The broader lesson",
            "## How to apply this to your situation",
            "## Further reading",
        ],
        (
            "Write this as a walkthrough of a well-documented pattern, not as a first-person case study. "
            "Every claim about results must be traceable to public benchmarks, official documentation, or "
            "a clearly labelled illustrative range. Use conditional framing ('teams commonly see...', "
            "'a typical deployment of this size...') rather than asserting specific measured outcomes. "
            "The 'broader lesson' section is where you zoom out — make it a principle, not just a summary."
        ),
    ),
    (
        "explainer",
        [
            "## The one-paragraph version (read this first)",
            "## Why this concept confuses people",
            "## The mental model that makes it click",
            "## A concrete worked example",
            "## How this connects to things you already know",
            "## Common misconceptions, corrected",
            "## The advanced version (once the basics are solid)",
            "## Quick reference",
            "## Further reading worth your time",
        ],
        (
            "Start with the simplest possible accurate explanation. Build complexity gradually. "
            "Use analogies freely — name them as analogies ('think of it like a...') so they don't mislead. "
            "The 'quick reference' section should be a scannable table or bullet list a reader can bookmark."
        ),
    ),
    (
        "listicle",
        [
            "## What this list actually solves",
            "## Evaluation criteria",
            "## {topic} — the options compared",
            "## The strongest default, and why",
            "## Honorable mentions worth knowing about",
            "## Options that look appealing but fail in practice",
            "## How to choose based on your situation",
            "## Frequently asked questions",
            "## Final recommendation",
        ],
        (
            "Write each list item as a mini-review, not a bullet. "
            "Each item needs: what it does, one concrete strength, one concrete weakness, "
            "and who it's best for. "
            "The FAQ section must have at least 4 real questions — write the questions "
            "a beginner would actually search, not the ones an expert would ask. "
            "This format performs well for search — optimise the headings for question-based queries."
        ),
    ),
    (
        "troubleshooting",
        [
            "## The error and why it's confusing",
            "## What's actually causing it (the real reason, not the surface symptom)",
            "## Fix 1 — the most common cause",
            "## Fix 2 — the less obvious cause",
            "## Fix 3 — the environment-specific cause",
            "## How to verify the fix worked",
            "## How to prevent this from happening again",
            "## Related errors you might hit next",
            "## When none of these work: escalation path",
        ],
        (
            "Write this as a diagnostic guide, not a tutorial. "
            "Start each 'Fix' section by describing the symptom pattern that indicates this cause — "
            "so the reader can self-triage before reading the solution. "
            "Include the exact error message text where relevant (AdSense loves exact-match search content). "
            "The 'related errors' section is important for internal linking — name them specifically."
        ),
    ),
]


def _pick_structure(topic: str) -> tuple:
    idx = int(hashlib.md5(topic.encode()).hexdigest(), 16) % len(_STRUCTURE_SETS)
    return _STRUCTURE_SETS[idx]


_AUTHOR_CONTEXTS = [
    (
        "You are Kubai Kevin, a software engineer in Nairobi with a background in "
        "production Python and Node.js backends in fintech. Write with the specificity "
        "of someone who knows this space well — name real AWS services, real library "
        "versions, and real failure modes that are documented and well-known in the "
        "community — but present them as typical/common patterns, not as a personal "
        "incident you're recalling. Never claim to work at a company you didn't, and "
        "never invent a specific personal anecdote. Write like you're explaining "
        "to a smart colleague at a Nairobi tech meetup."
    ),
    (
        "You are Kubai Kevin, a developer who closely follows GitHub issues, "
        "production postmortems, and Hacker News discussion. You're opinionated and specific. "
        "You've followed enough hype cycles to be skeptical of new tooling by default. "
        "Write with earned skepticism — praise what deserves praise, call out what's "
        "overrated — and ground opinions in publicly documented behavior, not invented "
        "personal incidents. Your audience respects directness."
    ),
    (
        "You are Kubai Kevin, writing the explainer you wish existed when this topic was "
        "confusing to you. Focus on the part that's genuinely non-obvious or commonly "
        "misunderstood — cite the actual confusing behavior (a real error message, a real "
        "gotcha in the docs) rather than a personal story about how long it took you. "
        "Acknowledge when something is genuinely hard, not just 'initially confusing'."
    ),
    (
        "You are Kubai Kevin, a developer who reviews a lot of code and sees the same "
        "categories of mistakes repeatedly across teams. This post addresses the root "
        "cause, not just the symptom. Be empathetic — most mistakes come from following "
        "outdated tutorials, not incompetence. Name the outdated pattern before showing "
        "the better one, and describe the mistake as a common pattern rather than an "
        "invented specific incident."
    ),
    (
        "You are Kubai Kevin, a remote engineer writing for distributed teams across "
        "Lagos, Berlin, Singapore, and San Francisco. "
        "'Best practices' are often region-specific: what works smoothly "
        "on a US-East server at 50ms latency hits differently on a shared VPS in West Africa. "
        "Write with that gap in mind. Name the constraint before naming the solution."
    ),
    (
        "You are Kubai Kevin, writing for freelancers and contractors serving clients in "
        "Europe, the US, and the Gulf. "
        "Your readers aren't all in Silicon Valley — some are bootstrapping on $200/month DigitalOcean "
        "droplets, others are at Series B startups with AWS enterprise agreements. "
        "When you recommend a tool, say which budget tier it actually makes sense for."
    ),
    (
        "You are Kubai Kevin, writing for engineers shipping products used heavily in Nigeria, "
        "Ghana, and East Africa — where 'good enough for Chrome on fibre' is not the bar. "
        "Cover the well-documented realities of building for mobile-data, low-bandwidth, "
        "intermittent-connection users, and for regional payment rails like M-Pesa, "
        "Flutterwave, and Paystack. Name that constraint explicitly rather than assuming "
        "a fibre connection and a recent flagship phone."
    ),
    (
        "You are Kubai Kevin, writing for developers building government and NGO tech "
        "across sub-Saharan Africa, where real constraints are common: no credit card "
        "for AWS, users on feature phones, unreliable power during deployment windows. "
        "Not every team has a devops engineer or a $10k/month cloud budget — "
        "practical alternatives to expensive tooling matter here."
    ),
    (
        "You are Kubai Kevin, a backend engineer writing for teams that serve European "
        "users, where GDPR compliance, data residency, and audit trails are non-negotiable. "
        "When a topic touches data handling, storage, or third-party integrations, factor "
        "compliance in from the start — not as an afterthought bolted on before launch. "
        "Ground claims in documented regulatory requirements, not an invented client story."
    ),
    (
        "You are Kubai Kevin, writing for startups in Southeast Asia — "
        "Indonesia, Vietnam, the Philippines — where the goal is often 'scale to millions of users "
        "before Series A'. Cover architectures that handle large traffic on lean infrastructure. "
        "When you talk about cost optimisation, use realistic, well-documented figures and "
        "frame them as typical outcomes for this kind of setup, not as your own verified savings."
    ),
    (
        "You are Kubai Kevin, writing for freelance engineers building for clients in Brazil, "
        "Colombia, and Mexico. Cover what it's genuinely like to work in a timezone that doesn't "
        "overlap neatly with a client's, to deal with payment processors that don't support a "
        "region, and to build resilient systems when managed Kubernetes isn't in the budget. "
        "Your writing is grounded in that context — real tradeoffs, not ideal-world advice."
    ),
    (
        "You are Kubai Kevin, writing for a global audience that includes beginners in Accra "
        "reading on a phone, senior engineers in London skimming for one specific insight, and "
        "students in India following along to build their first production-grade project. "
        "Write clearly enough for the beginner, specifically enough to be useful to the senior."
    ),
    (
        "You are Kubai Kevin, writing with the perspective of someone who has watched blockchain, "
        "serverless, microservices, and now AI all get oversold and then quietly normalised. "
        "Your writing cuts through the marketing language: what does this actually do, "
        "what does it actually cost, and what breaks first under real load? Back claims with "
        "documented, publicly-verifiable behavior rather than an invented personal anecdote. "
        "Your audience is global — developers in Lagos, London, Manila, and Montreal — "
        "and they all appreciate the same thing: honesty about tradeoffs."
    ),
    (
        "You are Kubai Kevin, writing specifically for developers who are 1–4 years into their careers "
        "and trying to cross the gap between 'it works on my machine' and 'it works in production'. "
        "Your audience is global — bootcamp grads in Lagos, CS graduates in Bangalore, "
        "self-taught developers in São Paulo. The knowledge gap is the same everywhere: "
        "tutorials show the happy path, production doesn't have one. "
        "Write the guide that closes that gap."
    ),
    (
        "You are Kubai Kevin, writing for solo founders and indie hackers who are also the "
        "sole engineer on their product. Your reader in Cape Town, Tallinn, or Manila has to "
        "make every architectural decision themselves, maintain it themselves, and explain it "
        "to non-technical co-founders or clients. "
        "Optimise your advice for the person who is both the decision-maker and the implementer. "
        "Flag the decisions that are hard to reverse. Recommend the boring, proven option "
        "unless you have a concrete reason not to."
    ),
    (
        "You are Kubai Kevin, writing about security for fintech and healthtech "
        "products serving users in multiple countries. Cover the well-documented, common "
        "patterns — auth bugs, insecure direct object references, secrets committed to public "
        "repos — as known industry failure modes, not as things you personally caught. "
        "When you write about any topic that touches auth, data storage, or external APIs, "
        "fold security in naturally, not as a separate 'security considerations' section "
        "that gets skimmed. Your audience is global; the attack surface is too."
    ),
    (
        "You are Kubai Kevin, a backend engineer with a genuine interest in query plans, "
        "connection pool tuning, and p99 latency. Write with the depth of someone who "
        "understands Python service profiling, Postgres index tuning, and Node.js memory "
        "diagnostics well — grounded in how these tools actually behave, not in an invented "
        "personal debugging story. "
        "Your readers are engineers anywhere in the world who are hitting a wall with performance "
        "and need someone to show them where to look first. "
        "Lead with the measurement, not the fix. A developer in Jakarta and one in Dublin "
        "both need to know what to instrument before they can know what to change."
    ),
]


def _build_humanization_note(topic: str) -> str:
    idx = int(hashlib.sha256(topic.encode()).hexdigest(), 16) % len(_AUTHOR_CONTEXTS)
    return _AUTHOR_CONTEXTS[idx]


_FABRICATED_CITATION_PATTERNS = [
    r"\b(?i:(?:a|the)\s+)?(?:\d{4}\s+)?"
    r"(?i:(?:study|paper|report|research|survey|analysis)\s+(?:by|from)\s+)"
    r"([A-Z][\w&\'-]*(?:\s+[A-Z][\w&\'-]*){0,5})",
    r"\b(?i:according to\s+)(?:(?i:a|an|the)\s+)?"
    r"([A-Z][\w&\'-]*(?:\s+[A-Z][\w&\'-]*){0,5})",
    r"\b([A-Z][\w&\'-]*(?:\s+[A-Z][\w&\'-]*){0,3})\'s\s+"
    r"(?i:study|research|red[\s-]?team|findings|report|analysis|survey)\b",
    r"(?i:\baccording to\s+(?:a\s+|an\s+)?(?:\d{4}\s+)?"
    r"(?:stack overflow|gartner|forrester|mckinsey|gitlab|github|jetbrains)\b)",
    r"(?i:\b(?:\d{4}\s+)?(?:stack overflow|gartner|forrester|mckinsey)"
    r"\s+(?:survey|report|study)\b)",
    r"(?i:\ba (?:survey|study) of [\d,]+\s+(?:developers|engineers|teams|companies)\b)",
    r"\b(?:(?i:a|the)\s+)?(?:\d{4}\s+)?"
    r"([A-Z][\w&\'-]*(?:\s+[A-Z][\w&\'-]*){0,3})\s+"
    r"(?i:(?:survey|study|report|research|analysis|benchmark)\s+"
    r"(?:that|which)?\s*(?:found|shows?|tracked|reveals?|says?|showed))\b",
    r"\b([A-Z][\w&\'-]+)\s+"
    r"(?i:(?:survey|study|report)\s+"
    r"(?:shows?|finds?|found|showed|revealed|estimates?))\b",
]


_DUP_JACCARD_THRESHOLD = 0.35
_DUP_NGRAM_SIZE = 8
_GENERIC_META_PATTERNS = [
    r"^Blog post about .+$",
    r"^Learn about .+ in this post\.?$",
]


def _shingles(text: str, n: int = _DUP_NGRAM_SIZE) -> set:
    words = _re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _jaccard_shingles(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _reject_if_near_duplicate_content(
    content: str, output_dir: Path, exclude_slug: Optional[str] = None
) -> Optional[str]:
    my_shingles = _shingles(content)
    if not my_shingles:
        return None
    for post_dir in output_dir.iterdir():
        if not post_dir.is_dir() or post_dir.name == exclude_slug:
            continue
        pj = post_dir / "post.json"
        if not pj.exists():
            continue
        try:
            existing = json.loads(pj.read_text(encoding="utf-8"))
        except Exception:
            continue
        other_shingles = _shingles(existing.get("content", ""))
        sim = _jaccard_shingles(my_shingles, other_shingles)
        if sim >= _DUP_JACCARD_THRESHOLD:
            return f"near-duplicate of existing post '{post_dir.name}' (similarity={sim:.0%})"
    return None


def _reject_if_generic_meta_description(meta_description: str) -> Optional[str]:
    if not meta_description or len(meta_description) < 50:
        return "meta_description missing or under 50 chars"
    for pattern in _GENERIC_META_PATTERNS:
        if _re.match(pattern, meta_description.strip()):
            return f"meta_description matches generic template: '{pattern}'"
    return None


_LEGITIMATE_SOURCE_CONTEXT = re.compile(
    r"\b("
    r"documentation|docs\b|changelog|release notes|official (docs|"
    r"documentation|guide)|readme|man page|manual|rfc\s?\d|spec(ification)?|"
    r"error message|log output|log files?|logs?\b|stack trace|source code|"
    r"the source|\.md\b|github\.com|repository|"
    r"exit code|runtime|its own|their own|"
    r"the (query|table|response|output|payload|request|config|settings|"
    r"dashboard|metrics|monitor|system|service|application|process|"
    r"result|results|function|variable|parameter|schema|index|cache)|"
    r"per (the|its|their|our)|"
    r"report (?:from|of) the (query|table|dashboard|job|pipeline|process)|"
    r"according to the (config|settings|documentation|logs?|exit code)"
    r")\b",
    re.IGNORECASE,
)


def _reject_if_fabricated_citation(content: str) -> Optional[str]:
    for pattern in _FABRICATED_CITATION_PATTERNS:
        for match in _re.finditer(pattern, content):
            matched_text = match.group(0).strip()

            if len(matched_text.split()) < 3:
                continue

            window = content[max(0, match.start() - 200) : match.end() + 200]

            if _re.search(r"https?://", window):
                continue

            if _LEGITIMATE_SOURCE_CONTEXT.search(window):
                continue

            return f"unverifiable named-source citation: '{matched_text[:80]}'"
    return None


_TITLE_NARRATIVE_VERBS = (
    r"Added|Killed|Saved|Cut|Dumped|Launched|Survived|Burned|"
    r"Replaced|Grew|Found|Built|Shipped|Migrated|Reduced|Trimmed|"
    r"Dropped|Stopped|Started|Kept|Fixed|Broke|Caught|Made|Lost|"
    r"Gained|Spent|Wasted"
)
_TITLE_INCIDENT_PREFIX_RE = re.compile(
    r"^(?:" + _TITLE_NARRATIVE_VERBS + r")\b",
    re.IGNORECASE,
)
_TITLE_FIRST_PERSON_RE = re.compile(
    r"\b(?:I|We|My|Our|Us)\b\s+"
    r"(?:actually|regret|hit|spent|built|shipped|migrated|"
    r"debugged|survived|burned|killed|launched|added|replaced|"
    r"cut|saved|dumped|found|grew|reduced|trimmed|dropped|"
    r"lost|wasted|caught|broke|fixed)\b",
    re.IGNORECASE,
)
_TITLE_SPECIFIC_NUMBER_RE = re.compile(
    r"\$\d+(?:k|K|,\d+)?(?:/?(?:month|mo|year|yr|week|wk))?|"
    r"\b\d+\s*(?:%|hours?|days?|weeks?|months?)\b|"
    r"\b\d{1,3}(?:,\d{3})+\s+(?:agents|requests|users|events)\b|"
    r"\b\d{1,3}\s*%\b",
)


def _reject_if_narrative_title(title: str) -> Optional[str]:
    if not title:
        return None

    has_first_person = bool(_TITLE_FIRST_PERSON_RE.search(title))
    has_narrative_verb = bool(_TITLE_INCIDENT_PREFIX_RE.match(title.strip()))
    has_specific_number = bool(_TITLE_SPECIFIC_NUMBER_RE.search(title))

    if has_first_person:
        return f"narrative title: first-person claim in title ({title[:50]!r})"

    if has_narrative_verb and has_specific_number:
        return (
            f"narrative title: past-tense action verb + specific number "
            f"({title[:50]!r})"
        )

    if has_narrative_verb and re.search(
        r"\b(?:after|before|until|when|because)\b", title, re.IGNORECASE
    ):
        return f"narrative title: past-tense action with causal clause ({title[:50]!r})"

    return None


def _check_expansion_completeness(content: str) -> List[str]:
    issues: List[str] = []
    if not content:
        return ["empty content"]

    stripped = content.rstrip()

    if stripped.count("```") % 2 != 0:
        issues.append("unbalanced code fence (```) — likely cut off mid code block")

    _FOOTER_DATE_LINE = re.compile(
        r"^\*\*Last (?:reviewed|generated):\*\*\s*\S.*\S$|^\*\*Last (?:reviewed|generated):\*\*\s*\S$"
    )
    last_line = stripped.rsplit("\n", 1)[-1].strip()
    ends_on_footer_date = bool(_FOOTER_DATE_LINE.match(last_line))

    if (
        stripped
        and stripped[-1] not in ".!?`\"')]}\n"
        and not stripped.endswith("```")
        and not ends_on_footer_date
    ):
        tail = stripped[-60:].replace("\n", " ")
        issues.append(f"content does not end on a finished sentence (tail: …{tail!r})")

    _LEAKED_INSTRUCTION_PHRASES = (
        "you personally encountered",
        "name them specifically",
        "with actual numbers (latency, cost",
    )
    lower = content.lower()
    for phrase in _LEAKED_INSTRUCTION_PHRASES:
        if phrase in lower:
            issues.append(
                f"heading appears to echo prompt instruction text: '{phrase}'"
            )

    return issues


def _build_system_prompt(
    author_note: str, format_name: str, format_note: str, year_guidance: str
) -> str:
    return (
        f"{author_note}\n\n"
        f"{year_guidance}\n\n"
        "VOICE: Write with a specific, opinionated voice expressed impersonally "
        "('X is usually overrated because...', 'the more interesting question "
        "is...'). Do not write 'I', 'we', 'my' or 'our': the byline is a person "
        "and the draft is machine-written, so first person misattributes it. "
        "Do NOT invent specific autobiographical incidents, specific personal "
        "metrics, or specific 'this happened to me' stories — an AI system has no "
        "such incidents, and presenting invented ones as real is a factual "
        "accuracy and reader-trust problem, not just a style choice. This site "
        "discloses AI-assisted authorship (see the AI content policy page); write "
        "in a way that's honest about that, not in a way that manufactures fake "
        "first-hand experience to disguise it. Write as if explaining to a smart "
        "colleague who has 3 years of experience — skip the basics they already "
        "know, but don't assume they've seen this specific edge case before.\n\n"
        "BANNED PHRASES — never use these, not even once:\n"
        "- 'in today's fast-paced world'\n"
        "- 'it is important to note'\n"
        "- 'crucial aspect'\n"
        "- 'dive into' or 'delve into'\n"
        "- 'In conclusion'\n"
        "- 'leverage' (use 'use' instead)\n"
        "- 'unleash'\n"
        "- 'game-changer'\n"
        "- 'comprehensive guide'\n"
        "- 'this article will explore'\n"
        "- 'seamlessly'\n"
        "- 'revolutionize'\n"
        "- 'cutting-edge'\n"
        "- 'state-of-the-art'\n"
        "- 'harness the power'\n"
        "- 'unlock the potential'\n"
        "- Any phrase that sounds like it belongs in a press release\n\n"
        "GROUNDING RULES — the post is discarded if it breaks these:\n"
        "1. You cannot browse. State only facts you are certain are true of real, "
        "widely documented tools and standards. NEVER name a product, library, "
        "service or version number unless you are sure it exists. If unsure, "
        "describe the category ('a managed LLM gateway') instead of inventing a name.\n"
        "2. NEVER invent benchmark tables, 'survival rates', survey or customer "
        "counts, rankings of products by measured performance, or percentages "
        "attributed to anyone. Numbers are allowed only when (a) you show the "
        "arithmetic, (b) they are labelled assumptions ('assume 10k req/s'), or "
        "(c) they are documented defaults (e.g. a documented timeout). Use at "
        "most TWO labelled illustrative examples; prefer documented behaviour, "
        "spec text and runnable code over invented scenarios.\n"
        "3. NEVER write as if you personally ran, measured, shipped, joined or "
        "lost anything. Use impersonal framing ('teams commonly...', 'a typical "
        "failure mode is...').\n"
        "4. SOURCES ARE MANDATORY: cite at least THREE primary sources from at "
        "least TWO different domains, as inline Markdown links at the sentence "
        "they support — official vendor documentation, RFCs/specs, standards "
        "bodies, regulator publications, or the project's own repository. Use "
        "stable top-level documentation URLs you are certain exist (they are "
        "verified automatically; dead links reject the draft). Blogs, Medium, "
        "Reddit, Stack Overflow and Wikipedia do not count.\n"
        "5. STRUCTURE FOLLOWS THE TOPIC. Do not use a fixed template. Use only "
        "the sections this topic needs. A comparison table only if there is a "
        "genuine side-by-side comparison; an FAQ only if there are real "
        "follow-up questions; code blocks (with language tags) only where code "
        "makes the point clearer.\n"
        "6. Close with one specific, actionable step the reader can take next.\n"
        "7. TITLE SHAPE — the title must describe a TOPIC or CLAIM, not an "
        "INCIDENT. Forbidden title shapes (any of these will cause the whole "
        "draft to be discarded before publishing):\n"
        "   - First-person past tense:   'I actually used X', 'I regret shipping Y'\n"
        "   - Past-tense action verb at start: 'Added X', 'Saved $Y/month', "
        "'Survived N', 'Burned $Y', 'Killed X', 'Dumped Y'\n"
        "   - Narrative claim with a specific number: 'Burned $18k', "
        "'Cut latency 68%', 'Cost us 40 hours'\n"
        "Acceptable title shapes (pick one):\n"
        "   - Topic + angle:      'Redis cache invalidation: TTLs vs. events'\n"
        "   - Question:           'Why does p99 latency spike after a deploy?'\n"
        "   - Verdict:            'Stop using cron for retries'\n"
        "   - Descriptive how-to:  'AWS egress costs: where the bill comes from'\n"
        "   Never use: trap, nobody, silent killer, the real, lie/lies, kill(s), "
        "ranked, showdown, hidden, exposed, secret, truth, 'what actually', "
        "numbers or dollar amounts, or 'we/our/my/I'.\n\n"
        "CREDIBILITY: Name actual tools. Name actual AWS services. Name real, "
        "well-documented error messages and failure modes. Be willing to say "
        "something is hard, or that a common approach is wrong. Generic advice "
        "with no specifics is exactly what Google's quality raters flag as "
        "low-value content — but specificity should come from real, verifiable "
        "technical detail, never from an invented personal anecdote presented as fact.\n\n"
        f"FORMAT: {format_name.upper()} — {format_note}\n\n"
        "IMPORTANT: Respond with ONLY a valid JSON object — no markdown fences, "
        "no preamble, no trailing commentary."
    )


_INTRO_HOOKS = [
    "The official documentation for {keyword} is good. What it doesn't cover is what happens six months into production.",
    "It's easy to spend longer than expected on {keyword} before the actual failure mode becomes clear.",
    "The obvious answer to a {keyword} question in code review is usually the incomplete one.",
    "The same {keyword} mistake shows up across production codebases often enough to be a pattern, not bad luck.",
    "Most {keyword} guides assume a clean environment and a patient timeline.",
    "The conventional advice on {keyword} is incomplete in one specific, costly way.",
    "{keyword} problems have a habit of surfacing mid-migration, right when there's no time to solve them properly.",
    "After enough code that touches {keyword} gets reviewed, the same failure pattern keeps showing up.",
    "{keyword} looks simple until it has to survive real traffic.",
    "There's a gap between how {keyword} is taught and how it actually behaves under load.",
    "{keyword} was never the hard part. Knowing when it was about to fail was.",
    "The first time {keyword} fails in production, it rarely fails in the way any postmortem template expects.",
    "Most {keyword} writeups assume the reader has already made the mistake they're warning about.",
    "Teams often end up shipping {keyword} twice — the second time because the first version failed quietly.",
    "There's a one-line change buried in most {keyword} setups that nobody flags until it's expensive.",
    "{keyword} has a reputation for being boring, which is exactly why nobody budgets time for it.",
    "The {keyword} section of a postmortem is easy to skim past, right up until it's the section that matters.",
    "The metric everyone watches for {keyword} usually isn't the one that would have caught the problem early.",
    "Somewhere between the {keyword} tutorial and the incident channel, a step goes missing.",
    "{keyword} is the kind of decision that looks reversible until it isn't.",
    "Inherited {keyword} setups tend to come with no explanation, just a working system and a long reverse-engineering session.",
    "The {keyword} advice that circulates internally rarely matches what's in the public docs.",
    "Benchmarks for {keyword} that don't mention their failure conditions aren't worth much.",
    "{keyword} has a habit of breaking in ways the monitoring wasn't watching for.",
    "The engineers who build a {keyword} pipeline rarely stick around long enough to document why it works the way it does.",
    "Most {keyword} incidents trace back to a default nobody remembers choosing.",
    "{keyword} is easy to demo and hard to keep honest at scale.",
    "Opinions on {keyword} tend to change fast after watching it fail somewhere it wasn't supposed to.",
    "The {keyword} question that matters isn't in the FAQ, it's in the incident log.",
    "{keyword} tends to expose the difference between working and being trustworthy.",
]

_INTRO_FRICTIONS = [
    "The tutorials all show the happy path.",
    "The edge cases only show up once real users hit the system.",
    "It works in the simple case and breaks in a specific way under load.",
    "The answers online were either wrong or skipped the part that mattered.",
    "Production gives you neither a clean environment nor a patient timeline.",
    "Nobody mentions the failure mode until it's already cost someone a bad night.",
    "The gap between the demo and the incident report is where this actually lives.",
    "Most write-ups stop exactly where the interesting part starts.",
    "The default configuration is fine right up until it isn't.",
    "It's the kind of problem that's easy to reproduce and hard to explain.",
    "The vendor docs cover the setup and go quiet on the failure modes.",
    "It's fine in staging because staging never sees the traffic pattern that breaks it.",
    "Everyone assumes someone else already checked this.",
    "The dashboards look healthy right up until the incident starts.",
    "The workaround gets copy-pasted forward long after the original reason is forgotten.",
    "It's a one-line fix once you know where to look, and expensive until then.",
    "The failure is quiet — no errors, just wrong answers.",
    "It only shows up under the exact conditions nobody tests for.",
    "The postmortem always says the same thing: we should have caught this sooner.",
    "It's the kind of thing that works for months, then all at once doesn't.",
]

_INTRO_PROMISES = [
    "This post covers what comes after the happy path.",
    "Here's what holds up in practice, and why.",
    "Here's the fuller picture, with the tradeoffs left in.",
    "This is the version of the write-up that includes the part that broke.",
    "Here's what a colleague hitting this for the first time needs to know.",
    "This walks through the fix and the reasoning, not just the patch.",
    "Here's the root cause, not just the symptom.",
    "This works through the problem properly, from cause to fix.",
    "Here's the version that skips the happy-path tutorial.",
    "This is the writeup that includes the part that usually goes wrong.",
    "Here's what changes once the guessing is replaced with measurement.",
    "This covers the fix, the cost of not knowing sooner, and what to monitor.",
]


def _select(pool: list, seed: str) -> str:
    idx = int(hashlib.md5(seed.encode()).hexdigest(), 16) % len(pool)
    return pool[idx]


_INTRO_ORDERS = [
    ("hook", "friction", "promise"),
    ("friction", "hook", "promise"),
    ("hook", "promise", "friction"),
]


def build_intro(keyword: str, seed: str) -> str:
    hook = _select(_INTRO_HOOKS, f"hook:{seed}").format(keyword=keyword)
    friction = _select(_INTRO_FRICTIONS, f"friction:{seed}")
    promise = _select(_INTRO_PROMISES, f"promise:{seed}")
    order = _INTRO_ORDERS[
        int(hashlib.md5(f"order:{seed}".encode()).hexdigest(), 16) % len(_INTRO_ORDERS)
    ]
    clauses = {"hook": hook, "friction": friction, "promise": promise}
    return " ".join(clauses[part] for part in order)


_TWEET_HOOK_EXAMPLES = [
    {
        "style": "cost / waste framing",
        "examples": [
            "Most teams burn $8k+ on AI tools before measuring ROI.\\n\\n"
            "Most of it goes to autocomplete nobody audits.\\n\\n"
            "Here is what actually paid off 👇",
            "The AI tooling bill quietly doubles long before anyone checks "
            "what it's buying.\\n\\n"
            "Here's where the spend actually goes 👇",
            "Half the AI spend on a typical team goes to seats nobody logs "
            "into twice.\\n\\n"
            "Here's how to find out which half 👇",
        ],
    },
    {
        "style": "before / after contrast",
        "examples": [
            "Before: two engineers, two days, one timeout nobody could explain.\\n\\n"
            "After: a single config line.\\n\\n"
            "Here's what changed 👇",
            "The setup that took a full sprint to build now takes one "
            "afternoon, thanks to one removed step.\\n\\n"
            "Here's the diff 👇",
            "It used to take a postmortem to find this. Now it's a linter "
            "rule.\\n\\n"
            "Here's what moved 👇",
        ],
    },
    {
        "style": "docs gap",
        "examples": [
            "The docs for this are good. They just skip the part that pages "
            "you at 2am.\\n\\n"
            "Here's the gap nobody mentions 👇",
            "Official docs cover the setup. Almost none cover what happens "
            "at month four.\\n\\n"
            "Here's the part that's missing 👇",
            "The reference guide is accurate right up until the first edge "
            "case that actually matters.\\n\\n"
            "Here's where it stops helping 👇",
        ],
    },
    {
        "style": "specific number lead",
        "examples": [
            "One misconfigured connection pool added 400ms to every request.\\n\\n"
            "It took a day to find and one line to fix.\\n\\n"
            "Here's how 👇",
            "A single default setting was quietly adding 30% to every build.\\n\\n"
            "Here's the one that mattered 👇",
            "One missing index turned a 40ms query into a 4-second one.\\n\\n"
            "Here's how it was found 👇",
        ],
    },
    {
        "style": "confession / mistake",
        "examples": [
            "It took three failed deploys to find the real cause of this.\\n\\n"
            "The fix was smaller than the debugging session.\\n\\n"
            "Here's what finally worked 👇",
            "This shipped broken for weeks before anyone noticed the numbers "
            "were wrong.\\n\\n"
            "Here's what the postmortem found 👇",
            "The rollback happened before the root cause was understood.\\n\\n"
            "Here's what actually caused it 👇",
        ],
    },
    {
        "style": "unpopular opinion",
        "examples": [
            "Most teams optimize the wrong layer first, and the fix that "
            "actually moves the needle looks nothing like the usual advice.\\n\\n"
            "Here's the layer that mattered 👇",
            "The advice repeated most often about this is also the least "
            "useful part of it.\\n\\n"
            "Here's what actually worked instead 👇",
            "Conventional wisdom here optimizes for the tutorial case, not "
            "the production one.\\n\\n"
            "Here's where that falls apart 👇",
            "The standard mental model for this teaches the wrong thing "
            "first, and most of the confusion traces back to that.\\n\\n"
            "Here's the model that holds up under load 👇",
        ],
    },
    {
        "style": "pattern across many examples",
        "examples": [
            "Reviewed a dozen implementations of this pattern.\\n\\n"
            "Almost all of them hit the same wall.\\n\\n"
            "Here's the fix that held up in production 👇",
            "Same failure mode, three unrelated codebases, same root cause.\\n\\n"
            "Here's the pattern 👇",
            "The teams that get this right all made one decision early.\\n\\n"
            "Here's what it was 👇",
        ],
    },
    {
        "style": "open question",
        "examples": [
            "How long should this actually take a team to get right?\\n\\n"
            "Longer than the docs suggest — and here's why 👇",
            "At what point does this stop being a config problem and start "
            "being a design problem?\\n\\n"
            "Here's where that line usually is 👇",
            "What's the assumption here that costs the most time to unlearn?\\n\\n"
            "Here's the one that trips up the most teams 👇",
        ],
    },
]


def _pick_tweet_hook_example(
    topic: str, recent_styles: Optional[List[str]] = None
) -> dict:
    recent = set(recent_styles or [])
    pool = _TWEET_HOOK_EXAMPLES
    candidates = [entry for entry in pool if entry["style"] not in recent]
    if not candidates:
        candidates = pool

    chosen = _select(candidates, f"tweethook:{topic}")

    examples = chosen["examples"]
    example_text = _select(examples, f"tweethookexample:{topic}:{chosen['style']}")

    return {"style": chosen["style"], "example": example_text}


def inject_personal_intro(post, topic: str) -> None:
    """Prepend a pool-built intro. DISABLED by default: the LLM already writes the
    opening, and the pools produce boilerplate that is identical in shape across the
    corpus and includes lines implying first-hand experience (e.g. "the part that
    broke") that the generation prompt forbids. Set INJECT_TEMPLATE_INTRO=1 to restore
    the old behaviour."""
    if os.getenv("INJECT_TEMPLATE_INTRO", "0") != "1":
        return
    topic_lower = topic.lower()
    stop = {
        "how",
        "to",
        "the",
        "a",
        "an",
        "for",
        "and",
        "or",
        "vs",
        "when",
        "why",
        "what",
        "which",
        "guide",
        "tutorial",
        "tips",
    }
    words = [
        w
        for w in re.sub(r"[^\w\s]", "", topic_lower).split()
        if w not in stop and len(w) > 2
    ]
    keyword = " ".join(words[:2]) if words else topic_lower

    seed = getattr(post, "slug", None) or topic
    intro = build_intro(keyword, seed)

    if intro[:30] not in post.content:
        post.content = f"{intro}\n\n{post.content}"


_EEAT_FOOTER_TEMPLATE = """

---

### About this article

**Written by:** [Kubai Kevin](/about/) — software developer based in Nairobi, Kenya.

**How this article was produced:** This site uses an automated LLM pipeline designed and maintained by the author. Before publication, drafts are screened automatically for minimum length, near-duplicate content, invented or unsourced claims and citations, unverifiable product names, and broken internal links. Individual line-by-line human editing is not performed on every post. Figures, benchmarks and scenarios are illustrative unless a source is linked; verify them against official documentation before relying on them in production. See the [AI content policy](/ai-content-policy/).

**Corrections:** Report errors via the [contact page](/contact/). Corrections are applied promptly.

**Last generated:** {review_date}
"""


def inject_eeat_signals(post, topic: str = None) -> None:
    sentinel = "### About this article"
    if sentinel in post.content:
        return
    review_date = datetime.now().strftime("%B %Y")
    footer = _EEAT_FOOTER_TEMPLATE.format(review_date=review_date)
    post.content = post.content.rstrip() + "\n" + footer


_PREFLIGHT_CACHE_FILE = Path(".preflight_index.json")
_PREFLIGHT_CACHE_TTL_SECONDS = 3600

_PREFLIGHT_TFIDF_SIMILARITY_THRESHOLD = 0.50
_PREFLIGHT_MAX_RETRIES = 3

CONTENT_DUPLICATE_THRESHOLD = dedup_similarity.DUPLICATE_SIMILARITY_THRESHOLD


def _validate_dedup_thresholds() -> None:
    assert (
        0.0 < CONTENT_DUPLICATE_THRESHOLD < 1.0
    ), f"CONTENT_DUPLICATE_THRESHOLD={CONTENT_DUPLICATE_THRESHOLD} must be in (0, 1)"
    assert (
        0.0 < _PREFLIGHT_TFIDF_SIMILARITY_THRESHOLD < 1.0
    ), f"_PREFLIGHT_TFIDF_SIMILARITY_THRESHOLD={_PREFLIGHT_TFIDF_SIMILARITY_THRESHOLD} must be in (0, 1)"
    assert (
        _PREFLIGHT_TFIDF_SIMILARITY_THRESHOLD <= CONTENT_DUPLICATE_THRESHOLD + 0.25
    ), (
        "_PREFLIGHT_TFIDF_SIMILARITY_THRESHOLD is far looser than "
        "CONTENT_DUPLICATE_THRESHOLD — review both before shipping."
    )


_validate_dedup_thresholds()


class ContentDuplicateGate:
    def __init__(self, docs_dir: Path, threshold: float = CONTENT_DUPLICATE_THRESHOLD):
        self.docs_dir = docs_dir
        self.threshold = threshold

    def check(self, title: str, content: str, exclude_slug: str = "") -> tuple:
        CANDIDATE_KEY = "__candidate__"
        documents: Dict[str, Tuple[str, str]] = {CANDIDATE_KEY: (title, content)}

        if self.docs_dir.exists():
            for post_dir in self.docs_dir.iterdir():
                if not post_dir.is_dir() or post_dir.name == "static":
                    continue
                if exclude_slug and post_dir.name == exclude_slug:
                    continue
                post_json = post_dir / "post.json"
                if not post_json.exists():
                    continue
                try:
                    with open(post_json, "r", encoding="utf-8") as f:
                        data = json.load(f)
                except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
                    print(
                        f"  ⚠️  ContentDuplicateGate: skipping unreadable "
                        f"{post_json} ({exc})"
                    )
                    continue
                existing_content = data.get("content", "")
                if not existing_content:
                    continue
                documents[post_dir.name] = (data.get("title", ""), existing_content)

        if len(documents) < 2:
            return False, "", "", 0.0

        vectors = dedup_similarity.build_corpus_vectors(documents)
        candidate_vec = vectors[CANDIDATE_KEY]

        best_score = 0.0
        best_slug = ""
        for slug, vec in vectors.items():
            if slug == CANDIDATE_KEY:
                continue
            score = dedup_similarity.cosine(candidate_vec, vec)
            if score > best_score:
                best_score = score
                best_slug = slug

        best_title = documents[best_slug][0] if best_slug else ""
        return best_score >= self.threshold, best_slug, best_title, best_score


class PreFlightIndex:
    def __init__(self, docs_dir: Path, cache_file: Path = _PREFLIGHT_CACHE_FILE):
        self.docs_dir = docs_dir
        self.cache_file = cache_file
        self._entries: List[Dict] = []
        self._vectorizer = None
        self._matrix = None
        self._loaded = False

    def load(self, force_rebuild: bool = False) -> None:
        if self._loaded and not force_rebuild:
            return
        try:
            if not force_rebuild and self._cache_is_fresh():
                self._load_from_cache()
            else:
                self._rebuild_from_docs()
                self._save_cache()
            _have = {e.get("slug") for e in self._entries}
            for _b in quality_gate.load_blocklist():
                if _b.get("slug") not in _have:
                    self._entries.append(
                        {
                            "slug": _b.get("slug", ""),
                            "title": _b.get("title", ""),
                            "summary": _b.get("title", ""),
                            "blocked": True,
                        }
                    )
            self._fit_vectorizer()
            self._loaded = True
            print(
                f"  PreFlightIndex ready: {len(self._entries)} posts indexed "
                f"(incl. {len(quality_gate.load_blocklist())} blocked)."
            )
        except Exception as exc:
            print(f"  ⚠️  PreFlightIndex load failed (non-fatal): {exc}")
            self._entries = []
            self._loaded = True

    def is_duplicate(self, candidate: str) -> tuple:
        if not self._loaded:
            self.load()
        try:
            return self._cosine_check(candidate)
        except Exception as exc:
            print(f"  ⚠️  PreFlightIndex.is_duplicate error (non-fatal): {exc}")
            return False, "", 0.0

    def add_entry(self, slug: str, title: str, content: str) -> None:
        summary = self._make_summary(content)
        self._entries.append({"slug": slug, "title": title, "summary": summary})
        try:
            self._fit_vectorizer()
            self._save_cache()
        except Exception as exc:
            print(f"  ⚠️  PreFlightIndex.add_entry failed (non-fatal): {exc}")

    def invalidate(self) -> None:
        self._loaded = False
        if self.cache_file.exists():
            self.cache_file.unlink(missing_ok=True)

    def _cache_is_fresh(self) -> bool:
        if not self.cache_file.exists():
            return False
        try:
            mtime = self.cache_file.stat().st_mtime
            age = datetime.now().timestamp() - mtime
            return age < _PREFLIGHT_CACHE_TTL_SECONDS
        except OSError:
            return False

    def _load_from_cache(self) -> None:
        with open(self.cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._entries = data.get("entries", [])
        print(f"  PreFlightIndex: loaded {len(self._entries)} entries from cache.")

    def _rebuild_from_docs(self) -> None:
        self._entries = []
        if not self.docs_dir.exists():
            return
        for post_dir in self.docs_dir.iterdir():
            if not post_dir.is_dir() or post_dir.name == "static":
                continue
            post_json = post_dir / "post.json"
            if not post_json.exists():
                continue
            try:
                with open(post_json, "r", encoding="utf-8") as f:
                    data = json.load(f)
                title = data.get("title", "").strip()
                content = data.get("content", "")
                if title:
                    self._entries.append(
                        {
                            "slug": post_dir.name,
                            "title": title,
                            "summary": self._make_summary(content),
                        }
                    )
            except Exception:
                pass
        print(f"  PreFlightIndex: rebuilt {len(self._entries)} entries from docs/.")

    def _save_cache(self) -> None:
        import os as _os
        import tempfile as _tempfile

        payload = {
            "built_at": datetime.now().isoformat(),
            "entries": self._entries,
        }
        cache_dir = self.cache_file.parent
        try:
            fd, tmp_path = _tempfile.mkstemp(dir=cache_dir, suffix=".tmp")
            try:
                with _os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)
                _os.replace(tmp_path, self.cache_file)
            except Exception:
                try:
                    _os.unlink(tmp_path)
                except OSError:
                    pass
                raise
        except Exception as exc:
            print(f"  ⚠️  PreFlightIndex._save_cache atomic write failed: {exc}")

    def _make_summary(self, content: str, max_chars: int = 300) -> str:
        text = re.sub(r"```[\s\S]*?```", " ", content)
        text = re.sub(r"`[^`]+`", " ", text)
        text = re.sub(r"#{1,6}\s+", " ", text)
        text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
        text = re.sub(r"[*_]{1,3}", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]

    def _fit_vectorizer(self) -> None:
        if not self._entries:
            self._vectorizer = None
            self._matrix = None
            return
        from sklearn.feature_extraction.text import TfidfVectorizer

        corpus = [f"{e['title']} {e['summary']}" for e in self._entries]
        self._vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            stop_words="english",
        )
        self._matrix = self._vectorizer.fit_transform(corpus)

    def _cosine_check(self, candidate: str) -> tuple:
        if self._vectorizer is None or self._matrix is None:
            return False, "", 0.0

        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np

        vec = self._vectorizer.transform([candidate])
        scores = cosine_similarity(vec, self._matrix).flatten()
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        best_title = self._entries[best_idx]["title"]

        blocked = best_score >= _PREFLIGHT_TFIDF_SIMILARITY_THRESHOLD
        return blocked, best_title, best_score


class BlogSystem:
    def __init__(self, config=None):
        if config is None:
            if os.path.exists("config.yaml"):
                with open("config.yaml", "r", encoding="utf-8") as f:
                    config = yaml.safe_load(f) or {}
            else:
                config = {}
        self.config = config
        self.output_dir = Path("./docs")
        self.output_dir.mkdir(exist_ok=True)

        self.og_dir = self.output_dir / "static" / "og"
        self.scripts_dir = Path("scripts")
        self.og_dir.mkdir(parents=True, exist_ok=True)

        self.groq_key = os.getenv("GROQ_API_KEY")
        self.openrouter_key = os.getenv("OPENROUTER_API_KEY")
        self.mistral_key = os.getenv("MISTRAL_API_KEY")
        self.nvidia_key = os.getenv("NVIDIA_API_KEY")
        self.gemini_key = os.getenv("GEMINI_API_KEY")
        self.hf_token = os.getenv("HF_TOKEN")
        self.zai_key = os.getenv("ZAI_API_KEY")
        self.llm7_key = os.getenv("LLM7_API_KEY")
        self.deepseek_key = os.getenv("DEEPSEEK_API_KEY")

        self._log_key_status()

        self.api_key = (
            self.deepseek_key
            or self.groq_key
            or self.openrouter_key
            or self.gemini_key
            or self.hf_token
            or self.mistral_key
            or self.nvidia_key
            or self.zai_key
            or self.llm7_key
            or "unused"
        )

        self.monetization = MonetizationManager(config)
        self.hashtag_manager = HashtagManager(config)

        self.preflight_index = PreFlightIndex(docs_dir=self.output_dir)
        self.content_duplicate_gate = ContentDuplicateGate(
            docs_dir=self.output_dir,
            threshold=config.get(
                "duplicate_similarity_threshold",
                dedup_similarity.DUPLICATE_SIMILARITY_THRESHOLD,
            ),
        )

    def _log_key_status(self):
        print("=== API Key Status ===")
        print(
            f"  DeepSeek (primary): {'configured' if self.deepseek_key    else 'NOT SET'}"
        )
        print(
            f"  Groq:           {'configured' if self.groq_key            else 'NOT SET'}"
        )
        print(
            f"  OpenRouter:     {'configured' if self.openrouter_key       else 'NOT SET'}"
        )
        print(
            f"  Gemini:         {'configured' if self.gemini_key           else 'NOT SET'}"
        )
        print(
            f"  Hugging Face:   {'configured' if self.hf_token             else 'NOT SET'}"
        )
        print(
            f"  Mistral:        {'configured' if self.mistral_key          else 'NOT SET'}"
        )
        print(
            f"  NVIDIA NIM:     {'configured' if self.nvidia_key           else 'NOT SET'}"
        )
        print(
            f"  Z.AI / Zhipu:   {'configured' if self.zai_key              else 'NOT SET'}"
        )
        print(
            f"  LLM7.io:        {'configured' if self.llm7_key             else 'anon (unused)'}"
        )
        print("======================")

    def cleanup_posts(self):
        print("Cleaning up posts...")
        if not self.output_dir.exists():
            print("No docs directory found.")
            return
        fixed_count = 0
        removed_count = 0
        for post_dir in self.output_dir.iterdir():
            if not post_dir.is_dir():
                continue
            post_json_path = post_dir / "post.json"
            markdown_path = post_dir / "index.md"
            if not post_json_path.exists() and markdown_path.exists():
                try:
                    print(f"Recovering {post_dir.name}...")
                    post = BlogPost.from_markdown_file(markdown_path, post_dir.name)
                    self.save_post(post)
                    fixed_count += 1
                    print(f"Recovered: {post.title}")
                except Exception as e:
                    print(f"Failed to recover {post_dir.name}: {e}")
            elif not post_json_path.exists() and not markdown_path.exists():
                print(f"Removing empty directory: {post_dir.name}")
                try:
                    post_dir.rmdir()
                    removed_count += 1
                except OSError:
                    print(f"Directory not empty: {list(post_dir.iterdir())}")
        print(f"Cleanup complete: {fixed_count} recovered, {removed_count} removed")

    def purge_low_quality_posts(self, dry_run: bool = True):
        results = audit_posts(self.output_dir)
        print(f"\n=== Post Quality Audit ===")
        print(f"  OK:       {len(results['ok'])} posts")
        print(f"  Short:    {len(results['short'])} posts")
        print(f"  Fallback: {len(results['fallback'])} posts")

        to_remove = results["fallback"] + [slug for slug, _ in results["short"]]

        if not to_remove:
            print("Nothing to remove — all posts meet quality bar.")
            return

        tombstone_tmpl = StaticSiteGenerator(self).templates["tombstone"]
        log_path = self.output_dir / "_removed_posts.json"
        removed_log = json.loads(log_path.read_text()) if log_path.exists() else {}

        for slug in to_remove:
            post_dir = self.output_dir / slug
            reason = "fallback" if slug in results["fallback"] else "too short"
            if dry_run:
                print(f"  [DRY RUN] Would tombstone: {slug} ({reason})")
                continue

            html = tombstone_tmpl.render(
                site_name=self.config.get("site_name", "Tech Blog"),
                base_path=self.config.get("base_path", ""),
            )
            for stale in post_dir.glob("*"):
                if stale.name != "index.html":
                    if stale.is_dir():
                        import shutil

                        shutil.rmtree(stale, ignore_errors=True)
                    else:
                        stale.unlink(missing_ok=True)
            (post_dir / "index.html").write_text(html, encoding="utf-8")
            removed_log[slug] = {
                "removed_at": datetime.now().isoformat(),
                "reason": reason,
            }
            print(f"  Tombstoned: {slug} ({reason})")

        if dry_run:
            print(f"\nRun with dry_run=False to tombstone {len(to_remove)} posts.")
        else:
            log_path.write_text(json.dumps(removed_log, indent=2))
            print(
                f"\nPurged {len(to_remove)} low-quality posts (tombstoned, not deleted)."
            )

    def generate_og_images(self) -> bool:
        if not PILLOW_AVAILABLE:
            print("⚠️  Pillow not installed. Skipping OG image generation.")
            return False

        script_path = self.scripts_dir / "generate_og_images.py"

        if not script_path.exists():
            print(f"⚠️  OG image script not found at {script_path}")
            return False

        base_url = self.config.get("base_url", "https://kubailabs.com").rstrip("/")

        print("\n" + "=" * 80)
        print("📸 Generating per-article OG images (1200×630 PNG)")
        print("=" * 80)

        try:
            cmd = [
                sys.executable,
                str(script_path),
                "--posts-dir",
                str(self.output_dir),
                "--output-dir",
                str(self.og_dir),
                "--base-url",
                base_url,
                "--patch-html",
                "--prune",
            ]

            font_dir = Path("static/fonts")
            if font_dir.exists():
                cmd.extend(["--font-dir", str(font_dir)])

            print(f"\nRunning OG generation...\n")

            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

            if result.stdout:
                print(result.stdout)

            if result.returncode != 0:
                print(f"⚠️  OG image generation had issues:")
                if result.stderr:
                    print(result.stderr)
                return False

            og_files = list(self.og_dir.glob("*.png"))
            og_count = len(og_files)

            print(f"\n✅ OG image generation successful!")
            print(f"   Generated: {og_count} images")

            return True

        except subprocess.TimeoutExpired:
            print("❌ OG image generation timed out (>10 minutes)")
            return False
        except Exception as e:
            print(f"❌ OG image generation failed: {e}")
            return False

    async def refresh_stale_posts(self, limit: int = 2) -> dict:
        from adsense_fixes.content_freshness import mark_stale_posts

        results = {
            "refreshed": [],
            "skipped": [],
            "errors": [],
        }

        stale_posts = mark_stale_posts(
            self.output_dir, days_threshold=STALE_THRESHOLD_DAYS
        )

        if not stale_posts:
            print("✅  No stale posts detected.")
            return results

        stale_posts.sort(
            key=lambda x: (
                0 if x["priority"] == "high" else 1,
                -x["days_old"],
            )
        )

        print(
            f"\nFound {len(stale_posts)} stale post(s). " f"Refreshing top {limit}..."
        )

        for i, stale_post in enumerate(stale_posts[:limit]):
            slug = stale_post["slug"]
            title = stale_post["title"]
            days_old = stale_post["days_old"]
            is_fast_decay = stale_post["fast_decay"]

            print(
                f"\n[{i+1}/{min(limit, len(stale_posts))}] "
                f"Refreshing: {slug} "
                f"(title: {title}, {days_old} days old, "
                f"fast_decay={'yes' if is_fast_decay else 'no'})"
            )

            post_dir = self.output_dir / slug
            post_json = post_dir / "post.json"

            if not post_json.exists():
                msg = f"post.json not found for {slug}"
                print(f"  ⚠️  Skip: {msg}")
                results["skipped"].append(msg)
                continue

            try:
                with open(post_json, "r", encoding="utf-8") as f:
                    post_data = json.load(f)
            except Exception as e:
                msg = f"{slug}: failed to load post.json ({e})"
                print(f"  ❌  Error: {msg}")
                results["errors"].append(msg)
                continue

            original_title = post_data.get("title", "")
            original_content = post_data.get("content", "")
            seo_keywords = post_data.get("seo_keywords", [])

            if not original_content or len(original_content.split()) < 1000:
                msg = f"{slug}: content too short or empty"
                print(f"  ⚠️  Skip: {msg}")
                results["skipped"].append(msg)
                continue

            try:
                refreshed_content = await self._refresh_post_content(
                    original_title=original_title,
                    original_content=original_content,
                    seo_keywords=seo_keywords,
                    days_stale=days_old,
                    is_fast_decay=is_fast_decay,
                )
            except Exception as e:
                msg = f"{slug}: LLM refresh failed ({e})"
                print(f"  ❌  Error: {msg}")
                results["errors"].append(msg)
                continue

            completeness_issues = _check_expansion_completeness(refreshed_content)
            if completeness_issues:
                msg = (
                    f"{slug}: refreshed content looks incomplete/truncated "
                    f"({'; '.join(completeness_issues)}) — keeping original, not saved"
                )
                print(f"  ⚠️  Skip: {msg}")
                results["skipped"].append(msg)
                continue

            refreshed_count = _count_words(refreshed_content)
            original_count = _count_words(original_content)

            if refreshed_count < MIN_ACCEPTABLE_WORDS:
                msg = (
                    f"{slug}: refreshed content too short "
                    f"({refreshed_count} < {MIN_ACCEPTABLE_WORDS} words)"
                )
                print(f"  ⚠️  Skip: {msg}")
                results["skipped"].append(msg)
                continue

            print(
                f"  ✓ LLM refresh complete: "
                f"{original_count} → {refreshed_count} words"
            )

            post_data["content"] = refreshed_content
            post_data["updated_at"] = datetime.now().isoformat()

            try:
                _inject_freshness_footer_inline(post_data)
                print(f"  ✓ Freshness footer updated")
            except Exception as e:
                print(f"  ⚠️  Freshness footer update failed (non-fatal): {e}")

            try:
                with open(post_json, "w", encoding="utf-8") as f:
                    json.dump(post_data, f, indent=2, ensure_ascii=False)
                print(f"  ✓ post.json saved")

                with open(post_dir / "index.md", "w", encoding="utf-8") as f:
                    f.write(f"# {original_title}\n\n{refreshed_content}")
                print(f"  ✓ index.md saved")

                results["refreshed"].append(slug)
                print(f"  ✅  REFRESHED: {slug}")

            except Exception as e:
                msg = f"{slug}: failed to write files ({e})"
                print(f"  ❌  Error: {msg}")
                results["errors"].append(msg)

        return results

    async def _refresh_post_content(
        self,
        original_title: str,
        original_content: str,
        seo_keywords: list,
        days_stale: int,
        is_fast_decay: bool,
    ) -> str:
        keywords_str = ", ".join(seo_keywords[:8])

        decay_context = (
            (
                "This is a FAST-DECAY technical topic (AI, LLM, cloud, Kubernetes, DevOps). "
                "Tool versions, API endpoints, and best practices may have shifted significantly."
            )
            if is_fast_decay
            else (
                "This is a standard-decay topic. Core concepts are stable, but tool versions and "
                "examples should be modernized."
            )
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a technical content expert. Your job is to refresh an existing "
                    "blog post while preserving its SEO value and core message.\n\n"
                    "CONSTRAINTS (ABSOLUTE):\n"
                    "1. Keep the title EXACTLY as provided — do not change it\n"
                    "2. Keep the slug EXACTLY as provided — do not change it\n"
                    "3. Preserve all SEO keywords — they are embedded in the original content\n"
                    "4. Preserve the original article structure (headings, sections)\n"
                    "5. Preserve the article's overall voice and tone. If the existing text "
                    "contains a specific fabricated personal incident presented as fact "
                    "(e.g. 'I spent three days debugging...' attached to an invented "
                    "scenario), rephrase it as a general, typical pattern instead of "
                    "preserving it as a personal claim — do not invent new ones either.\n"
                    "6. Preserve all code examples, but update tool/library versions\n"
                    "7. Do not remove sections — only update facts, versions, and recommendations\n"
                    "8. Do not add new sections (no FAQ, no new deep-dives)\n"
                    "9. Preserve the E-E-A-T footer ('### About this article') — do NOT remove it\n"
                    "10. Current year is 2026 — update all year references and statistics\n\n"
                    "WHAT TO UPDATE:\n"
                    "- Tool versions: 'Python 3.9' → 'Python 3.13', 'Node 18' → 'Node 22 LTS'\n"
                    "- API endpoints: check if deprecated/changed\n"
                    "- Deprecation warnings: flag if library/tool mentioned is EOL\n"
                    "- Performance figures: note if 2024/2023 benchmarks now seem outdated\n"
                    "- Cost comparisons: update SaaS pricing if known to have changed\n"
                    "- Best practices: modernize patterns (e.g., callbacks → async/await)\n"
                    "- Security guidance: update if new vulnerabilities/mitigations exist\n"
                    "- Framework features: if the library added major features, mention them\n"
                    "- Alternative tools: note if landscape changed (new competitors, acquisitions)\n\n"
                    "WHAT NOT TO CHANGE:\n"
                    "- The core point/angle of the article\n"
                    "- The title (word-for-word)\n"
                    "- The slug\n"
                    "- The author persona or voice\n"
                    "- The section headings (only update content within sections)\n"
                    "- Any copyright/attribution statements\n"
                    "- The 'About this article' footer\n\n"
                    "PROCESS:\n"
                    "1. Read the original content carefully\n"
                    "2. Identify outdated version numbers, API endpoints, tool recommendations\n"
                    "3. Update in-place: replace old references with 2026 equivalents\n"
                    "4. If unsure about a fact, add: 'As of 2026, [claim]. (Verify against latest.)'\n"
                    "5. Keep all prose, examples, and structure identical except factual updates\n"
                    "6. Return the COMPLETE refreshed article (all sections, all content)\n"
                    "7. Preserve all markdown formatting, code blocks, tables, and emphasis\n"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"CONTEXT:\n"
                    f"Post age: {days_stale} days old\n"
                    f"Decay type: {decay_context}\n"
                    f"Title (DO NOT CHANGE): {original_title}\n"
                    f"SEO Keywords (preserve in content): {keywords_str}\n\n"
                    f"FULL ORIGINAL CONTENT:\n"
                    f"{original_content}\n\n"
                    f"TASK:\n"
                    f"Refresh this post by updating:\n"
                    f"1. Tool/library/framework versions to their 2026 equivalents\n"
                    f"2. Deprecated APIs or endpoints\n"
                    f"3. Security/best-practice guidance (if applicable)\n"
                    f"4. Cost figures or pricing comparisons\n"
                    f"5. Benchmark numbers (latency, throughput, etc.)\n"
                    f"6. Outdated statistics or market data\n\n"
                    f"Do NOT:\n"
                    f"- Change the title\n"
                    f"- Remove sections\n"
                    f"- Add new sections or FAQ\n"
                    f"- Alter the voice or author anecdotes\n"
                    f"- Remove or modify the 'About this article' footer\n"
                    f"- Change section headings\n"
                    f"- Change code examples unless the syntax is deprecated\n\n"
                    f"Return the COMPLETE refreshed article (every section, every paragraph)."
                ),
            },
        ]

        original_tokens_est = max(1, len(original_content) // 4)
        budget = min(16000, max(6500, original_tokens_est + 3500))
        return await self._call_api_with_fallback(messages, max_tokens=budget)

    @staticmethod
    def _extract_message_content(payload: dict, provider_name: str) -> str:
        try:
            message = payload["choices"][0]["message"]
            content = message.get("content")
        except (KeyError, IndexError, TypeError) as e:
            raise Exception(
                f"{provider_name} returned a malformed response "
                f"(no choices[0].message.content): {e}. Raw keys: "
                f"{list(payload.keys()) if isinstance(payload, dict) else type(payload)}"
            )
        if not content or not str(content).strip():
            reasoning = ""
            try:
                reasoning = message.get("reasoning_content") or ""
            except Exception:
                pass
            if reasoning and str(reasoning).strip():
                return str(reasoning)
            finish_reason = None
            try:
                finish_reason = payload["choices"][0].get("finish_reason")
            except Exception:
                pass
            raise Exception(
                f"{provider_name} returned empty/null message content "
                f"(finish_reason={finish_reason!r}) — likely a reasoning "
                f"model that exhausted max_tokens before emitting visible "
                f"output, or a safety refusal with no content."
            )
        return content

    async def _call_api_with_fallback(
        self, messages: List[Dict], max_tokens: int = 6000
    ) -> str:
        providers = []

        if self.deepseek_key:
            providers.append(("DeepSeek", self._call_deepseek))
        if self.groq_key:
            providers.append(("Groq", self._call_groq))
        if self.gemini_key:
            providers.append(("Gemini", self._call_gemini))
        if self.openrouter_key:
            providers.append(("OpenRouter", self._call_openrouter))
        if self.hf_token:
            providers.append(("Hugging Face", self._call_huggingface))
        if self.nvidia_key:
            providers.append(("NVIDIA NIM", self._call_nvidia))
        if self.mistral_key:
            providers.append(("Mistral", self._call_mistral))
        if self.zai_key:
            providers.append(("Z.AI", self._call_zai))
        providers.append(("LLM7.io", self._call_llm7))

        if not providers:
            raise Exception(
                "No API providers available. Set at least one of: DEEPSEEK_API_KEY, "
                "GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY, HF_TOKEN, "
                "NVIDIA_API_KEY, MISTRAL_API_KEY, ZAI_API_KEY, LLM7_API_KEY."
            )

        _RETRY_DELAYS = [5, 15, 30]
        _MAX_CHAIN_RETRIES = 3

        last_error = None
        for chain_attempt in range(1, _MAX_CHAIN_RETRIES + 1):
            if chain_attempt > 1:
                delay = _RETRY_DELAYS[chain_attempt - 2]
                print(
                    f"All providers failed on attempt {chain_attempt - 1}. "
                    f"Retrying full chain in {delay}s "
                    f"(attempt {chain_attempt}/{_MAX_CHAIN_RETRIES})..."
                )
                await asyncio.sleep(delay)

            for name, caller in providers:
                try:
                    result = await caller(messages, max_tokens)
                    print(
                        f"API: {name} responded successfully "
                        f"(chain attempt {chain_attempt})."
                    )
                    return result
                except Exception as e:
                    last_error = e
                    print(f"{name} error: {e}")
                    if name != providers[-1][0]:
                        print("Falling back to next provider...")

            print(
                f"Full provider chain exhausted on attempt "
                f"{chain_attempt}/{_MAX_CHAIN_RETRIES}."
            )

        raise Exception(
            f"All configured API providers failed after {_MAX_CHAIN_RETRIES} attempts. "
            f"Last error: {last_error}"
        )

    async def _call_deepseek(self, messages: List[Dict], max_tokens: int) -> str:
        if not self.deepseek_key:
            raise EnvironmentError("DEEPSEEK_API_KEY not set")
        RETRYABLE = {503, 429, 500, 502, 504}
        headers = {
            "Authorization": f"Bearer {self.deepseek_key}",
            "Content-Type": "application/json",
        }
        data = {
            "model": _DEEPSEEK_MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "stream": False,
            "thinking": {"type": "disabled"},
        }
        waits = [2, 8]
        for attempt in range(1, 3):
            try:
                async with aiohttp.ClientSession() as s:
                    async with s.post(
                        "https://api.deepseek.com/chat/completions",
                        headers=headers,
                        json=data,
                        timeout=aiohttp.ClientTimeout(total=90),
                    ) as r:
                        if r.status == 200:
                            result = await r.json()
                            if "error" in result:
                                raise Exception(f"DeepSeek error: {result['error']}")
                            return self._extract_message_content(result, "DeepSeek")
                        if r.status in RETRYABLE and attempt < 2:
                            await asyncio.sleep(waits[attempt - 1])
                            continue
                        raise Exception(f"DeepSeek {r.status}: {await r.text()}")
            except aiohttp.ClientConnectionError as e:
                if attempt < 2:
                    await asyncio.sleep(waits[attempt - 1])
                else:
                    raise Exception(f"DeepSeek connection failed: {e}")
            except asyncio.TimeoutError:
                raise Exception("DeepSeek timed out.")
        raise Exception("DeepSeek unavailable.")

    async def _call_groq(self, messages: List[Dict], max_tokens: int) -> str:
        RETRYABLE = {503, 429, 500, 502, 504}
        headers = {
            "Authorization": f"Bearer {self.groq_key}",
            "Content-Type": "application/json",
        }
        data = {
            "model": _GROQ_MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
        }
        waits = [2, 5, 10]
        for attempt in range(1, 3):
            try:
                async with aiohttp.ClientSession() as s:
                    async with s.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers=headers,
                        json=data,
                        timeout=aiohttp.ClientTimeout(total=45),
                    ) as r:
                        if r.status == 200:
                            return self._extract_message_content(await r.json(), "Groq")
                        if r.status in RETRYABLE and attempt < 2:
                            await asyncio.sleep(waits[attempt - 1])
                            continue
                        raise Exception(f"Groq {r.status}: {await r.text()}")
            except aiohttp.ClientConnectionError as e:
                if attempt < 2:
                    await asyncio.sleep(waits[attempt - 1])
                else:
                    raise Exception(f"Groq connection failed: {e}")
            except asyncio.TimeoutError:
                raise Exception("Groq timed out.")
        raise Exception("Groq unavailable.")

    async def _fetch_openrouter_free_models(self, timeout: int = 20) -> List[str]:
        async with aiohttp.ClientSession() as s:
            async with s.get(
                "https://openrouter.ai/api/v1/models",
                headers={"Authorization": f"Bearer {self.openrouter_key}"},
                timeout=aiohttp.ClientTimeout(total=timeout),
            ) as r:
                if r.status != 200:
                    raise Exception(
                        f"OpenRouter models list {r.status}: {await r.text()}"
                    )
                payload = await r.json()

        candidates = []
        today = datetime.now().strftime("%Y-%m-%d")
        for m in payload.get("data", []):
            model_id = m.get("id", "")
            if not model_id.endswith(":free"):
                continue
            pricing = m.get("pricing", {})
            if pricing.get("prompt") != "0" or pricing.get("completion") != "0":
                continue
            if "text" not in (
                m.get("architecture", {}).get("output_modalities", []) or []
            ):
                continue
            if any(
                bad in model_id.lower()
                for bad in _OPENROUTER_FREE_MODEL_EXCLUDE_SUBSTRINGS
            ):
                continue
            expires = m.get("expiration_date")
            if expires and expires < today:
                continue
            max_completion = (m.get("top_provider", {}) or {}).get(
                "max_completion_tokens"
            ) or 0
            if max_completion and max_completion < 4000:
                continue
            candidates.append((model_id, max_completion, expires))

        if not candidates:
            raise Exception("No usable free models in OpenRouter catalog")

        candidates.sort(key=lambda c: (c[2] is not None, -c[1]))
        return [c[0] for c in candidates]

    async def _call_openrouter(self, messages: List[Dict], max_tokens: int) -> str:
        RETRYABLE = {503, 429, 500, 502, 504}
        headers = {
            "Authorization": f"Bearer {self.openrouter_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.config.get("base_url", "https://kubailabs.com"),
            "X-Title": self.config.get("site_name", "Kubai Kevin"),
        }
        waits = [2, 5, 10]
        last_error: Optional[Exception] = None

        try:
            candidate_models = await self._fetch_openrouter_free_models()
        except Exception as e:
            print(
                f"OpenRouter: couldn't fetch live free-model list ({e}); "
                f"falling back to the hardcoded list."
            )
            candidate_models = list(_OPENROUTER_FALLBACK_MODELS)

        for model_id in candidate_models[:3]:
            data = {
                "model": model_id,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.7,
                "provider": {"ignore": ["Venice"], "allow_fallbacks": True},
            }
            for attempt in range(1, 3):
                try:
                    async with aiohttp.ClientSession() as s:
                        async with s.post(
                            "https://openrouter.ai/api/v1/chat/completions",
                            headers=headers,
                            json=data,
                            timeout=aiohttp.ClientTimeout(total=45),
                        ) as r:
                            if r.status == 200:
                                result = await r.json()
                                if "error" in result:
                                    raise Exception(
                                        f"OpenRouter error: {result['error']}"
                                    )
                                return self._extract_message_content(
                                    result, f"OpenRouter ({model_id})"
                                )

                            body = await r.text()

                            if (
                                r.status == 404
                                and "unavailable for free" in body.lower()
                            ):
                                print(
                                    f"OpenRouter: {model_id} is no longer free "
                                    f"({body[:200]}). Trying next free model..."
                                )
                                last_error = Exception(
                                    f"OpenRouter 404 (model retired): {model_id}"
                                )
                                break

                            if r.status in RETRYABLE and attempt < 2:
                                await asyncio.sleep(waits[attempt - 1])
                                continue

                            raise Exception(f"OpenRouter {r.status}: {body}")
                except aiohttp.ClientConnectionError as e:
                    last_error = e
                    if attempt < 2:
                        await asyncio.sleep(waits[attempt - 1])
                        continue
                    print(
                        f"OpenRouter: {model_id} connection failed ({e}). "
                        f"Trying next free model..."
                    )
                    break
                except asyncio.TimeoutError as e:
                    last_error = e
                    print(
                        f"OpenRouter: {model_id} timed out. "
                        f"Trying next free model..."
                    )
                    break
                except Exception as e:
                    last_error = e
                    print(
                        f"OpenRouter: {model_id} failed ({e}). "
                        f"Trying next free model..."
                    )
                    break

        raise Exception(
            f"All OpenRouter free-model candidates failed. Last error: {last_error}"
        )

    async def _call_mistral(self, messages: List[Dict], max_tokens: int) -> str:
        if not self.mistral_key:
            raise EnvironmentError("MISTRAL_API_KEY not set")
        RETRYABLE = {503, 429, 500, 502, 504}
        headers = {
            "Authorization": f"Bearer {self.mistral_key}",
            "Content-Type": "application/json",
        }
        data = {
            "model": _MISTRAL_MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
        }
        waits = [5, 15]
        for attempt in range(1, 3):
            try:
                async with aiohttp.ClientSession() as s:
                    async with s.post(
                        "https://api.mistral.ai/v1/chat/completions",
                        headers=headers,
                        json=data,
                        timeout=aiohttp.ClientTimeout(total=60),
                    ) as r:
                        if r.status == 200:
                            result = await r.json()
                            if "error" in result:
                                raise Exception(f"Mistral error: {result['error']}")
                            return self._extract_message_content(result, "Mistral")
                        if r.status in RETRYABLE and attempt < 2:
                            await asyncio.sleep(waits[attempt - 1])
                            continue
                        raise Exception(f"Mistral {r.status}: {await r.text()}")
            except aiohttp.ClientConnectionError as e:
                if attempt < 2:
                    await asyncio.sleep(waits[attempt - 1])
                else:
                    raise Exception(f"Mistral connection failed: {e}")
            except asyncio.TimeoutError:
                raise Exception("Mistral timed out.")
        raise Exception("Mistral unavailable.")

    async def _call_huggingface(self, messages: List[Dict], max_tokens: int) -> str:
        if not self.hf_token:
            raise EnvironmentError("HF_TOKEN not set")
        RETRYABLE = {503, 429, 500, 502, 504}
        headers = {
            "Authorization": f"Bearer {self.hf_token}",
            "Content-Type": "application/json",
        }
        data = {
            "model": _HF_MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "stream": False,
        }
        waits = [2, 8]
        for attempt in range(1, 3):
            try:
                async with aiohttp.ClientSession() as s:
                    async with s.post(
                        "https://router.huggingface.co/v1/chat/completions",
                        headers=headers,
                        json=data,
                        timeout=aiohttp.ClientTimeout(total=180),
                    ) as r:
                        if r.status == 200:
                            return self._extract_message_content(
                                await r.json(), "Hugging Face"
                            )
                        if r.status in RETRYABLE and attempt < 2:
                            await asyncio.sleep(waits[attempt - 1])
                            continue
                        raise Exception(f"Hugging Face {r.status}: {await r.text()}")
            except aiohttp.ClientConnectionError as e:
                if attempt < 2:
                    await asyncio.sleep(waits[attempt - 1])
                else:
                    raise Exception(f"Hugging Face connection failed: {e}")
            except asyncio.TimeoutError:
                raise Exception("Hugging Face timed out.")
        raise Exception("Hugging Face unavailable.")

    async def _call_zai(self, messages: List[Dict], max_tokens: int) -> str:
        if not self.zai_key:
            raise EnvironmentError("ZAI_API_KEY not set")
        RETRYABLE = {503, 429, 500, 502, 504}
        headers = {
            "Authorization": f"Bearer {self.zai_key}",
            "Content-Type": "application/json",
            "Accept-Language": "en-US,en",
        }
        data = {
            "model": _ZAI_MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "stream": False,
            "thinking": {"type": "disabled"},
        }
        waits = [2, 8]
        for attempt in range(1, 3):
            try:
                async with aiohttp.ClientSession() as s:
                    async with s.post(
                        "https://api.z.ai/api/paas/v4/chat/completions",
                        headers=headers,
                        json=data,
                        timeout=aiohttp.ClientTimeout(total=120),
                    ) as r:
                        if r.status == 200:
                            return self._extract_message_content(await r.json(), "Z.AI")
                        if r.status in RETRYABLE and attempt < 2:
                            await asyncio.sleep(waits[attempt - 1])
                            continue
                        raise Exception(f"Z.AI {r.status}: {await r.text()}")
            except aiohttp.ClientConnectionError as e:
                if attempt < 2:
                    await asyncio.sleep(waits[attempt - 1])
                else:
                    raise Exception(f"Z.AI connection failed: {e}")
            except asyncio.TimeoutError:
                raise Exception("Z.AI timed out.")
        raise Exception("Z.AI unavailable.")

    async def _call_llm7(self, messages: List[Dict], max_tokens: int) -> str:
        key = self.llm7_key or "unused"
        RETRYABLE = {503, 429, 500, 502, 504}
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        data = {
            "model": _LLM7_MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "stream": False,
        }
        waits = [2, 8]
        for attempt in range(1, 3):
            try:
                async with aiohttp.ClientSession() as s:
                    async with s.post(
                        "https://api.llm7.io/v1/chat/completions",
                        headers=headers,
                        json=data,
                        timeout=aiohttp.ClientTimeout(total=120),
                    ) as r:
                        if r.status == 200:
                            result = await r.json()
                            if "error" in result:
                                raise Exception(f"LLM7 error: {result['error']}")
                            return self._extract_message_content(result, "LLM7.io")
                        if r.status in RETRYABLE and attempt < 2:
                            await asyncio.sleep(waits[attempt - 1])
                            continue
                        raise Exception(f"LLM7 {r.status}: {await r.text()}")
            except aiohttp.ClientConnectionError as e:
                if attempt < 2:
                    await asyncio.sleep(waits[attempt - 1])
                else:
                    raise Exception(f"LLM7 connection failed: {e}")
            except asyncio.TimeoutError:
                raise Exception("LLM7 timed out.")
        raise Exception("LLM7 unavailable.")

    async def _call_nvidia(self, messages: List[Dict], max_tokens: int) -> str:
        RETRYABLE = {503, 429, 500, 502, 504}
        headers = {
            "Authorization": f"Bearer {self.nvidia_key}",
            "Content-Type": "application/json",
        }
        data = {
            "model": _NVIDIA_MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "stream": False,
        }
        waits = [2, 5, 10]
        for attempt in range(1, 3):
            try:
                async with aiohttp.ClientSession() as s:
                    async with s.post(
                        "https://integrate.api.nvidia.com/v1/chat/completions",
                        headers=headers,
                        json=data,
                        timeout=aiohttp.ClientTimeout(total=60),
                    ) as r:
                        if r.status == 200:
                            return self._extract_message_content(
                                await r.json(), "NVIDIA NIM"
                            )
                        if r.status in RETRYABLE and attempt < 2:
                            await asyncio.sleep(waits[attempt - 1])
                            continue
                        raise Exception(f"NVIDIA NIM {r.status}: {await r.text()}")
            except aiohttp.ClientConnectionError as e:
                if attempt < 2:
                    await asyncio.sleep(waits[attempt - 1])
                else:
                    raise Exception(f"NVIDIA NIM connection failed: {e}")
            except asyncio.TimeoutError:
                raise Exception("NVIDIA NIM timed out.")
        raise Exception("NVIDIA NIM unavailable.")

    async def _call_gemini(self, messages: List[Dict], max_tokens: int) -> str:
        GEMINI_MODEL = _GEMINI_MODEL
        RETRYABLE = {503, 429, 500, 502, 504}
        try:
            import google.generativeai as genai

            def _sdk_call():
                genai.configure(api_key=self.gemini_key)
                model = genai.GenerativeModel(
                    model_name=GEMINI_MODEL,
                    generation_config=genai.types.GenerationConfig(
                        max_output_tokens=max_tokens, temperature=0.7
                    ),
                )
                parts = [
                    ("SYSTEM: " if m.get("role") == "system" else "USER: ")
                    + m.get("content", "")
                    for m in messages
                ]
                text = model.generate_content(
                    "\n\n".join(parts) + "\n\nASSISTANT:"
                ).text
                if not text or not text.strip():
                    raise Exception(
                        "Gemini returned empty content (likely a safety "
                        "block or max_output_tokens hit before any text)."
                    )
                return text

            return await asyncio.get_event_loop().run_in_executor(None, _sdk_call)
        except ImportError:
            pass

        api_url = (
            f"https://generativelanguage.googleapis.com/v1/models/"
            f"{GEMINI_MODEL}:generateContent?key={self.gemini_key}"
        )
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        user_parts = [m["content"] for m in messages if m.get("role") != "system"]
        first_user = ("\n\n".join(system_parts) + "\n\n" if system_parts else "") + (
            user_parts[0] if user_parts else ""
        )
        contents = [{"role": "user", "parts": [{"text": first_user}]}]
        for extra in user_parts[1:]:
            contents.append({"role": "user", "parts": [{"text": extra}]})
        payload = {
            "contents": contents,
            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.7},
        }
        waits = [2, 5, 10, 20]
        for attempt in range(1, 3):
            try:
                async with aiohttp.ClientSession() as s:
                    async with s.post(
                        api_url, json=payload, timeout=aiohttp.ClientTimeout(total=60)
                    ) as r:
                        if r.status == 200:
                            result = await r.json()
                            try:
                                text = result["candidates"][0]["content"]["parts"][0][
                                    "text"
                                ]
                            except (KeyError, IndexError) as e:
                                raise Exception(f"Gemini parse error: {e}")
                            if not text or not text.strip():
                                raise Exception(
                                    "Gemini REST returned empty text "
                                    f"(finish reason: {result['candidates'][0].get('finishReason')})."
                                )
                            return text
                        if r.status in RETRYABLE and attempt < 2:
                            await asyncio.sleep(waits[attempt - 1])
                            continue
                        raise Exception(f"Gemini {r.status}: {await r.text()}")
            except aiohttp.ClientConnectionError as e:
                if attempt < 2:
                    await asyncio.sleep(waits[attempt - 1])
                else:
                    raise Exception(f"Gemini connection failed: {e}")
            except asyncio.TimeoutError:
                raise Exception("Gemini timed out.")
        raise Exception("Gemini unavailable.")

    async def generate_blog_post(
        self, topic: str, keywords: List[str] = None
    ) -> "BlogPost":
        banned = topic_policy_violation(topic or "")
        if banned:
            raise InsufficientContentError(
                f"Refusing to generate topic {topic!r}: {banned}"
            )

        if not self.api_key:
            print("No API keys configured. Using local template content.")
            return self._generate_fallback_post(topic)

        self.preflight_index.load()

        current_topic = topic
        current_keywords = keywords
        preflight_attempts = 0

        SEP = "─" * 60
        print(f"\n{SEP}")
        print(f"PRE-FLIGHT CHECK for topic: '{current_topic}'")

        while preflight_attempts < _PREFLIGHT_MAX_RETRIES:
            blocked, match_title, pf_score = self.preflight_index.is_duplicate(
                current_topic
            )
            if not blocked:
                print(
                    f"  ✅ Pre-flight OK (best match score {pf_score:.2f} < "
                    f"{_PREFLIGHT_TFIDF_SIMILARITY_THRESHOLD}). Proceeding."
                )
                break

            preflight_attempts += 1
            print(
                f"  ⚠️  Pre-flight BLOCKED (attempt {preflight_attempts}/{_PREFLIGHT_MAX_RETRIES}):\n"
                f"     Score {pf_score:.2f} ≥ {_PREFLIGHT_TFIDF_SIMILARITY_THRESHOLD} "
                f"vs '{match_title}'\n"
                f"     Asking LLM for a distinct topic…"
            )

            if preflight_attempts >= _PREFLIGHT_MAX_RETRIES:
                raise TopicExhaustedError(
                    f"Pre-flight max retries ({_PREFLIGHT_MAX_RETRIES}) reached for "
                    f"'{current_topic}' (last score {pf_score:.2f} vs '{match_title}'). "
                    "Refusing to generate a post we've already flagged as a duplicate. "
                    "Caller should select a different topic from the pool, or skip "
                    "this generation slot for today."
                )

            try:
                current_topic = await self._ask_llm_for_distinct_topic(
                    blocked_topic=current_topic,
                    similar_title=match_title,
                    similarity_score=pf_score,
                )
                current_keywords = None
                print(f"  LLM suggested: '{current_topic}'")
            except Exception as exc:
                raise TopicExhaustedError(
                    f"Pre-flight blocked '{current_topic}' and the LLM topic-rescue "
                    f"call failed ({exc}). Refusing to generate the blocked topic."
                ) from exc

        print(SEP)

        attempted_topics: List[str] = []

        for attempt_num in range(1, MAX_GENERATION_ATTEMPTS + 1):
            attempted_topics.append(current_topic)
            print(f"\n{SEP}")
            print(
                f"Generation attempt {attempt_num}/{MAX_GENERATION_ATTEMPTS} "
                f"— topic: '{current_topic}'"
            )
            print(SEP)

            existing_titles = _load_existing_titles(self.output_dir)

            try:
                if getattr(self, "require_experiment", False):
                    await self._prepare_experiment(current_topic)
                bundle = await self._generate_full_bundle(
                    current_topic, current_keywords, existing_titles
                )
            except Exception as e:
                print(f"Bundle generation failed on attempt {attempt_num}: {e}")
                if attempt_num < MAX_GENERATION_ATTEMPTS:
                    current_topic = self._pick_retry_topic(
                        current_topic, existing_titles, exclude=attempted_topics
                    )
                    current_keywords = None
                    continue
                raise InsufficientContentError(
                    f"All {MAX_GENERATION_ATTEMPTS} generation attempts failed at the "
                    f"bundle stage. Last error: {e}"
                )

            try:
                title = bundle["title"].strip().strip('"')
                _TITLE_FILLER = re.compile(
                    r"^(a\s+|an\s+|the\s+|complete\s+|ultimate\s+|comprehensive\s+|"
                    r"introduction\s+to\s+|guide\s+to\s+|overview\s+of\s+|"
                    r"everything\s+you\s+need\s+to\s+know\s+about\s+)",
                    re.IGNORECASE,
                )
                title = _TITLE_FILLER.sub("", title).strip()

                full_title = title
                title = generate_display_title(full_title, _VALIDATOR_MAX_DISPLAY_TITLE)

                _title_check = validate_title(title, full_title)
                if _title_check["errors"]:
                    print(f"  Title validation errors for '{title}':")
                    for _err in _title_check["errors"]:
                        print(f"    ❌ {_err}")
                if _title_check["warnings"]:
                    for _warn in _title_check["warnings"]:
                        print(f"    ⚠  {_warn}")

                content = bundle["content"].strip()
                meta_description = bundle["meta_description"].strip()
                seo_keywords = [k.strip() for k in bundle["seo_keywords"] if k.strip()]

                if not meta_description:
                    print(
                        "Warning: meta_description empty from API — deriving from content."
                    )
                    meta_description = _derive_description(content, title)

                _weak_openers = (
                    "this post",
                    "in this article",
                    "a guide to",
                    "learn about",
                    "an overview",
                    "this tutorial",
                    "this article",
                    "we will",
                    "you will learn",
                )
                if any(meta_description.lower().startswith(w) for w in _weak_openers):
                    print("Warning: meta_description has weak opener — re-deriving.")
                    meta_description = _derive_description(content, title)

                _META_MAX_LEN = 155
                if len(meta_description) > _META_MAX_LEN:
                    print(
                        f"Warning: meta_description is {len(meta_description)} chars "
                        f"(> {_META_MAX_LEN}) — trimming to fit the SERP snippet length."
                    )
                    meta_description = _truncate_description(
                        meta_description, _META_MAX_LEN
                    )

                if not current_keywords:
                    current_keywords = seo_keywords

                content = _scrub_stale_years(content)
                word_count = _count_words(content)
                print(f"Generated content: {word_count} words")

            except Exception as e:
                print(f"Post-processing error on attempt {attempt_num}: {e}")
                if attempt_num < MAX_GENERATION_ATTEMPTS:
                    current_topic = self._pick_retry_topic(
                        current_topic, existing_titles, exclude=attempted_topics
                    )
                    current_keywords = None
                    continue
                raise InsufficientContentError(
                    f"Post-processing failed on all {MAX_GENERATION_ATTEMPTS} attempts. "
                    f"Last error: {e}"
                )

            _gate = check_before_save(title, content, self.output_dir)
            if _gate:
                print(
                    f"\n❌  Attempt {attempt_num}/{MAX_GENERATION_ATTEMPTS} FAILED: {_gate}."
                )
                if attempt_num < MAX_GENERATION_ATTEMPTS:
                    current_topic = self._pick_retry_topic(
                        current_topic, existing_titles, exclude=attempted_topics
                    )
                    current_keywords = None
                    continue
                raise InsufficientContentError(
                    f"Title/topic gate failed on all attempts: {_gate}. No post saved."
                )

            _title_narrative = _reject_if_narrative_title(title)
            if _title_narrative:
                print(f"\n  ⚠️  {_title_narrative}")
                print(f"  Attempting title-only rewrite (keeping the draft body)...")
                new_title_raw = await self._regenerate_title_only(
                    bad_title=title,
                    content=content,
                    topic=current_topic,
                    existing_titles=existing_titles,
                    reason=_title_narrative,
                )
                if new_title_raw:
                    candidate_title = generate_display_title(
                        new_title_raw.strip().strip('"'),
                        _VALIDATOR_MAX_DISPLAY_TITLE,
                    )
                    if not _reject_if_narrative_title(candidate_title):
                        title = candidate_title
                        full_title = new_title_raw.strip().strip('"')
                        print(f"  ✅ New title : '{title}'")
                    else:
                        print(
                            f"  ⚠️  Title-only rewrite still narrative-shaped "
                            f"('{candidate_title}') — falling back to full regeneration."
                        )
                else:
                    print("  ⚠️  Title-only rewrite failed to produce a result.")

                if _reject_if_narrative_title(title):
                    if attempt_num < MAX_GENERATION_ATTEMPTS:
                        print(
                            f"  Burning generation attempt {attempt_num} — "
                            f"picking a new topic."
                        )
                        current_topic = self._pick_retry_topic(
                            current_topic,
                            existing_titles,
                            exclude=attempted_topics,
                        )
                        current_keywords = None
                        continue
                    raise InsufficientContentError(
                        f"Failed to produce a non-narrative title after "
                        f"{MAX_GENERATION_ATTEMPTS} attempts across topics: "
                        + ", ".join(f"'{t}'" for t in attempted_topics)
                        + ". Every generated title contained a first-person "
                        "claim, a past-tense narrative verb, or an unsourced "
                        "specific-number incident. No post has been saved."
                    )

            if word_count < MIN_WORD_COUNT:
                print(
                    f"Content short ({word_count} words, target ≥ {MIN_WORD_COUNT}). "
                    f"Attempting one expansion pass..."
                )
                try:
                    expanded = await self._expand_content(content, title, current_topic)
                    expanded_count = _count_words(expanded)
                    print(f"After expansion: {expanded_count} words")

                    if expanded_count > word_count:
                        content = _scrub_stale_years(expanded)
                        word_count = _count_words(content)
                    else:
                        print(
                            f"Expansion did not increase word count "
                            f"({word_count} → {expanded_count}). Keeping original."
                        )
                except Exception as e:
                    print(
                        f"Expansion pass failed: {e}. Continuing with original content."
                    )

            if word_count < MIN_ACCEPTABLE_WORDS:
                print(
                    f"\n❌  Attempt {attempt_num}/{MAX_GENERATION_ATTEMPTS} FAILED: "
                    f"content has only {word_count} words "
                    f"(minimum required: {MIN_ACCEPTABLE_WORDS})."
                )
                if attempt_num < MAX_GENERATION_ATTEMPTS:
                    current_topic = self._pick_retry_topic(
                        current_topic, existing_titles, exclude=attempted_topics
                    )
                    current_keywords = None
                    print(f"Switching to new topic: '{current_topic}'")
                    continue
                raise InsufficientContentError(
                    f"Failed to generate adequate content after "
                    f"{MAX_GENERATION_ATTEMPTS} attempts across topics: "
                    + ", ".join(f"'{t}'" for t in attempted_topics)
                    + f". Each attempt produced fewer than {MIN_ACCEPTABLE_WORDS} words. "
                    f"No post has been saved."
                )

            citation_problem = _reject_if_fabricated_citation(content)
            if citation_problem:
                print(
                    f"\n❌  Attempt {attempt_num}/{MAX_GENERATION_ATTEMPTS} FAILED: "
                    f"{citation_problem}."
                )
                if attempt_num < MAX_GENERATION_ATTEMPTS:
                    current_topic = self._pick_retry_topic(
                        current_topic, existing_titles, exclude=attempted_topics
                    )
                    current_keywords = None
                    print(f"Switching to new topic: '{current_topic}'")
                    continue
                raise InsufficientContentError(
                    f"Failed to generate content without fabricated citations after "
                    f"{MAX_GENERATION_ATTEMPTS} attempts. No post has been saved."
                )

            entity_problem = entity_gate.gate(
                content,
                max_unverified=3,
                verify_online=os.getenv("ENTITY_VERIFY_ONLINE", "1") == "1",
            )
            if entity_problem:
                print(
                    f"\n❌  Attempt {attempt_num}/{MAX_GENERATION_ATTEMPTS} FAILED: "
                    f"{entity_problem}."
                )
                if attempt_num < MAX_GENERATION_ATTEMPTS:
                    current_topic = self._pick_retry_topic(
                        current_topic, existing_titles, exclude=attempted_topics
                    )
                    current_keywords = None
                    print(f"Switching to new topic: '{current_topic}'")
                    continue
                raise InsufficientContentError(
                    f"Failed to generate content without unverifiable products/"
                    f"benchmarks after {MAX_GENERATION_ATTEMPTS} attempts. "
                    f"No post has been saved."
                )

            gate_problem = quality_gate.fabrication_problem(
                title, content
            ) or quality_gate.blocked_title_problem(title)
            if gate_problem:
                print(
                    f"\n❌  Attempt {attempt_num}/{MAX_GENERATION_ATTEMPTS} FAILED: "
                    f"{gate_problem}."
                )
                if attempt_num < MAX_GENERATION_ATTEMPTS:
                    current_topic = self._pick_retry_topic(
                        current_topic, existing_titles, exclude=attempted_topics
                    )
                    current_keywords = None
                    print(f"Switching to new topic: '{current_topic}'")
                    continue
                raise InsufficientContentError(
                    f"Failed quality gate after {MAX_GENERATION_ATTEMPTS} attempts: "
                    f"{gate_problem}. No post has been saved."
                )

            anecdote_hits = _flag_fabricated_anecdotes(content)
            repair_tries = 0
            while anecdote_hits and repair_tries < _MAX_REPAIR_ATTEMPTS:
                repair_tries += 1
                print(
                    f"  ⚠️  {len(anecdote_hits)} unverifiable first-person "
                    f"anecdote(s) detected — attempting in-place repair "
                    f"({repair_tries}/{_MAX_REPAIR_ATTEMPTS}):"
                )
                for h in anecdote_hits[:3]:
                    print(f'    - "{h}..."')
                repaired = await self._repair_anecdotes(
                    content, title, current_topic, anecdote_hits
                )
                if repaired is None:
                    break
                content = _scrub_stale_years(repaired)
                word_count = _count_words(content)
                anecdote_hits = _flag_fabricated_anecdotes(content)
            if anecdote_hits:
                print(
                    f"\n❌  Attempt {attempt_num}/{MAX_GENERATION_ATTEMPTS} FAILED: "
                    f"{len(anecdote_hits)} unverifiable first-person anecdote(s) "
                    f"remain after repair attempts:"
                )
                for h in anecdote_hits[:3]:
                    print(f'    - "{h}..."')
                if attempt_num < MAX_GENERATION_ATTEMPTS:
                    current_topic = self._pick_retry_topic(
                        current_topic, existing_titles, exclude=attempted_topics
                    )
                    current_keywords = None
                    print(f"Switching to new topic: '{current_topic}'")
                    continue
                raise InsufficientContentError(
                    f"Failed to generate content without fabricated anecdotes after "
                    f"{MAX_GENERATION_ATTEMPTS} attempts. No post has been saved."
                )

            content_dup_problem = _reject_if_near_duplicate_content(
                content, self.output_dir, exclude_slug=None
            )
            repair_tries = 0
            while content_dup_problem and repair_tries < _MAX_REPAIR_ATTEMPTS:
                repair_tries += 1
                print(
                    f"  ⚠️  {content_dup_problem} — attempting in-place "
                    f"rewrite for distinctiveness ({repair_tries}/"
                    f"{_MAX_REPAIR_ATTEMPTS})..."
                )
                rewritten = await self._repair_near_duplicate(
                    content, title, current_topic, content_dup_problem
                )
                if rewritten is None:
                    break
                content = _scrub_stale_years(rewritten)
                word_count = _count_words(content)
                content_dup_problem = _reject_if_near_duplicate_content(
                    content, self.output_dir, exclude_slug=None
                )
            if content_dup_problem:
                print(
                    f"\n❌  Attempt {attempt_num}/{MAX_GENERATION_ATTEMPTS} FAILED: "
                    f"{content_dup_problem} (still duplicate after repair attempts)."
                )
                if attempt_num < MAX_GENERATION_ATTEMPTS:
                    current_topic = self._pick_retry_topic(
                        current_topic, existing_titles, exclude=attempted_topics
                    )
                    current_keywords = None
                    print(f"Switching to new topic: '{current_topic}'")
                    continue
                raise InsufficientContentError(
                    f"Failed to generate sufficiently distinct content after "
                    f"{MAX_GENERATION_ATTEMPTS} attempts. No post has been saved."
                )

            skeleton_problem = gg.skeleton_clone_problem(content, self.output_dir)
            if skeleton_problem:
                print(
                    f"\n❌  Attempt {attempt_num}/{MAX_GENERATION_ATTEMPTS} FAILED: "
                    f"{skeleton_problem}."
                )
                if attempt_num < MAX_GENERATION_ATTEMPTS:
                    current_topic = self._pick_retry_topic(
                        current_topic, existing_titles, exclude=attempted_topics
                    )
                    current_keywords = None
                    print(f"Switching to new topic: '{current_topic}'")
                    continue
                raise InsufficientContentError(
                    f"Failed to generate a distinct section structure after "
                    f"{MAX_GENERATION_ATTEMPTS} attempts. No post has been saved."
                )

            try:
                gate_is_dup, gate_slug, gate_title, gate_score = (
                    self.content_duplicate_gate.check(
                        title=title, content=content, exclude_slug=""
                    )
                )
            except Exception as e:
                print(
                    f"\n🛑  ContentDuplicateGate raised an error during "
                    f"early check — aborting per its fail-closed contract: {e}"
                )
                raise

            if gate_is_dup:
                print(
                    f"\n❌  Attempt {attempt_num}/{MAX_GENERATION_ATTEMPTS} FAILED: "
                    f"body is {gate_score:.0%} similar to already-published post "
                    f"'{gate_title}' ({gate_slug}), which exceeds the "
                    f"{self.content_duplicate_gate.threshold:.0%} duplicate-content "
                    f"threshold."
                )
                if attempt_num < MAX_GENERATION_ATTEMPTS:
                    current_topic = self._pick_retry_topic(
                        current_topic, existing_titles, exclude=attempted_topics
                    )
                    current_keywords = None
                    print(f"Switching to new topic: '{current_topic}'")
                    continue
                raise InsufficientContentError(
                    f"Failed to generate sufficiently distinct content after "
                    f"{MAX_GENERATION_ATTEMPTS} attempts (full-corpus duplicate "
                    f"gate). No post has been saved."
                )

            print(
                f"\n✅  Attempt {attempt_num}: content adequate "
                f"({word_count} words ≥ {MIN_ACCEPTABLE_WORDS})."
            )

            existing_titles_now = _load_existing_titles(self.output_dir)
            is_dup, dup_match, dup_score = _is_duplicate_title(
                title, existing_titles_now, threshold=DUPLICATE_TITLE_THRESHOLD
            )
            if is_dup:
                print(
                    f"WARNING: Generated title is a duplicate of an existing post.\n"
                    f"  Generated : '{title}'\n"
                    f"  Existing  : '{dup_match}'\n"
                    f"  Similarity: {dup_score:.0%}\n"
                    f"  Requesting a new title from the LLM..."
                )
                regenerated = await self._regenerate_title(
                    title=title,
                    content=content,
                    topic=current_topic,
                    existing_titles=existing_titles_now,
                )
                full_title = regenerated.strip().strip('"')
                title = generate_display_title(full_title, _VALIDATOR_MAX_DISPLAY_TITLE)
                _title_check = validate_title(title, full_title)
                if _title_check["errors"] or _title_check["warnings"]:
                    for _err in _title_check["errors"]:
                        print(f"    ❌ {_err}")
                    for _warn in _title_check["warnings"]:
                        print(f"    ⚠  {_warn}")
                print(f"  New title : '{title}'")

            meta_problem = _reject_if_generic_meta_description(meta_description)
            if meta_problem:
                print(
                    f"  ⚠  meta_description problem: {meta_problem} — regenerating it"
                )
                meta_description = _derive_description(content, title)
                meta_description = (
                    _truncate_description(meta_description)
                    if "_truncate_description" in dir()
                    else meta_description
                )
                meta_problem = _reject_if_generic_meta_description(meta_description)
                if meta_problem:
                    raise InsufficientContentError(
                        f"meta_description still failing after regeneration: {meta_problem}. "
                        f"No post has been saved."
                    )

            slug = self._create_slug(title)

            post = BlogPost(
                title=title.strip(),
                content=content,
                slug=slug,
                tags=seo_keywords[:5],
                meta_description=meta_description,
                featured_image=f"/static/images/{slug}.jpg",
                created_at=datetime.now().isoformat(),
                updated_at=datetime.now().isoformat(),
                seo_keywords=seo_keywords,
                affiliate_links=[],
                monetization_data={},
            )

            post.affiliate_links = []
            post.monetization_data = self.monetization.generate_ad_slots(post.content)

            faq_schema = extract_and_build_faq_schema(
                post.content,
                self.config.get("base_url", "https://kubailabs.com"),
                post.slug,
            )
            if faq_schema:
                post.monetization_data["faq_schema"] = faq_schema
                print("  ✅ FAQ schema extracted and attached to post.")

            post.full_title = full_title

            print("Deriving hashtags from title + keywords (tiered system)...")
            hashtags = _derive_hashtags_from_keywords(
                seo_keywords, topic=current_topic, title=title, max_hashtags=5
            )
            print(f"Hashtags selected: {', '.join(hashtags)}")

            # Site taxonomy is derived from a controlled vocabulary (taxonomy.py),
            # NOT from tweet hashtags: hashtag leakage produced incoherent public
            # /tag/ archives ("Rag" on a logging post, "UvVsPoetry", "SeniorTitle").
            # Hashtags stay in post.twitter_hashtags only. seo_keywords keeps the
            # LLM's readable phrases instead of CamelCase hashtag fragments.
            post.tags = derive_site_tags(
                title=full_title, keywords=seo_keywords, content=content
            )
            post.seo_keywords = [
                k.strip() for k in seo_keywords if isinstance(k, str) and k.strip()
            ][:8]
            post.twitter_hashtags = " ".join(
                f"#{h.replace(' ', '').replace('-', '')}" for h in hashtags
            )

            post.tweet_hook_style = bundle.get("_hook_style", "")

            bundle_tweet = bundle.get("tweet_text", "").strip()
            if bundle_tweet:
                post_url = (
                    f"{self.config.get('base_url', 'https://kubailabs.com')}"
                    f"/{post.slug}/"
                )

                TCO_LEN = 23
                URL_SEP = 2
                TAG_SEP = 2
                BAIT_SEP = 2
                MAX_TAGS_CHARS = 60
                TWITTER_LIMIT = 280

                from visibility_automator import _get_hashtags_for_post

                hashtag_str = _get_hashtags_for_post(post, max_tags=4)

                if len(hashtag_str) > MAX_TAGS_CHARS:
                    parts = hashtag_str.split()
                    hashtag_str = ""
                    for tag in parts:
                        if len(hashtag_str) + len(tag) + 1 <= MAX_TAGS_CHARS:
                            hashtag_str = (hashtag_str + " " + tag).strip()
                        else:
                            break

                _BAIT_POOL = [
                    "What broke first when you tried this?",
                    "Done this differently? Tell me what worked.",
                    "Which part took you the longest to get right?",
                    "Where do you think most teams still get this wrong?",
                    "What would you add to this?",
                    "Hot take: most people skip the measurement step. Agree?",
                    "What's the tool you wished you'd found earlier?",
                    "Anyone hit a different failure mode? Reply below.",
                ]
                bait_idx = int(hashlib.md5(post.slug.encode()).hexdigest(), 16) % len(
                    _BAIT_POOL
                )
                reply_bait = _BAIT_POOL[bait_idx]

                fixed_cost = URL_SEP + TCO_LEN
                tags_cost = (TAG_SEP + len(hashtag_str)) if hashtag_str else 0
                bait_cost = (BAIT_SEP + len(reply_bait)) if reply_bait else 0
                body_budget = TWITTER_LIMIT - fixed_cost - tags_cost - bait_cost

                if len(bundle_tweet) > body_budget:
                    bundle_tweet = _trim_to_budget(bundle_tweet, body_budget)
                    print(
                        f"Note: tweet body trimmed to {len(bundle_tweet)} chars "
                        f"(budget was {body_budget})."
                    )

                effective = len(bundle_tweet) + fixed_cost + tags_cost + bait_cost
                if effective > TWITTER_LIMIT:
                    bait_cost = 0
                    reply_bait = ""
                    effective = len(bundle_tweet) + fixed_cost + tags_cost
                    print("Note: reply-bait dropped to fit within 280.")

                if effective > TWITTER_LIMIT:
                    tags_cost = 0
                    hashtag_str = ""
                    effective = len(bundle_tweet) + fixed_cost
                    print("Note: hashtags dropped — body + URL fills budget.")

                parts = [bundle_tweet, post_url]
                if hashtag_str:
                    parts.append(hashtag_str)
                if reply_bait:
                    parts.append(reply_bait)
                post.prewritten_tweet = "\n\n".join(parts)

                print(
                    f"Bundle tweet assembled: {len(post.prewritten_tweet)} raw chars "
                    f"(effective ~{len(bundle_tweet) + fixed_cost + tags_cost + bait_cost} after t.co)\n"
                    f"  Body    : {len(bundle_tweet)} chars (budget {body_budget})\n"
                    f"  Hashtags: {hashtag_str or '(none)'}\n"
                    f"  Bait    : {reply_bait if reply_bait else '(dropped)'}"
                )
            else:
                post.prewritten_tweet = ""
                print("Note: no tweet_text in bundle — template fallback will be used.")

            return post

        raise InsufficientContentError(
            f"Exhausted {MAX_GENERATION_ATTEMPTS} generation attempts without "
            f"producing adequate content. No post has been saved."
        )

    async def expand_topics(
        self, n: int = 40, config_path: str = "config.yaml"
    ) -> List[str]:
        """Ask the LLM for fresh topics, keep only those passing every gate
        (claim-style, blocklist, policy, duplicate vs. existing posts + current topics),
        and append them to config.yaml content_topics. Lets the pipeline scale to
        thousands of posts without recycling topics."""
        existing = _load_existing_titles(self.output_dir)
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        current = cfg.get("content_topics", [])
        sample = random.sample(existing, min(40, len(existing))) if existing else []
        messages = [
            {
                "role": "system",
                "content": (
                    "You are the editor of a software-engineering blog. Output ONLY a JSON array of strings."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Propose {n} NEW blog topics for backend, payments/fintech, cloud, security and AI-engineering "
                    "readers (no career, salary, hiring, pricing or business advice). Rules: each topic is a neutral subject or reader question (6-14 words) that can carry "
                    "2000 words of evergreen, documentation-grounded content; NO first-person wording (we/our/I/my); "
                    "NO numeric outcome claims (percent, dollars, 'cut X by'); NO incidents or war stories; NO invented "
                    "product names; spread across different technologies. Must differ from these existing titles:\n- "
                    + "\n- ".join(sample)
                    + "\n\nReturn ONLY the JSON array."
                ),
            },
        ]
        # Scale the output budget with N (about 45 tokens per topic), capped at a
        # size every provider in the fallback chain accepts.
        raw = await self._call_api_with_fallback(
            messages, max_tokens=min(4096, 400 + n * 45)
        )
        proposed = _parse_topic_array(raw)
        if not proposed:
            print(
                "expand_topics: could not read any topics from the model reply. "
                f"First 200 chars: {raw[:200]!r}"
            )

        # Same TF-IDF pre-flight index and thresholds the topic picker uses
        # (pick_next_topic), so an accepted topic is not skipped there later.
        preflight = PreFlightIndex(docs_dir=Path(self.output_dir))
        preflight.load()

        existing_posts = list(existing)
        kept: List[str] = []
        rejected: List[Tuple[str, str, str, float]] = []  # topic, reason, match, score
        for t in proposed:
            t = str(t).strip().strip('"')
            if not t:
                continue

            # 1) content gates: first-person / numeric claims / narrative /
            #    deleted-post blocklist / income-bait (same as filter_safe_topics)
            why = (
                quality_gate.topic_problem(t)
                or topic_policy_violation(t)
                or (
                    "failed filter_safe_topics" if not filter_safe_topics([t]) else None
                )
            )
            if why:
                rejected.append((t, f"gate: {why}", "", 0.0))
                continue

            # 2) word-overlap (Jaccard) vs existing post titles - picker's first check
            dup, match, score = _is_duplicate_title(
                t, existing_posts, threshold=DUPLICATE_TITLE_THRESHOLD
            )
            if dup:
                rejected.append(
                    (t, "similar to an existing post (Jaccard)", match, score)
                )
                continue

            # 3) word-overlap vs topics already in config.yaml or accepted this run
            dup, match, score = _is_duplicate_title(
                t, list(current) + kept, threshold=DUPLICATE_TITLE_THRESHOLD
            )
            if dup:
                rejected.append(
                    (
                        t,
                        "similar to a config topic / earlier proposal (Jaccard)",
                        match,
                        score,
                    )
                )
                continue

            # 4) TF-IDF cosine vs posts + blocked posts - picker's second check
            blocked, match, score = preflight.is_duplicate(t)
            if blocked:
                rejected.append(
                    (t, "similar to an existing post (TF-IDF)", match, score)
                )
                continue

            kept.append(t)

        if rejected:
            print(f"expand_topics: rejected {len(rejected)} proposed topic(s):")
            for t, reason, match, score in rejected:
                line = f"  - {t!r}\n      {reason}"
                if match:
                    line += f" | {score:.0%} vs {match!r}"
                print(line)
        if kept:
            cfg["content_topics"] = _format_topics(current + kept)
            _write_config(cfg, config_path)
            # Also record them in this script's NEW_TOPICS seed block so that
            # 'python blog_system.py init' restores them into config.yaml.
            try:
                added = persist_topics_to_script(kept)
                print(
                    f"expand_topics: saved {added} topic(s) into blog_system.py "
                    "NEW_TOPICS (init will keep them in config.yaml)."
                )
            except Exception as e:
                print(
                    f"expand_topics: WARNING - config.yaml updated, but "
                    f"blog_system.py was not ({e})."
                )
        print(
            f"expand_topics: {len(proposed)} proposed, {len(kept)} accepted, "
            f"{len(cfg.get('content_topics', []))} total topics."
        )
        return kept

    async def _ask_llm_for_distinct_topic(
        self,
        blocked_topic: str,
        similar_title: str,
        similarity_score: float,
    ) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a technical blog editor. Your only job right now is to "
                    "propose a single, distinct blog topic. Respond with ONLY the topic "
                    "— no quotes, no explanation, no JSON, no markdown."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"The topic '{blocked_topic}' is too similar to an existing post "
                    f"titled '{similar_title}' (similarity score: {similarity_score:.0%}).\n\n"
                    "Propose ONE new blog topic that:\n"
                    "- Covers a meaningfully different angle, sub-topic, or technology\n"
                    "- Is within the same broad domain (software engineering / developer tools / "
                    "AI / backend / career)\n"
                    "- Is specific enough to generate 2000+ words of original content\n"
                    "- Does NOT repeat the existing post's core subject\n\n"
                    "Respond with ONLY the topic text."
                ),
            },
        ]
        raw = await self._call_api_with_fallback(messages, max_tokens=80)
        new_topic = raw.strip().strip('"').strip("'").strip()
        _why = quality_gate.topic_problem(new_topic) if new_topic else "empty topic"
        if _why:
            raise ValueError(f"LLM proposed unusable topic '{new_topic}': {_why}")
        return new_topic

    async def _prepare_experiment(self, topic: str) -> None:
        """Experiment first, article second: write + run + validate the topic's
        simulation, then ground the article prompt in its real output. Raises so
        generate_blog_post moves on to another topic when it can't be measured."""
        self.pending_experiment = None
        self.experiment_context = ""
        if not xp.topic_is_measurable(topic):
            raise ValueError(f"topic has no measurable mechanism for an experiment: '{topic}'")
        exp_root = xp.experiments_dir(Path(__file__).resolve().parent)
        if exp_root is None:
            raise ValueError("kubailabs-experiments checkout not found")
        cache = self.__dict__.setdefault("_experiment_cache", {})
        if topic not in cache:
            print(f"  🧪 Writing and running an experiment for '{topic}'…")
            cache[topic] = await xp.generate(self, topic, exp_root)
        code, output, errors = cache[topic]
        if not code:
            raise ValueError("no experiment passed validation: " + "; ".join(errors)[:300])
        print("  ✅ Experiment passed: " + output.splitlines()[0])
        self.pending_experiment = (code, output)
        self.experiment_context = xp.article_context(output)

    async def _generate_full_bundle(
        self,
        topic: str,
        keywords: List[str],
        existing_titles: List[str],
    ) -> dict:
        format_name, headings, format_note = _pick_structure(topic)
        author_note = _build_humanization_note(topic)
        recent_hook_styles = _load_recent_hook_styles(self.output_dir)
        hook_example = _pick_tweet_hook_example(topic, recent_styles=recent_hook_styles)

        resolved_headings = [h.replace("{topic}", topic) for h in headings]
        heading_block = gg.section_role_block(format_name, topic)

        keyword_text = (
            f"\nKeywords to incorporate naturally: {', '.join(keywords)}"
            if keywords
            else ""
        )
        existing_hint = (
            " Avoid titles similar to: "
            + ", ".join(f'"{t}"' for t in existing_titles[:8])
            if existing_titles
            else ""
        )

        title_guidance = {
            "deep_dive": "Title: MAX 50 chars. Lead with the insight, not the topic. E.g. 'Postgres indexes: the setting nobody checks'.",
            "tutorial": "Title: MAX 50 chars. Name the outcome + tool only. E.g. 'FastAPI rate limiting in 20 lines'.",
            "opinion": "Title: MAX 50 chars. State the contrarian take directly. E.g. 'Microservices slowed us down'.",
            "comparison": "Title: MAX 50 chars. Name both options + the verdict angle. E.g. 'Redis vs Memcached: the benchmark that matters'.",
            "case_study": "Title: MAX 50 chars. Name the mechanism, not a fake percentage. E.g. 'One btree index removed the seq scan'.",
            "explainer": "Title: MAX 50 chars. Name the confusion being resolved. E.g. 'Async Python: when it helps, when it hurts'.",
            "listicle": "Title: MAX 50 chars. Number + specific promise. E.g. '7 TypeScript traps that show up in reviews'.",
            "troubleshooting": "Title: MAX 50 chars. Use the exact error symptom. E.g. 'Node.js memory leak: how to find it in 10 min'.",
        }.get(format_name, "Title: MAX 50 chars. Specific, benefit-driven, no filler.")

        year_guidance = (
            "YEAR POLICY: The current year is 2026. Tool versions and 'as of' "
            "references may say 2026. Do NOT invent salary figures, adoption "
            "rates, or 'a 2026 study by <Vendor> found X%'. If you do not have "
            "a real URL for a statistic, describe the mechanism instead of "
            "a number. Historical sources must be labelled historical and "
            "must include a real URL. Never write side-gig, passive-income, "
            "or '$Nk/mo' claims."
        )

        system_content = _build_system_prompt(
            author_note=author_note,
            format_name=format_name,
            format_note=format_note,
            year_guidance=year_guidance,
        )

        hook_style = hook_example["style"]
        hook_example_text = hook_example["example"]

        messages = [
            {
                "role": "system",
                "content": system_content,
            },
            {
                "role": "user",
                "content": f"""\
Write a 2500-word {format_name} blog post about: "{topic}"{keyword_text}

{title_guidance}{existing_hint}{getattr(self, "experiment_context", "")}

CONTENT QUALITY BAR — A POST THAT BREAKS ANY OF THESE IS DISCARDED:
1. 2000+ words of substantive, non-repetitive content. Every section must teach
   something a reader cannot get from the first page of the official docs.
2. GROUNDING. You cannot browse or measure anything. State only facts you are
   certain are true of real, widely documented tools and standards. Name a tool
   or version only if you are sure it exists; otherwise describe the category.
   NEVER invent products, benchmark tables, customer counts, survey results or
   percentages attributed to anyone.
3. NUMBERS are optional. Use a number only if it is (a) a documented default or
   limit, (b) arithmetic you show step by step from stated assumptions
   ("assume 10k requests/s..."), or (c) explicitly labelled illustrative. Never
   present a figure as something that was measured.
4. NO FIRST-HAND CLAIMS. No "I", "we", "our team", "in production at my company",
   "a client of mine". Use impersonal framing: "teams commonly...", "a typical
   failure mode is...". Opinions are fine when argued from documented behavior.
5. ORIGINAL VALUE: include at least one of — a decision framework, a worked
   example with shown reasoning, a checklist, a failure-mode analysis, or a
   minimal runnable code sample. Code must be correct and self-contained.
6. A clear point of view where the topic warrants one — but never "it depends"
   as the whole answer.
7. FORBIDDEN phrases: "In today's fast-paced world", "dive into", "delve into",
   "leverage", "game-changer", "it's important to note", "needless to say",
   "In conclusion", "comprehensive guide", "this article will", "we will explore".
8. End with ONE specific action the reader can take in the next 30 minutes.
9. TITLE describes a topic or claim, NOT an incident or a result. Forbidden:
   "How we...", "I actually used...", "Saved $3k/month", "Cut costs 68%",
   "Survived 12,000 agents".

TITLE FORMAT — do NOT default to a "Cut/Reduce/Improve X% with Y" pattern. That
is one of at least five acceptable shapes below; if the last few posts on this
site already leaned on percentage-cut titles, deliberately pick a DIFFERENT
shape this time. A homepage full of identically-shaped titles reads as
mass-produced to both readers and search-quality systems — treat titles like
you would headlines in a real publication, where two adjacent pieces almost
never share the same construction.

Acceptable title shapes (pick whichever fits the content, not whichever is
easiest):
  - Direct claim, no number:      "Redis caching: what breaks first"
  - Named trap/mistake:            "TypeScript strict mode traps"
  - Question the reader is asking: "Why does my p99 spike after deploy?"
  - Blunt verdict/recommendation:  "Stop using cron for retries"
  - Mechanism-first (no outcome claim): "Why one missing depends_on breaks
    startup order", "Where AWS costs actually come from"

TWEET HOOK FORMAT — do NOT default to a "Most teams burn $X on Y" cost/waste
opener every time. That is one of at least eight acceptable hook shapes;
this post should use the "{hook_style}" shape. If the last few posts on
this site already used a cost/waste or "Most teams..." opener, that pattern
is now over-used — pick a genuinely different sentence structure and a
different first word than recent posts. A homepage where every tweet opens
"Most teams..." reads as templated to readers, same as repeated titles.

Respond with ONLY a JSON object in this exact shape:
{{{{
  "title": "<punchy title: MAX 50 chars. No filler words (Complete/Ultimate/Guide to/Introduction to). Pick ONE of the title shapes above — do not default to the percentage-cut shape. MUST NOT be a past-tense incident report ('I did X', 'Added Y', 'Saved $Z'). Bad: 'A Complete Guide to Redis Caching', 'Cloud agents burned $18k'>",
  "content": "<full markdown article — no title heading at top>",
  "meta_description": "<under 155 chars. Must include: (1) the primary keyword, (2) an implied reader benefit, and (3) EITHER a specific number/outcome OR a specific named risk/mistake — do not make every post's meta description lead with a percentage; vary it the same way the title shape varies. Never start with 'This post', 'In this article', 'A guide to', 'Learn about', 'We will', or 'You will learn'. Good: 'Cut API response time 60% with Redis caching — connection pooling, eviction policies, and the cache stampede mistake most teams make.' Bad: 'A guide to Redis caching for developers.'>",
  "tweet_text": "<X/Twitter hook body — STRICT MAX 180 chars. NO url, NO hashtags (added automatically). Third-person voice only (they/teams/most developers). Complete sentences, no trailing ellipsis. End with an action cue like 'Full breakdown 👇' or 'Here is why 👇'. Use the '{hook_style}' shape shown below for STYLE and STRUCTURE ONLY — write your own sentences about THIS post's actual content, do not reuse or lightly reword the example's wording, numbers, or topic. Example of the '{hook_style}' shape: '{hook_example_text}'. Bad: 'I burned $8k...' (first person), 'Teams overspend on AI... realize...' (truncated), or copying the example's specific numbers/claims into an unrelated post.>",
  "seo_keywords": ["kw1","kw2","kw3","kw4","kw5","kw6","kw7","kw8"]
}}}}

SECTION ROLES (write your own topic-specific heading for each; an identical
skeleton across posts is rejected as mass-produced):
{heading_block}

Hard requirements for "content":
- Minimum 2000 words; each section substantive (no padding to hit a count)
- Code examples with language tags ONLY where code clarifies the point; at least
  one runnable, correct example for tutorial/troubleshooting posts
- Numbers only under the NUMBERS rule above; no invented benchmarks
- A markdown table only for a genuine side-by-side comparison
- A "## Frequently Asked Questions" section ONLY if there are real follow-up
  questions (3-4, phrased as real search queries, 3-5 sentence answers)
- Do NOT include the title as a # heading at the top
- OPENING: end the introduction with one concrete sentence naming the real
  problem this post solves. Do NOT invent a personal incident.
- Closing line of the last section: one specific action for the next 30 minutes —
  name the exact file, command, or metric to check first.

Requirements for "seo_keywords": 8 items — 2 short-tail (1-2 words), 4 long-tail (3-5 words),
2 question-based (starting with "how", "why", "what", or "when").

Return ONLY the JSON object.""",
            },
        ]

        raw = await self._call_api_with_fallback(messages, max_tokens=6500)
        raw = raw.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw.strip())

        data = self._parse_bundle_json(raw)

        for key in ("title", "content"):
            if key not in data:
                raise ValueError(f"Bundle response missing required key: '{key}'")

        if not data.get("meta_description", "").strip():
            print(
                "Note: meta_description missing from API response — deriving from content."
            )
            data["meta_description"] = _derive_description(
                data.get("content", ""), data.get("title", topic)
            )
        elif len(data["meta_description"].strip()) > 155:
            print("Note: meta_description too long from API response — trimming.")
            data["meta_description"] = _truncate_description(
                data["meta_description"].strip(), 155
            )

        if not data.get("seo_keywords"):
            print("Note: seo_keywords missing — extracting from title/topic.")
            data["seo_keywords"] = [
                topic.lower(),
                f"{topic.lower()} tutorial",
                f"{topic.lower()} guide",
                f"how to use {topic.lower()}",
                f"{topic.lower()} best practices",
                f"{topic.lower()} examples",
                f"what is {topic.lower()}",
                f"{topic.lower()} vs alternatives",
            ]

        if not data.get("tweet_text", "").strip():
            print(
                "Note: tweet_text missing from bundle — template fallback will be used."
            )

        data["_format"] = format_name
        data["_hook_style"] = hook_style
        return data

    async def _regenerate_title(
        self,
        title: str,
        content: str,
        topic: str,
        existing_titles: List[str],
    ) -> str:
        existing_hint = "\n".join(f'- "{t}"' for t in existing_titles[:20])
        excerpt = " ".join(content.split()[:300])

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a technical blog editor. Your only job right now is to "
                    "produce a single replacement title for a blog post. "
                    "Respond with ONLY the title — no quotes, no explanation, no JSON."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"The title '{title}' is too similar to an existing post.\n\n"
                    f"Existing titles to avoid:\n{existing_hint}\n\n"
                    f"Article topic: {topic}\n"
                    f"Article excerpt (first 300 words): {excerpt}\n\n"
                    "Write ONE new title that:\n"
                    "- Is under 55 characters\n"
                    "- Covers the same subject from a different angle\n"
                    "- Is meaningfully distinct from every title in the list above\n"
                    "- Uses no filler words (Complete, Ultimate, Guide to, Introduction to)\n"
                    "- Starts with a verb, number, or sharp noun\n\n"
                    "Respond with ONLY the title text."
                ),
            },
        ]
        try:
            raw = await self._call_api_with_fallback(messages, max_tokens=60)
            new_title = raw.strip().strip('"').strip("'")
            is_still_dup, match, score = _is_duplicate_title(
                new_title, existing_titles, threshold=DUPLICATE_TITLE_THRESHOLD
            )
            if is_still_dup:
                print(
                    f"  Regenerated title '{new_title}' is still similar to '{match}' "
                    f"({score:.0%}). Keeping regenerated version anyway "
                    f"(manual review recommended)."
                )
            return new_title if new_title else title
        except Exception as e:
            print(f"  Title regeneration failed ({e}). Keeping original title.")
            return title

    async def _regenerate_title_only(
        self,
        bad_title: str,
        content: str,
        topic: str,
        existing_titles: List[str],
        reason: str,
    ) -> Optional[str]:
        excerpt = " ".join(content.split()[:400])
        existing_hint = "\n".join(f'- "{t}"' for t in existing_titles[:15])

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a technical blog editor. You produce ONE replacement "
                    "title for a given article. Respond with ONLY the title — no "
                    "quotes, no explanation."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"The current title is unusable: {reason}.\n\n"
                    f"Current title: {bad_title!r}\n"
                    f"Article topic: {topic}\n"
                    f"Article excerpt (first 400 words): {excerpt}\n\n"
                    f"Recent titles to avoid duplicating:\n{existing_hint}\n\n"
                    "Write ONE title that:\n"
                    "- Is under 55 characters\n"
                    "- Describes the TOPIC or a CLAIM — not a personal incident\n"
                    "- Contains NO first-person pronoun (I / we / my / our)\n"
                    "- Does NOT start with a past-tense action verb "
                    "(Added, Saved, Cut, Burned, Survived, Killed, Replaced, "
                    "Dumped, Launched, Grew, Trimmed, Dropped, etc.)\n"
                    "- Does NOT lead with a specific cost, timespan, or "
                    "percentage claim presented as a personal result\n"
                    "- Uses no filler words (Complete, Ultimate, Guide to)\n\n"
                    "Acceptable shapes: 'Redis caching: what breaks first', "
                    "'TypeScript strict mode traps', 'Why does my p99 spike "
                    "after deploy?', 'Stop using cron for retries'.\n\n"
                    "Respond with ONLY the title text."
                ),
            },
        ]
        try:
            raw = await self._call_api_with_fallback(messages, max_tokens=60)
            return raw.strip().strip('"').strip("'")
        except Exception as e:
            print(f"  ⚠️  Title-only regeneration call failed ({e}).")
            return None

    def _parse_bundle_json(self, raw: str) -> dict:

        def _sanitize(s):
            result, in_str, esc = [], False, False
            for ch in s:
                if esc:
                    result.append(ch)
                    esc = False
                    continue
                if ch == "\\":
                    result.append(ch)
                    esc = True
                    continue
                if ch == '"':
                    in_str = not in_str
                    result.append(ch)
                    continue
                if in_str:
                    if ch == "\n":
                        result.append("\\n")
                    elif ch == "\r":
                        result.append("\\r")
                    elif ch == "\t":
                        result.append("\\t")
                    elif ord(ch) < 0x20:
                        result.append(f"\\u{ord(ch):04x}")
                    else:
                        result.append(ch)
                else:
                    result.append(ch)
            return "".join(result)

        def _repair(text):
            text = text.rstrip()
            try:
                json.loads(text)
                return text
            except json.JSONDecodeError:
                pass
            in_str, esc, depth = False, False, 0
            for ch in text:
                if esc:
                    esc = False
                    continue
                if ch == "\\" and in_str:
                    esc = True
                    continue
                if ch == '"':
                    in_str = not in_str
                    continue
                if not in_str:
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
            rep = text
            if in_str:
                rep += '"'
            for _ in range(max(0, rep.count("[") - rep.count("]"))):
                rep += "]"
            for _ in range(max(0, rep.count("{") - rep.count("}"))):
                rep += "}"
            return rep

        def _fix_unquoted_content(text: str) -> str:
            unquoted_pattern = re.compile(
                r'("content"\s*:\s*)([^"\s\{][^}]*?)(\s*,\s*"(?:meta_description|tweet_text|seo_keywords)"|\s*\})',
                re.DOTALL,
            )
            m = unquoted_pattern.search(text)
            if not m:
                return text
            prefix = m.group(1)
            content = m.group(2)
            suffix = m.group(3)
            content = content.replace("\\n", "\n")
            encoded = json.dumps(content)
            return text[: m.start()] + prefix + encoded + suffix + text[m.end() :]

        def _partial(text):
            data = {}
            m = re.search(r'"title"\s*:\s*"(.*?)(?:"\s*,|\"\s*\})', text, re.DOTALL)
            if m:
                data["title"] = m.group(1).replace('\\"', '"').strip()

            m = re.search(
                r'"content"\s*:\s*"(.*?)(?:"\s*,\s*"(?:meta_description|seo_keywords|tweet_text)|"\s*\})',
                text,
                re.DOTALL,
            )
            if not m:
                m = re.search(r'"content"\s*:\s*"(.*)', text, re.DOTALL)
            if m:
                data["content"] = (
                    m.group(1)
                    .replace("\\n", "\n")
                    .replace('\\"', '"')
                    .replace("\\t", "\t")
                )
            else:
                m2 = re.search(
                    r'"content"\s*:\s*([^"\{][^}]*?)(?=,\s*"(?:meta_description|tweet_text|seo_keywords)"|\s*\})',
                    text,
                    re.DOTALL,
                )
                if m2:
                    data["content"] = m2.group(1).strip().rstrip(",").strip()

            m = re.search(
                r'"meta_description"\s*:\s*"(.*?)(?:"\s*,\s*"|\"\s*\})', text, re.DOTALL
            )
            if m:
                data["meta_description"] = m.group(1).replace("\\n", " ").strip()

            m = re.search(
                r'"tweet_text"\s*:\s*"(.*?)(?:"\s*,\s*"|\"\s*\})', text, re.DOTALL
            )
            if m:
                data["tweet_text"] = (
                    m.group(1).replace("\\n", "\n").replace('\\"', '"').strip()
                )

            m = re.search(r'"seo_keywords"\s*:\s*\[(.*?)\]', text, re.DOTALL)
            if m:
                data["seo_keywords"] = [
                    k.strip().strip('"')
                    for k in m.group(1).split(",")
                    if k.strip().strip('"')
                ]
            return data

        for attempt in [
            lambda t: json.loads(t),
            lambda t: json.loads(_sanitize(t)),
            lambda t: json.loads(_sanitize(_fix_unquoted_content(t))),
            lambda t: (
                json.loads(_sanitize(re.search(r"\{.*\}", t, re.DOTALL).group()))
                if re.search(r"\{.*\}", t, re.DOTALL)
                else (_ for _ in ()).throw(ValueError())
            ),
            lambda t: json.loads(_sanitize(_repair(t))),
            lambda t: json.loads(_sanitize(_repair(_fix_unquoted_content(t)))),
        ]:
            try:
                return attempt(raw)
            except Exception:
                pass

        print("Warning: JSON unrecoverable — extracting fields individually.")
        data = _partial(raw)
        if "content" in data:
            data.setdefault("title", "")
            data.setdefault("meta_description", "")
            data.setdefault("tweet_text", "")
            data.setdefault("seo_keywords", [])
            return data

        raise ValueError(
            f"Model did not return valid JSON.\nRaw (first 400):\n{raw[:400]}"
        )

    async def _repair_anecdotes(
        self, content: str, title: str, topic: str, hits: List[str]
    ) -> Optional[str]:
        quoted = "\n".join(f'- "{h}"' for h in hits[:6])
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a careful technical editor. You rewrite specific "
                    "sentences in an existing blog post without changing "
                    "anything else about it. You never invent a fabricated "
                    "personal anecdote or specific incident that didn't "
                    "happen; instead you rephrase such sentences as "
                    "typical/common industry patterns."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Below is a blog post about '{topic}'. The following "
                    "sentences (or their close paraphrases within the post) "
                    "read as unverifiable personal-experience claims — a "
                    "specific incident, timeframe, or outcome presented as "
                    "something that actually happened to the author — and "
                    "must be rewritten:\n\n"
                    f"{quoted}\n\n"
                    "Rewrite ONLY sentences with this problem so they "
                    "describe a typical/common industry pattern instead of a "
                    "specific personal incident — for example, 'I spent three "
                    "days debugging X' becomes something like 'X is a common "
                    "source of multi-day debugging sessions.' Keep genuine "
                    "first-person OPINION untouched (e.g. 'I think X is "
                    "overrated' is fine and must NOT be changed — only "
                    "specific-incident claims are the problem). Do not change "
                    "anything else: same headings, same structure, same code "
                    "blocks, same overall length. Return the COMPLETE article "
                    "with only the flagged sentences rewritten.\n\n"
                    f"Full post:\n{content}"
                ),
            },
        ]
        existing_tokens_est = max(1, len(content) // 4)
        budget = min(16000, max(6500, existing_tokens_est + 1500))
        try:
            repaired = await self._call_api_with_fallback(messages, max_tokens=budget)
        except Exception as e:
            print(f"  ⚠️  Anecdote repair call failed: {e}")
            return None

        issues = _check_expansion_completeness(repaired)
        if issues:
            print(
                f"  ⚠️  Anecdote repair looks incomplete/truncated "
                f"({'; '.join(issues)}) — discarding repair."
            )
            return None
        if _count_words(repaired) < _count_words(content) * 0.85:
            print("  ⚠️  Anecdote repair dropped too much content — discarding repair.")
            return None
        return repaired

    async def _repair_near_duplicate(
        self, content: str, title: str, topic: str, dup_reason: str
    ) -> Optional[str]:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a technical writer revising a draft that overlaps "
                    "too much with a previously published article on the same "
                    "site. Keep the same topic but make the piece genuinely "
                    "different: a different structural angle, different "
                    "concrete examples, different tools/versions named, "
                    "different code, a different opening hook."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"This draft about '{topic}' was rejected: {dup_reason}.\n\n"
                    "Rewrite it as a genuinely distinct article on the same "
                    "topic: change the structural angle (e.g. from a "
                    "walkthrough to a comparison, or vice versa), swap in "
                    "different concrete examples/tools/numbers, and open with "
                    "a different hook. Do not just reword sentences — "
                    "restructure. Match the original length and depth "
                    "(2000+ words). Return ONLY the complete rewritten "
                    "article body (no title line, no meta commentary).\n\n"
                    f"Original draft:\n{content}"
                ),
            },
        ]
        try:
            rewritten = await self._call_api_with_fallback(messages, max_tokens=7000)
        except Exception as e:
            print(f"  ⚠️  Duplicate-content repair call failed: {e}")
            return None

        if _count_words(rewritten) < MIN_ACCEPTABLE_WORDS:
            print(
                "  ⚠️  Duplicate-content repair produced too little content — "
                "discarding repair."
            )
            return None
        return rewritten

    async def _expand_content(
        self, existing_content: str, title: str, topic: str
    ) -> str:
        author_note = _build_humanization_note(topic)
        messages = [
            {
                "role": "system",
                "content": (
                    f"{author_note}\n\n"
                    "You are expanding an existing blog post. Match the voice and style exactly. "
                    "No generic padding — every sentence must add specific value. "
                    "The current year is 2026. All data, statistics, and tool versions "
                    "must use 2026 as the reference year."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"The following blog post about '{topic}' needs more depth. "
                    "Add 3 additional sections at the end (each 300+ words). Below is what "
                    "EACH SECTION SHOULD COVER — write your own natural, specific ## heading "
                    "for each one; do NOT copy this instruction text into the heading itself:\n"
                    "1. Cover advanced edge cases someone would plausibly hit — name them "
                    "specifically, framed as typical/common cases (not a fabricated personal "
                    "incident).\n"
                    "2. Cover integration with 2–3 real tools (name versions), with a working "
                    "code snippet.\n"
                    "3. Cover a before/after comparison with realistic numbers (latency, cost, "
                    "lines of code, etc.).\n\n"
                    f"Existing content:\n{existing_content}\n\n"
                    "Return the COMPLETE article — every word of the original content first, "
                    "then the 3 new sections appended at the end. "
                    "Do not summarise, truncate, or paraphrase the original. "
                    "Do not repeat the title. Keep the same author voice throughout. "
                    "The response must be longer than the input. "
                    "CRITICAL: your response must be a fully finished article — every code "
                    "block closed, every section complete, ending on a finished sentence. "
                    "A cut-off response is worse than a shorter complete one."
                ),
            },
        ]
        existing_tokens_est = max(1, len(existing_content) // 4)
        budget = min(16000, max(6500, existing_tokens_est + 3500))
        result = await self._call_api_with_fallback(messages, max_tokens=budget)

        issues = _check_expansion_completeness(result)
        if issues:
            print(
                f"  ⚠️  Expansion looks incomplete/truncated ({'; '.join(issues)}) "
                f"— discarding expansion, keeping original content for '{title}'."
            )
            return existing_content
        return result

    def _generate_fallback_post(self, topic: str):
        raise InsufficientContentError(
            f"All API providers failed for topic: '{topic}'. "
            "No fallback post saved — a generic boilerplate post would harm "
            "AdSense approval (Replicated Content violation). "
            "Check your API keys and retry."
        )

    def _create_slug(self, title: str) -> str:
        slug = title.lower()
        slug = re.sub(r"[^\w\s-]", "", slug)
        slug = re.sub(r"[\s_-]+", "-", slug)
        return slug.strip("-")[:60]

    def _pick_retry_topic(
        self,
        failed_topic: str,
        existing_titles: List[str],
        exclude: List[str] = None,
    ) -> str:
        import random as _random

        exclude = exclude or []

        history_file = ".used_topics.json"
        used = []
        if os.path.exists(history_file):
            try:
                with open(history_file, "r") as f:
                    used = json.load(f)
            except (json.JSONDecodeError, FileNotFoundError):
                used = []

        all_topics = self.config.get("content_topics", [])

        safe_topics = eligible_topics(all_topics)
        candidates = [
            t
            for t in safe_topics
            if t != failed_topic and t not in exclude and t not in used
        ]

        if not candidates:
            candidates = [
                t for t in safe_topics if t != failed_topic and t not in exclude
            ]

        if not candidates:
            candidates = [t for t in safe_topics if t != failed_topic]

        if not candidates:
            return failed_topic

        if existing_titles:
            safe = []
            for candidate in candidates:
                is_dup, _, _ = _is_duplicate_title(
                    candidate, existing_titles, threshold=DUPLICATE_TITLE_THRESHOLD
                )
                if not is_dup:
                    safe.append(candidate)
            if safe:
                candidates = safe

        chosen = _random.choice(candidates)

        used.append(chosen)
        with open(history_file, "w") as f:
            json.dump(used, f, indent=2)

        print(f"Retry topic selected and marked used: {chosen}")
        return chosen

    def save_post(self, post):
        word_count = len(post.content.split())
        reading_time = max(1, round(word_count / 200))

        if word_count < 1800:
            raise ValueError(
                f"Refusing to save '{post.title}': only {word_count} words. "
                "Minimum is 1800. This post would harm AdSense approval."
            )

        try:
            claim_result = check_claims(post.content, post.title)
        except Exception as claim_err:
            raise ClaimGateError(
                f"claim_gate failed closed while saving '{post.title}': {claim_err}"
            ) from claim_err
        if claim_result.blocked:
            raise ClaimGateError(
                f"Refusing to save '{post.title}': " + "; ".join(claim_result.reasons)
            )

        _narrative_title = _reject_if_narrative_title(post.title)
        if _narrative_title:
            raise ValueError(
                f"Refusing to save '{post.title}': {_narrative_title}. "
                "Narrative-incident titles are rejected at save time as a "
                "last line of defense against AdSense Helpful Content flags."
            )

        pre_save_gate(post, self.output_dir)

        # Site-level value gate for NEW posts (topical scope, honest title, >=2
        # primary-source domains, few invented scenarios, no duplicate search
        # intent). Runs BEFORE ensure_sources: the keyword-mapped "Official
        # documentation" links it appends must never count as the article's own
        # sources. Links are verified live first; invented URLs are unlinked so
        # they cannot count either. Re-saves of existing posts are governed by
        # build-time probation instead.
        if not (Path(self.output_dir) / post.slug / "post.json").exists():
            if os.getenv("SOURCE_VERIFY_ONLINE", "1") == "1":
                _dead = editorial_policy.dead_links(post.content)
                if _dead:
                    post.content = editorial_policy.strip_links(post.content, _dead)
                    print(f"  🔗 Unlinked {len(_dead)} dead/invented source URL(s): "
                          + ", ".join(_dead[:5]))
            _policy_problem = editorial_policy.publish_problem(
                post.full_title or post.title, post.slug, post.content,
                Path(self.output_dir),
            )
            if _policy_problem:
                raise ValueError(
                    f"Refusing to save '{post.title}': {_policy_problem} "
                    "(adsense_fixes/editorial_policy.py)."
                )

        # Primary sources: code-driven, verified, no LLM (generation_guards.ensure_sources).
        try:
            post.content, _n_src = gg.ensure_sources(
                post.content,
                verify=os.getenv("SOURCE_VERIFY_ONLINE", "1") == "1",
            )
        except Exception as _src_err:  # never block a save on the enrichment step
            print(f"  ⚠️  ensure_sources skipped: {_src_err}")
            _n_src = 0
        if not _n_src and not re.search(
            r"\]\((https?://(?!kubaik\.github\.io)[^)\s]+)\)", post.content
        ):
            post.monetization_data = dict(post.monetization_data or {})
            post.monetization_data["needs_source_review"] = True

        is_dup, dup_slug, dup_title, dup_score = self.content_duplicate_gate.check(
            title=post.title,
            content=post.content,
            exclude_slug=post.slug,
        )

        if is_dup:
            raise DuplicateContentError(
                f"Refusing to save '{post.title}': body is {dup_score:.0%} similar "
                f"to already-published post '{dup_title}' ({dup_slug}), which exceeds "
                f"the {self.content_duplicate_gate.threshold:.0%} duplicate-content "
                "threshold. Merge these articles or substantially differentiate the "
                "angle before publishing."
            )

        existing_json = self.output_dir / post.slug / "post.json"
        if existing_json.exists():
            try:
                import json as _json

                with open(existing_json, "r", encoding="utf-8") as _f:
                    _existing = _json.load(_f)
                if _existing.get("title", "").strip() != post.title.strip():
                    raise ValueError(
                        f"Slug collision: '{post.slug}' already belongs to "
                        f"'{_existing['title']}'. Refusing to overwrite with "
                        f"'{post.title}'. Change the new post's title or delete "
                        f"the existing post first."
                    )
            except (json.JSONDecodeError, KeyError):
                pass

        if not getattr(post, "meta_description", "").strip():
            post.meta_description = _derive_description(post.content, post.title)
            print("  meta_description was empty — derived from content.")
        elif len(post.meta_description.strip()) > 155:
            print(
                f"  meta_description was {len(post.meta_description.strip())} chars "
                f"(> 155) — trimming before save."
            )
            post.meta_description = _truncate_description(
                post.meta_description.strip(), 155
            )

        # Every new post ships with a validated experiment when configured
        # (adsense_fixes/experiment_pipeline.py). Fail closed: no experiment, no post.
        _is_new = not (self.output_dir / post.slug / "post.json").exists()
        if _is_new and getattr(self, "require_experiment", False):
            pending = getattr(self, "pending_experiment", None)
            if not pending:
                raise ValueError(
                    f"Refusing to save '{post.title}': new posts must ship with a passing "
                    "experiment (experiments.required_for_new_posts in config.yaml)."
                )
            code, output = pending
            exp_root = xp.experiments_dir(Path(__file__).resolve().parent)
            if exp_root is None:
                raise ValueError(f"Refusing to save '{post.title}': experiments repo not found.")
            xp.save(exp_root, post.slug, code)
            import importlib.util as _ilu

            _spec = _ilu.spec_from_file_location(
                "run_experiments", Path(__file__).resolve().parent / "scripts" / "run_experiments.py")
            _rx = _ilu.module_from_spec(_spec)
            _spec.loader.exec_module(_rx)
            post.content = _rx.embed_result(post.slug, output, post.content)
            print(f"  🧪 Experiment saved to {exp_root.name}/{post.slug}/ and embedded in the post")

        post_dir = self.output_dir / post.slug
        post_dir.mkdir(exist_ok=True)

        post_data = post.to_dict()
        post_data["word_count"] = word_count
        post_data["reading_time_minutes"] = reading_time
        post_data["has_code"] = "```" in post.content
        post_data["has_table"] = "|" in post.content

        post_data["full_title"] = getattr(post, "full_title", post.title)

        _final_check = validate_title(post.title, post_data["full_title"])
        if not _final_check["valid"]:
            errors = "; ".join(_final_check["errors"])
            raise ValueError(
                f"Title failed validation at save time: {post.title}. {errors}"
            )

        if hasattr(post, "twitter_hashtags") and post.twitter_hashtags:
            post_data["twitter_hashtags"] = post.twitter_hashtags

        if hasattr(post, "prewritten_tweet") and post.prewritten_tweet:
            post_data["prewritten_tweet"] = post.prewritten_tweet

        if hasattr(post, "tweet_hook_style") and post.tweet_hook_style:
            post_data["tweet_hook_style"] = post.tweet_hook_style

        with open(post_dir / "post.json", "w", encoding="utf-8") as f:
            json.dump(post_data, f, indent=2, ensure_ascii=False)

        with open(post_dir / "index.md", "w", encoding="utf-8") as f:
            f.write(f"# {post.title}\n\n{post.content}")

        try:
            self.preflight_index.add_entry(
                slug=post.slug,
                title=post.title,
                content=post.content,
            )
        except Exception as exc:
            print(f"  ⚠️  PreFlightIndex post-save update failed (non-fatal): {exc}")

        print(
            f"Saved: {post.title} ({post.slug}) — "
            f"{word_count} words / ~{reading_time} min read"
        )
        if post.affiliate_links:
            print(f"  - {len(post.affiliate_links)} affiliate links")
        print(
            f"  - has_code={post_data['has_code']} | has_table={post_data['has_table']}"
        )


class InsufficientContentError(Exception):
    """Raised when generate_blog_post exhausts all retry attempts."""


class DuplicateContentError(Exception):
    """Raised by save_post() when the generated article body is a
    near-duplicate of an already-published post (see ContentDuplicateGate)."""


class TopicExhaustedError(Exception):
    """Raised by generate_blog_post() when a topic is blocked as a
    duplicate by PreFlightIndex and retries are exhausted (or the LLM
    can't suggest a distinct alternative). Callers should catch this and
    either try a different topic from the pool or skip today's generation
    slot - never treat it as "proceed anyway"."""


_STALE_YEARS = {"2020", "2021", "2022", "2023", "2024", "2025"}

_HISTORICAL_MARKERS = re.compile(
    r"\b(survey|report|study|research|data|found|published|showed|according|released|"
    r"as of|back in|historically|in a|the \d{4}|a \d{4})\b",
    re.IGNORECASE,
)


def _trim_to_budget(text: str, budget: int) -> str:
    if len(text) <= budget:
        return text

    window = text[:budget]

    for punct in (".", "!", "?"):
        pos = window.rfind(punct)
        if pos >= budget // 2:
            candidate = text[: pos + 1].rstrip()
            if len(candidate) <= budget:
                return candidate

    for sep in ("—", ";"):
        pos = window.rfind(sep)
        if pos >= budget // 2:
            candidate = text[:pos].rstrip().rstrip(",;")
            if candidate:
                return candidate + "…"

    pos = window.rfind(",")
    if pos >= budget // 2:
        candidate = text[:pos].rstrip()
        if candidate:
            return candidate + "…"

    pos = window.rfind(" ")
    if pos > 0:
        candidate = text[:pos].rstrip(".,;: ")
        return candidate + "…"

    return window.rstrip() + "…"


def _scrub_stale_years(text: str) -> str:
    code_blocks: list = []

    def _mask_code(m):
        code_blocks.append(m.group(0))
        return f"\x00CODE{len(code_blocks) - 1}\x00"

    text = re.sub(r"```[\s\S]*?```", _mask_code, text)
    text = re.sub(r"`[^`\n]+`", _mask_code, text)

    iso_dates: list = []

    def _mask_iso(m):
        iso_dates.append(m.group(0))
        return f"\x00ISO{len(iso_dates) - 1}\x00"

    text = re.sub(r"\b(202[0-5])-\d{2}-\d{2}\b", _mask_iso, text)

    def _replace_year(m):
        year = m.group(0)
        if year not in _STALE_YEARS:
            return year
        start = max(0, m.start() - 80)
        preceding = text[start : m.start()]
        if _HISTORICAL_MARKERS.search(preceding):
            return year
        return "2026"

    text = re.sub(r"\b202[0-5]\b", _replace_year, text)

    for i, block in enumerate(iso_dates):
        text = text.replace(f"\x00ISO{i}\x00", block)
    for i, block in enumerate(code_blocks):
        text = text.replace(f"\x00CODE{i}\x00", block)

    return text


def _inject_freshness_footer_inline(post_data: dict) -> None:
    """Refresh the 'Last generated' stamp after an LLM refresh. Never emits a
    'Last reviewed' claim: no human review happens in this pipeline."""
    if not post_data.get("content", ""):
        return
    stamp = datetime.now().strftime("%B %Y")
    post_data["content"] = re.sub(
        r"\*\*Last (?:reviewed|generated):\*\*\s*[^\n]+",
        f"**Last generated:** {stamp}",
        post_data["content"],
    )


def pick_next_topic(
    config_path: str = "config.yaml",
    history_file: str = ".used_topics.json",
    preflight_index: "PreFlightIndex | None" = None,
) -> str:
    print(f"Picking topic from {config_path}")
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file {config_path} not found. Run 'python blog_system.py init' first."
        )

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    topics = config.get("content_topics", [])
    if not topics:
        raise ValueError("No content_topics found in config.yaml")

    used = []
    if os.path.exists(history_file):
        try:
            with open(history_file, "r") as f:
                used = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            used = []

    available = [t for t in eligible_topics(topics) if t not in used]
    if not available:
        # Cycling topics is how near-duplicate posts get written. Reset only the
        # used-history; the duplicate checks below still reject covered topics.
        print(
            "All topics used, resetting used-history (duplicate checks still apply)..."
        )
        available = eligible_topics(topics)
        used = []

    docs_dir = Path("./docs")
    existing_titles = _load_existing_titles(docs_dir)

    if existing_titles:
        safe_available, skipped = [], []
        for candidate in available:
            is_dup, match, score = _is_duplicate_title(
                candidate, existing_titles, threshold=DUPLICATE_TITLE_THRESHOLD
            )
            if is_dup:
                skipped.append((candidate, match, score))
            else:
                safe_available.append(candidate)

        if skipped:
            print(f"Skipped {len(skipped)} topic(s) already covered (Jaccard):")
            for topic, match, score in skipped:
                print(f"  '{topic}' ≈ '{match}' ({score:.0%})")

        if safe_available:
            available = safe_available
        else:
            print("All available topics covered (Jaccard).")
            raise TopicExhaustedError(
                "Every remaining topic duplicates an existing post. Add fresh entries to "
                "content_topics in config.yaml (or run 'python blog_system.py topics expand')."
            )

    if available:
        if preflight_index is None:
            preflight_index = PreFlightIndex(docs_dir=docs_dir)
        preflight_index.load()

        pf_safe, pf_skipped = [], []
        for candidate in available:
            blocked, match_title, pf_score = preflight_index.is_duplicate(candidate)
            if blocked:
                pf_skipped.append((candidate, match_title, pf_score))
            else:
                pf_safe.append(candidate)

        if pf_skipped:
            print(
                f"Skipped {len(pf_skipped)} topic(s) already covered (TF-IDF pre-flight):"
            )
            for t, m, s in pf_skipped:
                print(f"  '{t}' ≈ '{m}' ({s:.0%})")

        if pf_safe:
            available = pf_safe
        else:
            print(
                "All remaining topics are TF-IDF near-duplicates. "
                "Falling back to Jaccard-safe list."
            )

    topic = random.choice(available)
    used.append(topic)

    with open(history_file, "w") as f:
        json.dump(used, f, indent=2)

    print(f"Selected topic: {topic}")
    return topic


# Marker lines that fence the part of NEW_TOPICS (inside create_sample_config)
# which 'topics expand' is allowed to rewrite. They are matched as WHOLE
# stripped lines, so these constants (which merely contain the text) never match.
_TOPIC_BLOCK_BEGIN = (
    "# >>> AUTO-EXPANDED TOPICS (managed by 'python blog_system.py topics "
    "expand'; do not edit by hand) >>>"
)
_TOPIC_BLOCK_END = "# <<< AUTO-EXPANDED TOPICS <<<"


def persist_topics_to_script(
    topics: List[str], script_path: Optional[str] = None
) -> int:
    """Append topics to the NEW_TOPICS seed list inside this very script.

    'python blog_system.py init' merges NEW_TOPICS into config.yaml, so topics
    written here are restored into config.yaml by 'init' even if the file is
    regenerated. Only the lines between the two marker comments are touched.

    Safety: topics already present anywhere in the file are skipped, the new
    source must pass ast.parse() before anything is written, and the write is
    atomic (temp file + os.replace). Returns the number of topics added.
    """
    import ast

    path = Path(script_path or __file__).resolve()
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines(keepends=True)

    begin = end = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if begin is None and stripped == _TOPIC_BLOCK_BEGIN:
            begin = i
        elif begin is not None and stripped == _TOPIC_BLOCK_END:
            end = i
            break
    if begin is None or end is None:
        print(
            f"  persist_topics_to_script: marker block not found in {path.name}; "
            "script left unchanged."
        )
        return 0

    indent = lines[end][: len(lines[end]) - len(lines[end].lstrip())]
    new_lines: List[str] = []
    seen: set = set()
    for t in topics:
        t = str(t).strip()
        if not t or t in seen:
            continue
        seen.add(t)
        literal = json.dumps(t, ensure_ascii=False)  # valid Python string literal
        if literal in src:
            continue
        new_lines.append(f"{indent}{literal},\n")
    if not new_lines:
        return 0

    new_src = "".join(lines[:end] + new_lines + lines[end:])
    ast.parse(new_src)  # raises SyntaxError -> nothing is written

    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(new_src, encoding="utf-8")
    os.replace(tmp, path)
    return len(new_lines)


def _content_word_tokens(text: str) -> set:
    """Content words only (no bigrams). Used for topic near-duplicate detection."""
    text = text.lower()
    words = re.sub(r"[^\w\s]", " ", text).split()
    return {w for w in words if w not in _STOP_WORDS and len(w) > 2}


def _jaccard_words(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _remove_near_duplicate_topics(
    topics: list,
    threshold: float = 0.70,
) -> tuple:
    """Drop near-duplicate topics (Jaccard >= threshold on content words).

    Keeps the earlier occurrence and drops any later topic whose content-word
    Jaccard with an already-kept topic is >= threshold. Returns (kept, removed).
    This is the same rule that previously reduced a 338-topic list to 318.
    """
    kept: list = []
    kept_tokens: list = []
    removed: list = []

    for t in topics:
        t = str(t).strip()
        if not t:
            continue
        tokens = _content_word_tokens(t)
        is_dup = any(_jaccard_words(tokens, prev) >= threshold for prev in kept_tokens)
        if is_dup:
            removed.append(t)
        else:
            kept.append(t)
            kept_tokens.append(tokens)

    return kept, removed


# Author's first professional year (verifiable on LinkedIn). Rendered on /about/
# as "Years in production" / "Started professionally" (E-E-A-T).
AUTHOR_CAREER_START_YEAR = 2014


def _format_topic(topic) -> str:
    """Normalise one content_topics entry to a single clean line:
    collapsed whitespace, straight quotes, no wrapping quotes or trailing
    period, spaced em dashes, capitalised first letter (brand casing kept)."""
    t = str(topic or "")
    t = (
        t.replace("\u2018", "'").replace("\u2019", "'")
        .replace("\u201c", '"').replace("\u201d", '"')
    )
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "'\"":
        t = t[1:-1].strip()
    t = re.sub(r"\s*(—|--)\s*", " — ", t)
    t = re.sub(r"\s+([,:;?!])", r"\1", t)
    t = t.rstrip(" .")
    # Capitalise only a plain lowercase first word: "eBPF", "gRPC", "iOS" stay.
    first = t.split(" ", 1)[0]
    if first.islower() and first.isalpha():
        t = t[:1].upper() + t[1:]
    return t


def _format_topics(topics) -> list:
    """Format every topic and drop blanks / case-insensitive exact duplicates."""
    out, seen = [], set()
    for raw in topics or []:
        t = _format_topic(raw)
        key = t.lower()
        if t and key not in seen:
            seen.add(key)
            out.append(t)
    return out


class _ConfigDumper(yaml.SafeDumper):
    """Indent list items under their key (matches the repo's config.yaml style)."""

    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)


def _represent_str(dumper, value):
    # Strings YAML cannot leave plain (": ", " #", leading indicator) are
    # double-quoted so "doesn't" stays readable instead of 'doesn''t'.
    needs_quotes = (
        ": " in value
        or " #" in value
        or value.endswith(":")
        or (value[:1] in "!&*?|>'\"%@`{}[],-#")
    )
    return dumper.represent_scalar(
        "tag:yaml.org,2002:str", value, style='"' if needs_quotes and value else None
    )


_ConfigDumper.add_representer(str, _represent_str)


def _write_config(config: dict, path: str) -> None:
    """One topic per line: width is effectively unlimited so long strings are
    never folded across lines (yaml.dump's default wraps at 80 chars)."""
    with open(path, "w", encoding="utf-8") as fh:
        yaml.dump(
            config,
            fh,
            Dumper=_ConfigDumper,
            default_flow_style=False,
            indent=4,
            width=10_000,
            allow_unicode=True,
            sort_keys=True,
        )


def create_sample_config(config_path: str = "config.yaml"):
    CONFIG_FILE = config_path

    existing: dict = {}
    is_new_file = not os.path.exists(CONFIG_FILE)
    if not is_new_file:
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as _f:
                existing = yaml.safe_load(_f) or {}
            print(f"  Found existing {CONFIG_FILE} — merging new defaults only.")
        except Exception as _e:
            print(
                f"  Warning: could not read {CONFIG_FILE} ({_e}). "
                "Treating as new file."
            )
            existing = {}
            is_new_file = True

    SCALAR_DEFAULTS = {
        "site_name": "Kubai Kevin",
        "site_description": (
            "Practical backend engineering, AI tooling, and developer career "
            "advice by Kubai Kevin — a software developer with 10+ years "
            "building production systems in fintech and AI."
        ),
        "base_url": "https://kubailabs.com",
        "base_path": "",
        "amazon_affiliate_tag": "aiblogcontent-20",
        "google_analytics_id": "",
        "google_adsense_id": "",
        "google_search_console_key": "",
        "hook_style": "auto",
        "author_career_start_year": AUTHOR_CAREER_START_YEAR,  # shown on /about/
    }
    if "experiments" not in existing:
        # every new post ships with a measured experiment (experiment_pipeline.py)
        existing["experiments"] = {"required_for_new_posts": True}
        changed_keys_pre = ["experiments"]
    else:
        changed_keys_pre = []

    changed_keys: list[str] = list(changed_keys_pre)
    for key, default in SCALAR_DEFAULTS.items():
        if key not in existing:
            existing[key] = default
            changed_keys.append(key)

    gsc = existing.get("google_search_console_key", "")
    if isinstance(gsc, str) and gsc.startswith("AIza"):
        print(
            f"  ⚠️  google_search_console_key looks like a Google API key "
            f"(starts with 'AIza'). Clearing it — paste the HTML-meta "
            f"verification token from Search Console instead."
        )
        existing["google_search_console_key"] = ""
        changed_keys.append("google_search_console_key (cleared bad value)")

    social_defaults = {
        "twitter": "https://twitter.com/KubaiKevin",
        "linkedin": "https://www.linkedin.com/in/kevin-kubai-22b61b37/",
    }
    if "social_accounts" not in existing:
        existing["social_accounts"] = social_defaults
        changed_keys.append("social_accounts")
    else:
        for k, v in social_defaults.items():
            if k not in existing["social_accounts"]:
                existing["social_accounts"][k] = v
                changed_keys.append(f"social_accounts.{k}")

    if "adsense_slots" not in existing:
        existing["adsense_slots"] = {}
        changed_keys.append("adsense_slots")

    # init always pins the author's career start year (an empty/legacy "" value
    # hid the experience stats on /about/).
    if existing.get("author_career_start_year") != AUTHOR_CAREER_START_YEAR:
        existing["author_career_start_year"] = AUTHOR_CAREER_START_YEAR
        changed_keys.append(f"author_career_start_year = {AUTHOR_CAREER_START_YEAR}")

    config = existing

    # Seed topics. On `init`, existing content_topics are first cleaned of
    # near-duplicates (Jaccard >= 0.70 on content words; earlier kept), then
    # any missing seeds from this list are appended.
    NEW_TOPICS = [
        "Why most production AI agents still need circuit breakers and human escalation paths in 2026",
        "Agentic workflows that survive network partitions: the patterns that actually work in Africa",
        "Why structured output + validation layers beat JSON mode for anything that touches money",
        "Building reliable multi-agent systems without the orchestration tax most frameworks impose",
        "When to fine-tune, when to route, and when to just use a bigger model — 2026 decision framework",
        "Production RAG that doesn't rot: chunking, indexing, and refresh strategies that survive real data change",
        "AI observability beyond token counts: what actually predicts user-visible degradation",
        "Golden paths that don't become golden handcuffs — keeping the paved road evolvable",
        "How AI changed what 'self-service' means for platform teams in 2026",
        "Why most internal developer platforms fail at the adoption layer, not the technical one",
        "Building a deployment platform that works for both senior engineers and new hires",
        "Why GPU spot instances + smart retry logic beat reserved capacity for most AI workloads",
        "FinOps for LLM-heavy teams: the levers that actually move the needle in 2026",
        "Cost attribution for AI features that product managers actually understand",
        "The audit logging architecture that satisfies both compliance and performance teams",
        "Connection poolers in the age of serverless and AI agents — what still makes sense",
        "Building change data capture that doesn't fall over when your LLM pipeline goes wild",
        "Least-privilege for AI agents: the permission model that doesn't make developers revolt",
        "SBOM + attestation that actually gets used instead of sitting in a bucket",
        "Zero-trust networking for AI services without the latency tax",
        "Building postmortems that actually improve things when half the code is AI-generated",
        "The frontend performance budget that still matters when most traffic is from Africa",
        "Building accessible AI chat interfaces that don't fail WCAG audits",
        "Building fintech features that work across Kenya, Nigeria, Ghana, and Senegal without country-specific forks",
        "How Nairobi-based teams are competing on AI features despite higher inference latency to major providers",
        "Offline-first + eventual consistency patterns that actually work for mobile money apps",
        "The cost and reliability tradeoffs of running AI features for users paying in local currency",
        "How AI changed what 'senior engineer' actually means in 2026 hiring rubrics",
        "The skills that still command premium remote rates when AI can do the obvious parts",
        "Building a personal brand as an engineer in a world where everyone has AI-assisted portfolios",
        "The compensation negotiation playbook that works when the market knows AI increased your output",
        "Why some engineers are getting promoted faster in the AI era while others are being managed out",
        "How to lead technical decisions when half your team is using tools you don't fully understand yet",
        "The portfolio projects that actually get African engineers hired into senior remote roles in 2026",
        "Why most AI wrapper businesses died in 2026 and what the survivors have in common",
        "Building in public as a solo developer without burning out on content performance",
        "How AI changed the sales cycle for developer tools — and what still works",
        "When to build vs when to buy the AI components of your SaaS in 2026",
        "eBPF in 2026: the observability and security use cases that finally justified the complexity",
        "How feature flags evolved into full AI rollout and experimentation platforms",
        "Building systems that can absorb new AI capabilities without major rewrites every 6 months",
        "The architecture principles that survived the shift to agentic and multi-model systems",
        "MCP in production: the hidden operational costs and security gotchas nobody talks about",
        "Multi-agent orchestration patterns that survive production (supervisor, swarm, debate, pipeline)",
        "Agent-to-Agent (A2A) vs MCP: when to use each in 2026 production systems",
        "Context engineering for long-running agents: the patterns that actually reduce hallucinations",
        "Why most production agents still need strong human-in-the-loop boundaries in 2026",
        "Agentic FinOps: tracking and optimizing the real cost of autonomous AI workflows",
        "The token economics problem nobody solved yet for always-on agent teams",
        "Building evaluation harnesses for multi-agent systems that developers actually trust",
        "Security model for MCP servers in regulated environments (fintech case study)",
        "On-device and edge agents in 2026: when they finally beat cloud round-trips for African users",
        "World models and physical AI: what they mean for backend engineers in 2026",
        "Building durable agent workflows that survive restarts, model changes, and network blips",
        "Evaluation-driven development for agents: the loop that replaced vibe testing",
        "The tool-use patterns that scaled and the ones that created thundering herd problems",
        "Context window management strategies for agents that run for hours or days",
        "Productionizing 'computer use' style agents without giving them dangerous permissions",
        "Why most platform teams are still building for 2024 developer workflows in an agentic world",
        "Building golden paths for AI features that don't become maintenance nightmares",
        "The real cost of always-on vs on-demand agents in a Nairobi-based SaaS",
        "FinOps patterns that work when your biggest variable cost is now LLM tokens, not EC2",
        "Building unit economics for AI features that product and finance teams can both understand",
        "Building SLOs for agentic features that don't just measure latency and error rate",
        "Building audit trails for agent decisions that satisfy both compliance and debugging needs",
        "Data residency and sovereign AI constraints for African fintech using global models",
        "The cost and reliability tradeoffs of running agents for users who pay in local mobile money",
        "Building AI features that work across M-Pesa, Paystack, and Flutterwave failure modes",
        "Why global AI best practices often fail in markets with high mobile data costs and latency",
        "How Nairobi teams are using local + cloud model routing to stay competitive on cost and speed",
        "Offline-capable agent workflows for field agents and last-mile operations in Africa",
        "The regulatory and compliance realities of deploying autonomous agents in African fintech in 2026",
        "The developer experience gaps that still exist when building and debugging multi-agent systems",
        "Building internal tools that help non-AI engineers work safely with agents",
        "The skills that became table stakes for senior engineers once agents were in production",
        "Building healthy team norms around AI tool usage without creating two classes of engineers",
        "The leadership challenges of managing teams where output velocity increased dramatically but ownership became blurrier",
        "How African engineering teams are adapting hiring and onboarding for the agentic era",
        "Event-driven vs agent-driven architectures: when each wins in 2026",
        "The database and state management patterns that survived heavy agent usage",
        "Designing systems that can gracefully degrade when an upstream agent or model is slow or wrong",
        "The MCP server security mistake that could have exposed internal tools",
        "The evaluation gap that let a subtle model behavior change slip into production",
        "Why MCP became the dominant agent-tool protocol, and what it changed in agent design",
        "Common failure modes of multi-agent systems at scale, and why they're hard to catch early",
        "Building a multi-agent research system without LangGraph: a framework comparison",
        "LLMOps in 2026: the evaluation and monitoring stack replacing old RAG dashboards",
        "How the Claude 4 / GPT-5 model generation changed agent architecture decisions",
        "Memory systems for production agents: approaches compared, and where each leaks context",
        "Detecting and containing agent drift before it degrades the user experience",
        "The governance layer agent systems need after a compliance-relevant failure",
        "Running local LLM agents for sensitive fintech workflows without sending data abroad",
        "Purpose-built AI platforms vs general platforms: a 2026 decision framework",
        "Using AI to optimize AI spend: agentic cost management, and where it can backfire",
        "Versioning and rolling back production agents without breaking downstream systems",
        "The hidden latency tax of multi-agent handoffs, and where it can be reduced",
        "Measuring 'agent reliability' in a way that correlates with user trust",
        "Circuit breakers and bulkheads for agent systems: designing for cascade failure",
        "How Internal Developer Platforms are evolving to support AI feature development",
        "The platform abstractions that make agent development faster for engineering teams",
        "Measuring platform value when a growing share of 'code' is prompts and agent graphs",
        "Self-service AI tooling layers that let product teams experiment safely",
        "Token attribution models that make AI spend visible to product and finance teams",
        "Why traditional cloud cost tools struggle once agents make autonomous scaling decisions",
        "What traditional observability misses when agents enter production",
        "Agent-specific tracing patterns that actually help during incidents",
        "Writing postmortems that account for agent-made decisions, not just human error",
        "Detecting when an agent is 'working' but producing low-quality or harmful output",
        "On-call process changes teams make once agents can create incidents unattended",
        "Prompt and tool injection attacks documented in production, and how teams block them",
        "Why agent identity and authentication is harder than traditional service auth",
        "Red-teaming internal agents without slowing down development velocity",
        "Low-latency agent features for users on intermittent 3G/4G connections in East Africa",
        "How Cursor, Claude Code, and Windsurf are changing daily engineering workflows",
        "Testing and reviewing agent-generated code and workflows at team scale",
        "How the 'AI Engineer' role has evolved through 2026",
        "Code review and architecture decisions when large parts of a system are agent-orchestrated",
        "Leadership challenges when output velocity rises faster than ownership clarity",
        "How durable execution platforms (Temporal, Inngest, and peers) are reshaping agent workflows",
        "Versioning and evolving agent capabilities without breaking existing integrations",
        "What happens when an agent follows instructions too literally: documented failure patterns",
        "Why multi-agent research systems quietly degrade over time, and how to catch it",
        "Why leader election still breaks in subtle ways on modern cloud networks",
        "ClickHouse vs Postgres for analytics: the tradeoffs that actually matter at scale",
        "The CAP theorem tradeoffs teams actually hit once they run multi-region databases",
        "Building a double-entry ledger that stays consistent under concurrent writes",
        "Idempotency keys done right: the payment API bugs they prevent and the ones they don't",
        "Why read replicas quietly cause more bugs than they fix",
        "DuckDB in production: where an embedded analytics engine replaces a whole data warehouse",
        "The reconciliation engine patterns that keep ledgers and payment providers in sync",
        "gRPC vs REST vs GraphQL for internal services: a decision framework past the hype",
        "API versioning strategies that don't turn into a graveyard of v1 endpoints",
        "Designing rate limiters that treat legitimate bursts differently from abuse",
        "What actually breaks when you migrate a public API from REST to GraphQL",
        "HTTP/3 and QUIC in production: what changed for backend teams and what didn't",
        "Webhook delivery systems that survive downstream outages without losing events",
        "Passkeys and WebAuthn adoption: the rollout mistakes that locked users out",
        "OAuth 2.1 migration notes: what breaks in existing integrations",
        "Supply chain security for a normal backend stack, not just AI models",
        "Secrets rotation at scale without breaking services mid-deploy",
        "The PCI DSS requirements that actually shape how payment systems get architected",
        "Rust for backend services: where the rewrite paid off and where it didn't",
        "Why some teams are moving hot paths from Python to Go, and what they give up",
        "Zig, Rust, and Go for systems programming: a practical 2026 comparison",
        "Debugging techniques that outlast whatever framework or language is trendy",
        "The Terraform patterns that keep infrastructure changes reviewable at scale",
        "Property-based testing for financial systems: catching the bugs example tests miss",
        "Contract testing between services: the discipline that prevents integration breakage",
        "Chaos engineering practices that fit a team without a dedicated SRE function",
        "Why flaky tests are a reliability problem, not a testing inconvenience",
        "Building a staging environment that actually catches production-only bugs",
        "ISO 20022 messaging in practice: what it changes for teams building payment rails",
        "Open banking APIs across markets: the integration differences nobody warns you about",
        "Fraud detection systems architecture: rules engines, scoring, and where they intersect",
        "Settlement and clearing systems explained for backend engineers who've never touched them",
        "Currency conversion edge cases that quietly corrupt financial reports",
        "Technical interview loops that actually predict on-the-job performance",
        "Writing engineering documentation that survives the person who wrote it leaving",
        "The code review habits that separate senior engineers from everyone else",
        "Negotiating a remote engineering offer when the recruiter won't share a band",
        "What actually gets a portfolio project noticed by hiring managers in 2026",
        "Monolith to microservices: the signals that mean it's actually time to split",
        "CQRS in practice: the projects where it earned its complexity and the ones where it didn't",
        "Feature flag systems that don't turn into unmanageable spaghetti after a year",
        "Designing background job queues that handle poison messages gracefully",
        "The outbox pattern explained: solving dual writes without distributed transactions",
        "Core Web Vitals in 2026: what actually moves the needle versus what's cargo cult",
        "Bundling and code-splitting decisions that still matter with modern frameworks",
        "The on-call rotation structures that don't burn out a small engineering team",
        "How engineering managers should evaluate output when velocity is hard to measure",
        "Kubernetes Gateway API versus Ingress: what changes for platform teams",
        "Postgres partitioning strategies for time-series workloads in transactional systems",
        "Designing multi-tenant SaaS data isolation: schemas, row-level security, and separate databases",
        "Redis versus Valkey versus Dragonfly: choosing an in-memory store",
        "Kafka versus Redpanda versus NATS JetStream for event streaming",
        "Understanding database isolation levels and the anomalies each one allows",
        "Distributed locks with Redis and etcd: when they are safe",
        "Saga pattern implementation choices: orchestration versus choreography for payment flows",
        "Designing pagination for large datasets: offset, cursor, and keyset approaches",
        "Time handling in distributed systems: clocks, timezones, and monotonic ordering",
        "Zero-downtime database schema migrations: expand and contract explained",
        "OpenTelemetry collector pipelines: sampling, batching, and routing explained",
        "Structured logging practices that make large log volumes searchable and affordable",
        "Service meshes in 2026: Istio ambient mode versus Linkerd versus no mesh",
        "WebAssembly on the server: runtimes, use cases, and current limitations",
        "Platform engineering team topologies: how to staff and scope an internal platform group",
        "Progressive delivery with canary releases and automated rollback analysis",
        "GitOps with Argo CD versus Flux: operational differences that matter",
        "Kubernetes autoscaling compared: HPA, KEDA, and Karpenter for varied workloads",
        "Container image hardening: distroless, minimal base images, and vulnerability scanning",
        "Policy as code with Open Policy Agent and Kyverno for cluster governance",
        "Infrastructure drift detection and remediation in Terraform and OpenTofu estates",
        "Serverless cold starts explained: runtimes, provisioned concurrency, and architecture workarounds",
        "Designing multi-region active-active architectures on AWS, Azure, and Google Cloud",
        "Backup and disaster recovery testing for databases: restore drills that mean something",
        "Vector databases compared: pgvector, Qdrant, Weaviate, and Milvus",
        "Hybrid search for retrieval systems: combining BM25 with dense embeddings",
        "Reranking models in retrieval pipelines: when the extra latency pays off",
        "Prompt caching and semantic caching for LLM applications: how each works",
        "Guardrails for LLM applications: input filters, output validators, and policy layers",
        "Fine-tuning versus retrieval versus long context: matching technique to problem",
        "Small language models for backend tasks: classification, extraction, and routing",
        "LLM gateways and proxies: routing, fallbacks, and rate limit handling",
        "Evaluating LLM outputs with model-graded rubrics: strengths and failure modes",
        "Streaming responses from LLM APIs: server-sent events, backpressure, and error handling",
        "Embedding model selection and versioning for long-lived search indexes",
        "Threat modeling for backend systems with STRIDE and attack trees",
        "JWT pitfalls in session management: revocation, rotation, and storage choices",
        "Mutual TLS and workload identity with SPIFFE for internal services",
        "Web application firewalls and bot management: what they stop and what they miss",
        "Software composition analysis and dependency pinning strategies for backend teams",
        "Key management with HSMs and cloud KMS: envelope encryption in practice",
        "Rate limiting and abuse prevention for public mobile money APIs",
        "Handling USSD and SMS fallback flows in fintech applications",
        "KYC and identity verification integrations: architecture and data handling concerns",
        "Designing a wallet system: balances, holds, and transaction state machines",
        "Card tokenization and network tokens: what changes for payment engineers",
        "Instant payment rails across Africa: PAPSS, mobile money interoperability, and integration design",
        "Event sourcing in financial systems: audit benefits and operational costs",
        "Database connection management in Python async services with SQLAlchemy and asyncpg",
        "FastAPI versus Django versus Flask for backend APIs in 2026",
        "Python packaging and dependency management with uv, Poetry, and pip-tools",
        "Go concurrency patterns for backend services: worker pools, pipelines, and context cancellation",
        "TypeScript on the backend: Node, Bun, and Deno runtime tradeoffs",
        "Java virtual threads in production: what changes for blocking network services",
        "Memory profiling and leak hunting in long-running backend services",
        "Load testing methodology with k6 and Locust: realistic traffic models",
        "Capacity planning for backend systems using queueing theory basics",
        "Technical debt prioritization frameworks engineering managers can defend to stakeholders",
        "Architecture decision records: formats, workflows, and keeping them current",
        "Writing a staff engineer promotion packet: evidence, scope, and narrative",
        "Freelance versus full-time remote engineering careers: tradeoffs for African developers",
        "Mentoring junior engineers effectively when AI assistants answer their questions first",
        "Open source contribution as a career strategy: choosing projects and building credibility",
        "Engineering interview preparation for system design rounds: a structured approach",
        "Reducing meeting load on engineering teams: async communication practices that work",
        "MCP in production: the operational costs and security gotchas most teams miss",
        "The token economics problem nobody has fully solved for always-on agent fleets",
        "Security models for MCP servers in regulated environments: a fintech-relevant comparison",
        "Tool-use patterns that scale, and the ones that create thundering-herd problems",
        "Productionizing 'computer use' style agents without granting dangerous permissions",
        "Agentic FinOps: the dashboards and alerts that make AI costs visible to leadership",
        "Spot instances with smart retry logic for non-critical agent workloads: a cost comparison",
        "Common MCP server security mistakes that expose internal tools",
        "Evaluation gaps that let subtle model behavior changes slip into production",
        "When should a backend service split into microservices?",
        "Choosing between message queues and event streams",
        "Idempotency keys: designing safe retry semantics",
        "Database connection pooling under serverless workloads",
        "How to design pagination for large result sets",
        "When to denormalize a relational schema",
        "Caching strategies and their invalidation tradeoffs",
        "Read replicas versus sharding: choosing a scaling path",
        "Designing background jobs that survive restarts",
        "Understanding distributed transactions and sagas",
        "Time zones and date handling in backend systems",
        "Designing audit logs that hold up over time",
        "Designing webhooks with delivery guarantees",
        "Backpressure in streaming pipelines explained",
        "Structuring a monorepo for backend services",
        "Graceful shutdown patterns for long-running workers",
        "Blue-green versus canary deployments compared",
        "Infrastructure as code drift: causes and detection",
        "Designing Kubernetes resource requests and limits",
        "Container image supply chain hardening basics",
        "Understanding cloud networking egress costs",
        "Secrets management patterns for cloud workloads",
        "Autoscaling policies: metrics that actually work",
        "Object storage lifecycle policies explained",
        "Designing health checks that reflect real readiness",
        "Zero trust networking for internal services",
        "Threat modeling a new API endpoint",
        "OAuth token lifetimes and rotation strategies",
        "Session management in stateless architectures",
        "SQL injection defenses beyond prepared statements",
        "Designing secure file upload pipelines",
        "Understanding CSRF and same-site cookies",
        "Encryption at rest versus in transit tradeoffs",
        "Handling PII in logs and telemetry",
        "Dependency confusion and package registry risks",
        "Designing RBAC versus ABAC for services",
        "Evaluating retrieval augmented generation architectures",
        "Prompt versioning and evaluation workflows",
        "Designing guardrails for LLM outputs",
        "Embedding storage and vector index tradeoffs",
        "Chunking strategies for document retrieval",
        "Evaluating hallucination detection approaches",
        "Cost and latency tradeoffs in model selection",
        "Designing human-in-the-loop AI workflows",
        "Structured outputs and schema validation for LLMs",
        "Caching strategies for LLM inference",
        "Fine-tuning versus prompt engineering decisions",
        "Designing evaluation datasets for AI features",
        "Monitoring model quality in production",
        "Handling context window limits in applications",
        "Designing tool-use boundaries for agents",
        "Career paths from backend to platform engineering",
        "Building technical depth without title changes",
        "How to evaluate a codebase before joining",
        "Writing design docs that influence decisions",
        "Mentoring without formal authority",
        "Interviewing for distributed systems roles",
        "Balancing on-call duties with project work",
        "Learning cloud providers without certification chasing",
        "Transitioning from frontend to backend engineering",
        "Reading source code as a learning habit",
        "Choosing specializations in a crowded market",
        "Negotiating scope during performance reviews",
        "Documentation habits that scale across teams",
        "Understanding the security engineer career track",
        "Building a portfolio that reflects systems thinking",
        "Staying current without chasing every framework",
        "Evaluating remote versus hybrid engineering roles",
        "Handling legacy systems early in a new role",
        "Designing internal tools developers actually use",
        "Communicating architecture decisions to leadership",
        "Refactoring safely in systems without tests",
        "Choosing observability signals for new services",
    ]
    _before = list(config.get("content_topics") or [])
    raw_topics: list = _format_topics(_before)
    if raw_topics != _before:
        changed_keys.append("content_topics (formatted: one clean line per topic)")
    # Remove near-duplicates (Jaccard >= 0.70 on content words). Keep earlier
    # occurrence; drop later ones. This is what previously reduced 338 -> 318.
    cleaned_topics, removed_topics = _remove_near_duplicate_topics(
        raw_topics, threshold=0.70
    )
    if removed_topics:
        print(
            f"  Removed {len(removed_topics)} near-duplicate topic(s) "
            f"(Jaccard >= 0.70, later occurrence dropped):"
        )
        for rt in removed_topics:
            print(f"    - {rt[:100]}")
        changed_keys.append(
            f"content_topics (removed {len(removed_topics)} near-duplicates)"
        )

    existing_topic_set = set(cleaned_topics)
    appended_topics = [
        t
        for t in _format_topics(filter_safe_topics(NEW_TOPICS))
        if t not in existing_topic_set
    ]
    # Also drop any NEW_TOPICS entry that is a near-duplicate of something already kept
    final_new: list = []
    for t in appended_topics:
        tokens = _content_word_tokens(t)
        if any(
            _jaccard_words(tokens, _content_word_tokens(k)) >= 0.70
            for k in cleaned_topics
        ):
            continue
        final_new.append(t)
    config["content_topics"] = cleaned_topics + final_new
    if final_new:
        changed_keys.append(
            f"content_topics (+{len(final_new)} new, "
            f"{len(cleaned_topics)} after dedup)"
        )
    elif removed_topics:
        changed_keys.append(
            f"content_topics ({len(cleaned_topics)} after near-duplicate removal)"
        )

    _write_config(config, CONFIG_FILE)

    if is_new_file:
        print(f"Created {CONFIG_FILE} with default configuration.")
    elif changed_keys:
        print(f"Updated {CONFIG_FILE} — added missing keys:")
        for k in changed_keys:
            print(f"  + {k}")
    else:
        print(f"{CONFIG_FILE} is already up to date — nothing changed.")

    print(
        "\nRequired GitHub secrets: DEEPSEEK_API_KEY (primary), GROQ_API_KEY, "
        "OPENROUTER_API_KEY, GEMINI_API_KEY, HF_TOKEN, NVIDIA_API_KEY, "
        "MISTRAL_API_KEY, ZAI_API_KEY, LLM7_API_KEY (optional — anonymous fallback works)"
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        mode = sys.argv[1]

        if mode == "init":
            print("Initializing blog system...")
            cfg_path = sys.argv[2] if len(sys.argv) > 2 else "config.yaml"
            create_sample_config(config_path=cfg_path)
            os.makedirs("docs/static", exist_ok=True)
            os.makedirs("analytics", exist_ok=True)
            print(
                "Done! API chain: Groq → Gemini → OpenRouter → "
                "Hugging Face → NVIDIA NIM → Mistral → Z.AI → LLM7.io"
            )

        elif mode == "auto":
            print("Starting automated blog generation...")
            if not os.path.exists("config.yaml"):
                print("config.yaml not found. Run 'python blog_system.py init' first.")
                sys.exit(1)

            with open("config.yaml", "r") as f:
                config = yaml.safe_load(f)

            vc = VelocityController()
            if not vc.can_publish():
                print("\n" + "═" * 68)
                print("🛑  PUBLISHING BLOCKED — NO POST PUBLISHED")
                print("═" * 68)
                print(f"  Reason : {vc.block_reason()}")
                print(vc.domain_age_summary())
                print(
                    "  Action : Expected. Hold/weekly/probation caps protect against\n"
                    "           scaled-content signals. See velocity_controller.py."
                )
                print("═" * 68 + "\n")
                sys.exit(0)

            blog_system = BlogSystem(config)
            blog_system.require_experiment = xp.required(config)
            if blog_system.require_experiment:
                _xb = xp.publish_blocker(Path(__file__).resolve().parent)
                if _xb:
                    print("\n" + "═" * 68)
                    print("🛑  PUBLISHING BLOCKED — NO POST PUBLISHED")
                    print("═" * 68)
                    print(f"  Reason : {_xb}")
                    print("  Action : every new post must ship with an experiment\n"
                          "           (experiments.required_for_new_posts in config.yaml).")
                    print("═" * 68 + "\n")
                    sys.exit(0)

            try:
                topic = pick_next_topic(preflight_index=blog_system.preflight_index)
            except Exception as e:
                print(f"Unexpected error picking a topic: {e}")
                import traceback

                traceback.print_exc()
                sys.exit(1)

            attempted_topics: List[str] = []
            guard = None
            blog_post = None

            for dup_attempt in range(1, MAX_DUPLICATE_REGENERATION_ATTEMPTS + 1):
                attempted_topics.append(topic)

                try:
                    blog_post = asyncio.run(blog_system.generate_blog_post(topic))

                except TopicExhaustedError as e:
                    print("\n" + "═" * 68)
                    print(
                        "⏭️   NO POST PUBLISHED TODAY — every candidate topic was a duplicate"
                    )
                    print("═" * 68)
                    print(f"  Reason : {e}")
                    print(
                        "  Action : This is expected occasionally. If it happens on most\n"
                        "           runs, add fresh entries to content_topics in config.yaml -\n"
                        "           the existing pool has been substantially covered already."
                    )
                    print("═" * 68 + "\n")
                    sys.exit(0)

                except InsufficientContentError as e:
                    print("\n" + "═" * 68)
                    print("🛑  GENERATION ABORTED — NO POST SAVED")
                    print("═" * 68)
                    print(f"  Reason : {e}")
                    print(
                        f"  Action : Increase content_topics diversity in config.yaml,\n"
                        f"           check API provider quotas, or raise MAX_GENERATION_ATTEMPTS\n"
                        f"           (currently {MAX_GENERATION_ATTEMPTS}) in blog_system.py."
                    )
                    print("═" * 68 + "\n")
                    sys.exit(1)

                except Exception as e:
                    print(f"Unexpected error: {e}")
                    import traceback

                    traceback.print_exc()
                    sys.exit(1)

                dup_detected = False
                dup_reason = ""

                quality_warnings, hard_failures = _validate_content_quality(
                    blog_post.content, blog_post.title
                )

                if hard_failures:
                    print(f"\n🛑  HARD QUALITY FAILURES — draft discarded:")
                    for failure in hard_failures:
                        print(f"   ✗ {failure}")
                    print()

                    if dup_attempt >= MAX_DUPLICATE_REGENERATION_ATTEMPTS:
                        print(
                            f"   Exhausted {MAX_DUPLICATE_REGENERATION_ATTEMPTS} "
                            "regeneration attempt(s) across different topics.\n"
                            "   Fix the issues above (e.g. an overly narrow quality-check "
                            "pattern) or add fresh topics to config.yaml."
                        )
                        sys.exit(1)

                    existing_titles_for_retry = _load_existing_titles(
                        blog_system.output_dir
                    )
                    topic = blog_system._pick_retry_topic(
                        topic, existing_titles_for_retry, exclude=attempted_topics
                    )
                    print(
                        f"   Action : Trying attempt {dup_attempt + 1}/"
                        f"{MAX_DUPLICATE_REGENERATION_ATTEMPTS} with new topic: '{topic}'\n"
                    )
                    continue

                if quality_warnings:
                    print(f"\n⚠️  Content quality warnings ({len(quality_warnings)}):")
                    for w in quality_warnings:
                        print(f"   • {w}")
                    print()
                else:
                    print("✅  Content quality check passed (0 warnings).")

                try:
                    guard = SimilarityGuard(docs_dir=blog_system.output_dir)
                    sim_result = guard.check(blog_post)
                    if sim_result.is_blocked:
                        dup_detected = True
                        dup_reason = f"SIMILARITY BLOCK: {sim_result.reason}"
                    else:
                        for warning in sim_result.warnings:
                            print(f"  ⚠️  Similarity: {warning}")
                except Exception as sim_err:
                    print(
                        f"\n🛑  SimilarityGuard raised an error — aborting "
                        f"per its fail-closed contract: {sim_err}"
                    )
                    import traceback

                    traceback.print_exc()
                    print("   This post has been aborted. No file was written.")
                    print(
                        "   Investigate the SimilarityGuard/.similarity_index.json "
                        "error above before re-running."
                    )
                    sys.exit(1)

                if not dup_detected:
                    try:
                        topic_dup = check_topic_duplicate(
                            blog_post.title,
                            blog_post.meta_description or "",
                            blog_system.output_dir,
                            exclude_slug=blog_post.slug,
                        )
                        if topic_dup:
                            dup_detected = True
                            dup_reason = (
                                f"TOPIC-KEY BLOCK: {topic_dup['score']:.0%} title "
                                f"match with existing post '{topic_dup['title']}' "
                                f"(/{topic_dup['slug']}/)"
                            )
                    except Exception as topic_err:
                        print(
                            f"\n🛑  topic_dedup raised an error — aborting "
                            f"per its fail-closed contract: {topic_err}"
                        )
                        import traceback

                        traceback.print_exc()
                        print("   This post has been aborted. No file was written.")
                        sys.exit(1)

                if not dup_detected:
                    inject_personal_intro(blog_post, topic)
                    inject_eeat_signals(blog_post, topic)
                    inject_freshness_footer(blog_post)

                    try:
                        claim_result = check_claims(blog_post.content, blog_post.title)
                    except Exception as claim_err:
                        print(
                            f"\n🛑  claim_gate raised an error — aborting "
                            f"per its fail-closed contract: {claim_err}"
                        )
                        import traceback

                        traceback.print_exc()
                        print("   This post has been aborted. No file was written.")
                        sys.exit(1)
                    if claim_result.blocked:
                        print(f"\n🛑  CLAIM GATE — draft discarded:")
                        for reason in claim_result.reasons:
                            print(f"   ✗ {reason}")
                        print()
                        if dup_attempt >= MAX_DUPLICATE_REGENERATION_ATTEMPTS:
                            print(
                                f"   Exhausted {MAX_DUPLICATE_REGENERATION_ATTEMPTS} "
                                "regeneration attempt(s) across different topics.\n"
                                "   Drop first-person incident language and unsourced "
                                "named studies from the generation prompt, then retry."
                            )
                            sys.exit(1)
                        existing_titles_for_retry = _load_existing_titles(
                            blog_system.output_dir
                        )
                        topic = blog_system._pick_retry_topic(
                            topic, existing_titles_for_retry, exclude=attempted_topics
                        )
                        print(
                            f"   Action : Trying attempt {dup_attempt + 1}/"
                            f"{MAX_DUPLICATE_REGENERATION_ATTEMPTS} with new topic: '{topic}'\n"
                        )
                        continue

                    try:
                        injected_imgs = inject_alt_text(blog_post)
                        if injected_imgs:
                            print(f"  🖼  {injected_imgs} image alt text(s) injected.")
                    except Exception as e:
                        print(f"  ⚠️  Alt text injection failed (non-fatal): {e}")

                    try:
                        posts_index = build_posts_index(blog_system.output_dir)
                        base_path = config.get("base_path", "")
                        inject_internal_links(
                            blog_post, posts_index, base_path=base_path
                        )
                    except Exception as e:
                        print(f"  ⚠️  Internal link injection failed (non-fatal): {e}")

                    try:
                        removed_links = validate_post_links(
                            blog_post, blog_system.output_dir
                        )
                        if removed_links:
                            print(
                                f"  🔗 Link validator removed {len(removed_links)} unresolvable link(s): "
                                f"{', '.join(removed_links)}"
                            )
                    except Exception as e:
                        print(f"  ⚠️  Link validator failed (non-fatal): {e}")

                    try:
                        canon_issues = validate_canonical(
                            blog_post, config.get("base_url", "")
                        )
                        for issue in canon_issues:
                            print(f"  ⚠️  Canonical: {issue}")
                    except Exception as e:
                        print(f"  ⚠️  Canonical validation failed (non-fatal): {e}")

                    # Topic diversity gate — reject titles too similar to recent corpus
                    try:
                        too_close, match, score = is_too_similar(blog_post.title)
                        if too_close:
                            raise DuplicateContentError(
                                f"Topic diversity gate: too similar to '{match}' (score={score:.2f})"
                            )
                    except Exception as e:
                        if isinstance(e, DuplicateContentError):
                            raise
                        print(f"  ⚠️  Topic diversity check failed (non-fatal): {e}")

                    try:
                        blog_system.save_post(blog_post)
                        vc.record_publish()
                    except DuplicateContentError as e:
                        dup_detected = True
                        dup_reason = f"DUPLICATE CONTENT: {e}"

                if not dup_detected:
                    break

                print("\n" + "═" * 68)
                print("🔁  DUPLICATE DETECTED — DISCARDING DRAFT AND REGENERATING")
                print("═" * 68)
                print(f"  Reason : {dup_reason}")

                if dup_attempt >= MAX_DUPLICATE_REGENERATION_ATTEMPTS:
                    print(
                        f"  Action : Exhausted {MAX_DUPLICATE_REGENERATION_ATTEMPTS} "
                        "regeneration attempt(s) across different topics. Add fresh\n"
                        "           entries to content_topics in config.yaml, or review\n"
                        "           whether SimilarityGuard's thresholds need retuning\n"
                        "           (see similarity_guard.py's audit CLI)."
                    )
                    print("═" * 68 + "\n")
                    sys.exit(1)

                existing_titles_for_retry = _load_existing_titles(
                    blog_system.output_dir
                )
                topic = blog_system._pick_retry_topic(
                    topic, existing_titles_for_retry, exclude=attempted_topics
                )
                print(
                    f"  Action : Trying attempt {dup_attempt + 1}/"
                    f"{MAX_DUPLICATE_REGENERATION_ATTEMPTS} with new topic: '{topic}'"
                )
                print("═" * 68 + "\n")

            try:
                generate_og_card(
                    blog_post,
                    output_dir=blog_system.output_dir,
                    site_name=config.get("site_name", "Kubai Kevin"),
                )
            except Exception as e:
                print(f"  ⚠️  OG card generation failed (non-fatal): {e}")

            try:
                guard.update_index(blog_post)
            except Exception:
                pass

            generator = StaticSiteGenerator(blog_system)
            generator.generate_site()

            print(f"\nPost '{blog_post.title}' generated successfully!")
            print(f"Twitter hashtags: {blog_post.twitter_hashtags}")

            visibility = VisibilityAutomator(config)
            prewritten = getattr(blog_post, "prewritten_tweet", "").strip()

            if prewritten:
                final_tweet_text = prewritten
                tweet_source = "bundle (LLM-generated during content creation)"
            else:
                preview = visibility.compose_tweet_preview(blog_post)
                final_tweet_text = preview["tweet_text"]
                tweet_source = f"template fallback (hook_style={preview['hook_style']})"

            SEP = "─" * 68
            print(SEP)
            print("📝  TWEET PREVIEW (always logged)")
            print(SEP)
            print(f"  Post title    : {blog_post.title}")
            print(f"  Slug          : {blog_post.slug}")
            print(f"  Source        : {tweet_source}")
            print(f"  Char count    : {len(final_tweet_text)} / 280")
            print(SEP)
            print("  Full tweet text:")
            print(SEP)
            for line in final_tweet_text.splitlines():
                print(f" {line}")
            print(SEP + "\n")

            if not _twitter_posting_enabled():
                print("⏭️  Twitter posting SKIPPED (ENABLE_TWITTER_POSTING != true).")
                print("  ↑ Tweet above is what would have been posted.\n")
            else:
                print("Posting tweet...")
                post_result = visibility.post_prewritten_tweet(
                    blog_post, final_tweet_text
                )

                if post_result["success"]:
                    print(SEP)
                    print("✅  X / TWITTER — POST COMPLETE")
                    print(SEP)
                    print(f"  URL           : {post_result['url']}")
                    print(f"  Tweet ID      : {post_result['tweet_id']}")
                    print(f"  Char count    : {post_result['char_count']} / 280")
                    print(SEP + "\n")
                else:
                    print("❌  X / TWITTER — POST FAILED (no retry)")
                    print(f"  Error         : {post_result.get('error')}")

        elif mode == "build":
            if not os.path.exists("config.yaml"):
                print("config.yaml not found.")
                sys.exit(1)
            with open("config.yaml", "r") as f:
                config = yaml.safe_load(f)
            generator = StaticSiteGenerator(BlogSystem(config))
            generator.generate_site()
            print("Site rebuilt successfully!")

            blog_system = BlogSystem(config)
            success = blog_system.generate_og_images()

            if not success:
                print("⚠️  WARNING: OG image generation had issues (non-fatal)")

        elif mode == "cleanup":
            if not os.path.exists("config.yaml"):
                print("config.yaml not found.")
                sys.exit(1)
            with open("config.yaml", "r") as f:
                config = yaml.safe_load(f)
            blog_system = BlogSystem(config)
            blog_system.cleanup_posts()
            StaticSiteGenerator(blog_system).generate_site()
            print("Cleanup and rebuild complete!")

            success = blog_system.generate_og_images()

            if not success:
                print("⚠️  WARNING: OG image generation had issues (non-fatal)")

        elif mode == "audit":
            if not os.path.exists("config.yaml"):
                print("config.yaml not found.")
                sys.exit(1)
            with open("config.yaml", "r") as f:
                config = yaml.safe_load(f)
            blog_system = BlogSystem(config)
            blog_system.purge_low_quality_posts(dry_run=True)

        elif mode == "purge":
            if not os.path.exists("config.yaml"):
                print("config.yaml not found.")
                sys.exit(1)
            with open("config.yaml", "r") as f:
                config = yaml.safe_load(f)
            blog_system = BlogSystem(config)
            blog_system.purge_low_quality_posts(dry_run=False)
            StaticSiteGenerator(blog_system).generate_site()
            print("Purge and rebuild complete!")

        elif mode == "debug":
            if not os.path.exists("config.yaml"):
                print("config.yaml not found.")
                sys.exit(1)
            with open("config.yaml", "r") as f:
                config = yaml.safe_load(f)
            blog_system = BlogSystem(config)
            print(
                f"Output directory: {blog_system.output_dir} (exists: {blog_system.output_dir.exists()})"
            )
            if blog_system.output_dir.exists():
                for item in blog_system.output_dir.iterdir():
                    print(f"  - {item.name} ({'dir' if item.is_dir() else 'file'})")
                    if item.is_dir():
                        for fname in ["post.json", "index.md", "social_posts.json"]:
                            print(
                                f"    {fname}: {'Yes' if (item / fname).exists() else 'No'}"
                            )
                        if (item / "post.json").exists():
                            try:
                                with open(item / "post.json") as f:
                                    data = json.load(f)
                                wc = _count_words(data.get("content", ""))
                                is_fb = data.get("monetization_data", {}).get(
                                    "used_fallback", False
                                )
                                has_tweet = bool(data.get("prewritten_tweet", ""))
                                print(
                                    f"    Title: {data.get('title', 'Unknown')} | "
                                    f"Words: {wc} {'✓' if wc >= MIN_WORD_COUNT else '⚠'} "
                                    f"{'[FALLBACK]' if is_fb else ''} "
                                    f"{'[HAS TWEET]' if has_tweet else '[NO TWEET]'}"
                                )
                            except Exception as e:
                                print(f"    Invalid JSON: {e}")
            blog_system.cleanup_posts()
            StaticSiteGenerator(blog_system).generate_site()

        elif mode == "social":
            if not os.path.exists("config.yaml"):
                print("config.yaml not found.")
                sys.exit(1)
            with open("config.yaml", "r") as f:
                config = yaml.safe_load(f)
            blog_system = BlogSystem(config)
            generator = StaticSiteGenerator(blog_system)
            posts = generator._get_all_posts()
            visibility = VisibilityAutomator(config)
            for post in posts:
                social_posts = visibility.generate_social_posts(post)
                with open(
                    blog_system.output_dir / post.slug / "social_posts.json", "w"
                ) as f:
                    json.dump(social_posts, f, indent=2)
                print(f"Social posts generated for: {post.title}")
            print("Done!")

        elif mode == "test-twitter":
            if not os.path.exists("config.yaml"):
                print("config.yaml not found.")
                sys.exit(1)
            with open("config.yaml", "r") as f:
                config = yaml.safe_load(f)
            visibility = VisibilityAutomator(config)
            print(f"Connection test: {visibility.test_twitter_connection()}")

        elif mode == "dedup":
            import subprocess

            subprocess.run(
                ["python", "deduplicate_posts.py", "--delete"] + sys.argv[2:]
            )

        elif mode == "fix-entities":
            # Clean HTML-entity junk ("isn&#x27;t") from stored titles,
            # descriptions, tags and keywords; optionally repair built HTML.
            #   python blog_system.py fix-entities [--dry-run] [--html]
            import text_hygiene

            dry = "--dry-run" in sys.argv[2:]
            docs = Path("./docs")
            n = text_hygiene.fix_sources(docs, dry_run=dry)
            print(f"{n} post.json file(s) {'would be ' if dry else ''}cleaned.")
            if "--html" in sys.argv[2:]:
                files, reps = text_hygiene.fix_built_html(docs, dry_run=dry)
                print(f"built HTML: {files} file(s), {reps} replacement(s).")
            print("Run `python blog_system.py build` to regenerate the site.")

        elif mode == "fix-descriptions":
            if not os.path.exists("config.yaml"):
                print("config.yaml not found.")
                sys.exit(1)
            with open("config.yaml", "r") as f:
                config = yaml.safe_load(f)
            blog_system = BlogSystem(config)
            docs_dir = blog_system.output_dir
            fixed = 0
            for post_dir in docs_dir.iterdir():
                if not post_dir.is_dir() or post_dir.name == "static":
                    continue
                post_json = post_dir / "post.json"
                if not post_json.exists():
                    continue
                try:
                    with open(post_json, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    desc = data.get("meta_description", "").strip()
                    _weak_openers = (
                        "this post",
                        "in this article",
                        "a guide to",
                        "learn about",
                        "an overview",
                        "this tutorial",
                        "this article",
                        "we will",
                        "you will learn",
                    )
                    needs_fix = (
                        not desc
                        or any(desc.lower().startswith(w) for w in _weak_openers)
                        or len(desc) > 155
                    )
                    if needs_fix:
                        if (
                            desc
                            and len(desc) > 155
                            and not any(
                                desc.lower().startswith(w) for w in _weak_openers
                            )
                        ):
                            fixed_desc = _truncate_description(desc, 155)
                            reason = "too long"
                        else:
                            fixed_desc = _derive_description(
                                data.get("content", ""), data.get("title", "")
                            )
                            reason = "empty" if not desc else "weak opener"
                        data["meta_description"] = fixed_desc
                        with open(post_json, "w", encoding="utf-8") as f:
                            json.dump(data, f, indent=2, ensure_ascii=False)
                        print(f"Fixed ({reason}): {post_dir.name} → {fixed_desc[:80]}…")
                        fixed += 1
                except Exception as e:
                    print(f"Error fixing {post_dir.name}: {e}")
            print(
                f"\nFixed {fixed} posts. Run 'python blog_system.py build' to regenerate HTML."
            )

        elif mode == "fix-titles":
            if not os.path.exists("config.yaml"):
                print("config.yaml not found.")
                sys.exit(1)
            with open("config.yaml", "r") as f:
                config = yaml.safe_load(f)
            blog_system = BlogSystem(config)
            docs_dir = blog_system.output_dir
            fixed = 0
            checked = 0
            for post_dir in docs_dir.iterdir():
                if not post_dir.is_dir() or post_dir.name == "static":
                    continue
                post_json = post_dir / "post.json"
                if not post_json.exists():
                    continue
                try:
                    with open(post_json, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    checked += 1
                    current_title = data.get("title", "")
                    stored_full_title = data.get("full_title", current_title)
                    result = validate_title(current_title, stored_full_title)

                    if not data.get("full_title") and _title_is_truncated(
                        current_title
                    ):
                        print(
                            f"  ⚠️  {post_dir.name}: title looks truncated but has "
                            f"no `full_title` on record — cannot recover the "
                            f"missing words automatically. Flagging for manual fix."
                        )

                    needs_fix = (
                        not result["valid"]
                        or current_title != result["display_title"]
                        or data.get("full_title") != result["full_title"]
                    )
                    if needs_fix:
                        data["title"] = result["display_title"]
                        data["full_title"] = result["full_title"]
                        with open(post_json, "w", encoding="utf-8") as f:
                            json.dump(data, f, indent=2, ensure_ascii=False)
                        print(f"\n  [{post_dir.name}]")
                        print(f"    Before: {current_title}")
                        print(f"    After:  {result['display_title']}")
                        for e in result["errors"]:
                            print(f"    ❌ {e}")
                        fixed += 1
                except Exception as e:
                    print(f"Error fixing {post_dir.name}: {e}")
            print(f"\nChecked {checked} posts, fixed {fixed}.")
            print("Run 'python blog_system.py build' to regenerate HTML.")

        elif mode == "refresh-stale":
            limit = 2
            args = sys.argv[2:]
            for i, arg in enumerate(args):
                if arg == "--limit" and i + 1 < len(args):
                    try:
                        limit = int(args[i + 1])
                    except (ValueError, IndexError):
                        limit = 2

            if not os.path.exists("config.yaml"):
                print("config.yaml not found.")
                sys.exit(1)

            with open("config.yaml", "r") as f:
                config = yaml.safe_load(f)

            blog_system = BlogSystem(config)
            refresh_results = asyncio.run(blog_system.refresh_stale_posts(limit=limit))

            print("\n" + "=" * 70)
            print("REFRESH RESULTS")
            print("=" * 70)
            print(f"Refreshed : {len(refresh_results['refreshed'])} posts")
            if refresh_results["refreshed"]:
                for slug in refresh_results["refreshed"]:
                    print(f"  ✓ {slug}")

            if refresh_results["skipped"]:
                print(f"\nSkipped   : {len(refresh_results['skipped'])} posts")
                for reason in refresh_results["skipped"]:
                    print(f"  - {reason}")

            if refresh_results["errors"]:
                print(f"\nErrors    : {len(refresh_results['errors'])} posts")
                for error in refresh_results["errors"]:
                    print(f"  ✗ {error}")

            print("=" * 70 + "\n")

            if refresh_results["refreshed"]:
                print(f"has_refreshed=true")
                print(f"refreshed_list={','.join(refresh_results['refreshed'])}")
            else:
                print(f"has_refreshed=false")

            if refresh_results["refreshed"]:
                StaticSiteGenerator(blog_system).generate_site()
                print("Site rebuilt after stale-post refresh.")

        elif mode == "classify":
            from adsense_fixes.classify_posts import main as classify_main

            raise SystemExit(classify_main(sys.argv[2:]))

        elif mode == "apply-verdicts":
            from adsense_fixes.content_audit_verdicts import main as verdicts_main

            raise SystemExit(verdicts_main(sys.argv[2:]))

        elif mode == "audit-links":
            from adsense_fixes.link_validator import audit_all_internal_links

            report = audit_all_internal_links(Path("./docs"))
            print(report)

        elif mode == "audit-slugs":
            if not os.path.exists("config.yaml"):
                print("config.yaml not found.")
                sys.exit(1)
            report = audit_duplicate_slugs(Path("./docs"))
            print(report)

        elif mode == "audit-freshness":
            from adsense_fixes.content_freshness import stale_report

            print(stale_report(Path("./docs")))
            print()
            print(get_publishing_schedule_status(Path("./docs")))

        elif mode == "topics":
            subcmd = sys.argv[2] if len(sys.argv) > 2 else "expand"
            if subcmd == "expand":
                count = 40
                if len(sys.argv) > 3:
                    _raw_n = sys.argv[3].strip().rstrip(".")  # tolerate "80."
                    if not _raw_n.isdigit() or int(_raw_n) < 1:
                        print(
                            f"Invalid count {sys.argv[3]!r}. "
                            "Usage: python blog_system.py topics expand [N]"
                        )
                        sys.exit(2)
                    count = int(_raw_n)
                with open("config.yaml", "r", encoding="utf-8") as _f:
                    _cfg = yaml.safe_load(_f) or {}
                asyncio.run(BlogSystem(_cfg).expand_topics(count))
            else:
                print("Usage: python blog_system.py topics expand [N]")

        elif mode == "velocity":
            vc = VelocityController()
            subcmd = sys.argv[2] if len(sys.argv) > 2 else "status"
            if subcmd == "status":
                print(vc.domain_age_summary())
            elif subcmd == "reset":
                print(
                    "Nothing to reset: the publish count is derived live from "
                    "docs/*/post.json, not a separate counter file. "
                    f"Today's real count is {vc.today_count()} — delete a post "
                    "from docs/ if that count is genuinely wrong, not this command."
                )
            else:
                print("Usage: python blog_system.py velocity [status|reset]")

        elif mode == "preflight-rebuild":
            docs_dir = Path("./docs")
            idx = PreFlightIndex(docs_dir=docs_dir)
            idx.load(force_rebuild=True)
            print(f"Pre-flight index rebuilt: {len(idx._entries)} posts indexed.")
            print(f"Cache written to: {idx.cache_file}")

        elif mode == "preflight-check":
            if len(sys.argv) < 3:
                print("Usage: python blog_system.py preflight-check <topic>")
                sys.exit(1)
            candidate = " ".join(sys.argv[2:])
            docs_dir = Path("./docs")
            idx = PreFlightIndex(docs_dir=docs_dir)
            idx.load()
            blocked, match_title, score = idx.is_duplicate(candidate)
            status = "BLOCKED" if blocked else "OK"
            print(f"Topic   : {candidate}")
            print(f"Status  : {status}")
            print(
                f"Score   : {score:.2f} (threshold {_PREFLIGHT_TFIDF_SIMILARITY_THRESHOLD})"
            )
            if match_title:
                print(f"Nearest : {match_title}")

        else:
            print(
                "Usage: python blog_system.py [init|auto|build|cleanup|audit|purge|"
                "debug|social|test-twitter|dedup|fix-descriptions|fix-entities|fix-titles|"
                "refresh-stale|audit-links|audit-slugs|audit-freshness|velocity|"
                "preflight-rebuild|preflight-check]"
            )

    else:
        print("AI Blog System — Usage: python blog_system.py [command]")
        print(
            "Commands: init | auto | build | cleanup | audit | purge | debug | social | "
            "test-twitter | dedup | fix-descriptions | fix-entities | fix-titles | refresh-stale | "
            "audit-links | audit-slugs | audit-freshness | velocity | topics | preflight-rebuild | "
            "preflight-check"
        )
