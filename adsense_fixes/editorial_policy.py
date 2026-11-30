"""
adsense_fixes/editorial_policy.py — single source of truth for what this site
publishes, indexes and monetises. Used by:

  * blog_system.pick_next_topic / expand_topics  -> topic_in_scope()
  * blog_system.save_post                        -> publish_problem()
  * static_site_generator.generate_site          -> probation_slugs()  (noindex + no ads)
  * scripts/adsense_recovery_triage.py           -> same regexes for corpus triage

Why one module: the earlier gates (quality_gate, pre_save_gate, claim_gate,
triage, post_verdicts, content_triage ...) each encoded slightly different rules,
so posts that one gate rejected were kept by another. AdSense judged the SITE as
"Low value content". Site-level value needs site-level rules:
  1. Topical focus — only the author's verifiable expertise (fintech backends,
     Python/Node/AWS, LLM integration). Career/money advice is out of scope.
  2. One URL per search intent — reject near-duplicates of an existing post.
  3. Checkable evidence — >= 2 distinct primary-source domains per post.
  4. Honest titles — no first-person or numeric outcome the body cannot show.
  5. Few invented scenarios — "illustrative" examples are a crutch, not substance.

Pure functions, no network, no LLM. Deterministic and unit-tested
(tests/test_editorial_policy.py).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

# ── Thresholds ──────────────────────────────────────────────────────────────
MIN_SOURCE_DOMAINS = 2          # distinct external primary-source domains
MAX_ILLUSTRATIVE_PUBLISH = 2    # new posts
MAX_ILLUSTRATIVE_INDEX = 2      # existing posts stay indexed only at/below this
DUPLICATE_INTENT_SIM = 0.24     # TF-IDF cosine vs nearest existing post
OWN_HOSTS = ("kubailabs.com", "kubaik.github.io")
NON_POST_DIRS = {
    "static", "tag", "author", "about", "contact", "dmca", "page",
    "privacy-policy", "terms-of-service", "ai-content-policy",
}

# Low-authority domains never count as a primary source.
NON_PRIMARY_DOMAINS = {
    "medium.com", "dev.to", "hashnode.com", "towardsdatascience.com",
    "reddit.com", "quora.com", "stackoverflow.com", "youtube.com",
    "twitter.com", "x.com", "linkedin.com", "wikipedia.org", "en.wikipedia.org",
}

# ── Rules (shared with scripts/adsense_recovery_triage.py) ──────────────────
CAREER_MONEY = re.compile(
    r"salar|negotiat|freelanc|compensation|\bpay\b(?! the| off)|\bincome\b|\bearn|\bmrr\b|"
    r"\brates\b|price your|pricing|revenue|promotion|promoted|title inflation|interview|"
    r"\bhir(e|es|ing)\b|portfolio|career|layoff|burnout|personal brand|build in public|"
    r"mentoring|senior engineer|senior without|sales cycle|niches?|wrapper|marketing|"
    r"stay relevant|\bskills\b|\bsenior\b|\bjunior\b|ladder|two engineer classes|"
    r"who (owns|signs)|remote work|meeting load|stakeholder",
    re.I,
)
FIRST_PERSON = re.compile(r"(^|[\s-])(we|our|us|my|i)([\s-]|$)", re.I)
QUANT_CLAIM = re.compile(
    r"\d+(\.\d+)?\s?(%|x\b|k\b|-?times|\s?hours|\s?fewer|\s?faster|\s?less|\s?lighter|"
    r"\s?more|\s?of\b|ms\b)|\$\d|\d{2,}k|\d+month",
    re.I,
)
QUANT_CLAIM_2 = re.compile(
    r"\b(rising|cuts?|saves?|bills|outages)[\s-]+\d+|\b\d+[\s-]*min\b|\b\d{3,}m\b|\b99\.?\d\d\b|"
    r"that worked|slept for you|we tried",
    re.I,
)
EVENT_CLAIM = re.compile(
    r"\b(broke|hit prod|killed|ruined|burned|swallowed|buried|stole|ate|lied|flooded|"
    r"blew up|died|crash)\b",
    re.I,
)
CLICKBAIT = re.compile(
    r"nobody|silent killer|what actually|the real\b|\blies?\b|\btraps?\b|\bkills?\b|"
    r"ranked|showdown|smackdown|\bfight\b|is mostly wrong|is dead|are dead|secret|truth|"
    r"hidden|exposed|revealed|hack\b",
    re.I,
)
ILLUSTRATIVE = re.compile(r"illustrative|hypothetical|composite scenario|for illustration", re.I)
EXT_LINK = re.compile(r"\]\((https?://[^)\s]+)\)|href=\"(https?://[^\"]+)\"")


# ── Feature helpers ─────────────────────────────────────────────────────────
def _slug_words(slug: str) -> str:
    return (slug or "").replace("-", " ")


def source_domains(content: str) -> Set[str]:
    out: Set[str] = set()
    for a, b in EXT_LINK.findall(content or ""):
        url = a or b
        host = re.sub(r"^https?://(www\.)?([^/:?#]+).*$", r"\2", url).lower()
        if not host or any(h in host for h in OWN_HOSTS):
            continue
        if host in NON_PRIMARY_DOMAINS or any(host.endswith("." + d) for d in NON_PRIMARY_DOMAINS):
            continue
        out.add(host)
    return out


def illustrative_count(content: str) -> int:
    return len(ILLUSTRATIVE.findall(content or ""))


def title_problem(title: str, slug: str = "") -> Optional[str]:
    t, s = title or "", _slug_words(slug)
    if CAREER_MONEY.search(t) or CAREER_MONEY.search(s):
        return "out of scope: career/money advice (YMYL, outside author expertise)"
    if FIRST_PERSON.search(t) or FIRST_PERSON.search(s):
        return "title/URL implies first-hand experience the pipeline cannot have"
    for rx in (QUANT_CLAIM, QUANT_CLAIM_2):
        if rx.search(t) or rx.search(s):
            return "title/URL states a numeric outcome that is not a sourced fact"
    if EVENT_CLAIM.search(t) or EVENT_CLAIM.search(s):
        return "title/URL asserts an incident/event (hallucination risk)"
    if CLICKBAIT.search(t):
        return "clickbait title"
    return None


def topic_in_scope(topic: str) -> bool:
    """Topic-picker filter. Only claim-free, in-niche topics are generated."""
    t = topic or ""
    return not (CAREER_MONEY.search(t) or FIRST_PERSON.search(t)
                or QUANT_CLAIM.search(t) or QUANT_CLAIM_2.search(t) or EVENT_CLAIM.search(t))


def filter_topics(topics: Iterable[str]) -> List[str]:
    return [t for t in topics if topic_in_scope(t)]


# ── Index eligibility (existing posts) ──────────────────────────────────────
def index_problem(post: Dict) -> Optional[str]:
    """Why an existing post must stay noindex/no-ads, or None if eligible."""
    content = post.get("content") or ""
    title = post.get("full_title") or post.get("title") or ""
    if len(source_domains(content)) < MIN_SOURCE_DOMAINS:
        return f"fewer than {MIN_SOURCE_DOMAINS} primary-source domains"
    if illustrative_count(content) > MAX_ILLUSTRATIVE_INDEX:
        return "relies on illustrative scenarios"
    if CLICKBAIT.search(title):
        return "clickbait title"
    return None


def probation_slugs(docs_dir: Path) -> Set[str]:
    """Posts that are kept but not yet index-eligible -> noindex,follow + no ads.
    Derived live from docs/ on every build; a post leaves probation automatically
    once it meets the bar (no state file to drift)."""
    out: Set[str] = set()
    for pj in Path(docs_dir).glob("*/post.json"):
        if pj.parent.name in NON_POST_DIRS:
            continue
        try:
            post = json.loads(pj.read_text("utf-8"))
        except (ValueError, OSError):
            continue
        if index_problem(post):
            out.add(pj.parent.name)
    return out


# ── Probation rewrite attempts (written by improve_posts.py --probation) ────
PROBATION_ATTEMPTS_FILE = Path(__file__).resolve().parent.parent / "adsense_recovery" / "probation_attempts.json"
MAX_PROBATION_ATTEMPTS = 3   # failed automated rewrites before a post is deleted


def load_probation_attempts(path: Path = PROBATION_ATTEMPTS_FILE) -> Dict[str, Dict]:
    try:
        return json.loads(Path(path).read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def record_probation_attempts(improved: Iterable[str], failed: Dict[str, List[str]],
                              path: Path = PROBATION_ATTEMPTS_FILE) -> Dict[str, Dict]:
    """Failed slugs: attempts += 1 (+ last errors). Improved slugs: entry removed."""
    from datetime import datetime, timezone

    data = load_probation_attempts(path)
    for slug in improved:
        data.pop(slug, None)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for slug, errs in failed.items():
        e = data.get(slug, {"attempts": 0})
        e["attempts"] = int(e.get("attempts", 0)) + 1
        e["last_errors"] = list(errs)[:5]
        e["last_attempt_at"] = now
        data[slug] = e
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(dict(sorted(data.items())), indent=1) + "\n", "utf-8")
    return data


# ── Duplicate search intent ─────────────────────────────────────────────────
def _intent_text(title: str, slug: str, content: str) -> str:
    h2 = " ".join(re.findall(r"^##\s+(.+)$", content or "", re.M))
    return (title + " ") * 3 + _slug_words(slug) + " " + h2 + " " + " ".join((content or "").split()[:350])


def duplicate_intent(title: str, slug: str, content: str, docs_dir: Path,
                     threshold: float = DUPLICATE_INTENT_SIM) -> Optional[str]:
    """Slug of an existing post answering the same query, else None."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:  # dependency is in requirements.txt; fail closed in CI
        raise RuntimeError("scikit-learn is required for duplicate_intent()")
    slugs, texts = [], []
    for pj in Path(docs_dir).glob("*/post.json"):
        name = pj.parent.name
        if name in NON_POST_DIRS or name == slug:
            continue
        try:
            d = json.loads(pj.read_text("utf-8"))
        except (ValueError, OSError):
            continue
        slugs.append(name)
        texts.append(_intent_text(d.get("full_title") or d.get("title", ""), name, d.get("content", "")))
    if not texts:
        return None
    vec = TfidfVectorizer(stop_words="english", max_df=0.3, min_df=2, sublinear_tf=True)
    X = vec.fit_transform(texts + [_intent_text(title, slug, content)])
    sims = cosine_similarity(X[-1], X[:-1]).ravel()
    i = int(sims.argmax())
    return slugs[i] if sims[i] >= threshold else None


# ── Publish gate (new posts) ────────────────────────────────────────────────
def publish_problem(title: str, slug: str, content: str, docs_dir: Path) -> Optional[str]:
    """Return a rejection reason, or None. Called by BlogSystem.save_post()."""
    p = title_problem(title, slug)
    if p:
        return p
    n = len(source_domains(content))
    if n < MIN_SOURCE_DOMAINS:
        return f"only {n} primary-source domain(s); need {MIN_SOURCE_DOMAINS}"
    k = illustrative_count(content)
    if k > MAX_ILLUSTRATIVE_PUBLISH:
        return f"{k} 'illustrative' scenarios; max {MAX_ILLUSTRATIVE_PUBLISH}"
    dup = duplicate_intent(title, slug, content, docs_dir)
    if dup:
        return f"same search intent as existing post /{dup}/"
    return None
