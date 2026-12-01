"""
velocity_controller.py
======================
Publication-rate control for the automated pipeline.

WHY (2026-11 rewrite)
---------------------
AdSense rejected kubailabs.com for "Low value content" after 446 AI-drafted
posts in ~5 months (142 in the first month). Google's spam policy on *scaled
content abuse* targets many pages produced mainly to rank, regardless of how
they are made; a one-author site adding 1-2 long posts every day is that
pattern. A daily cap alone never slowed the corpus: 2/day = ~60/month.

The controller now enforces, in order:
  1. HOLD      — publishing_hold (config.yaml) or PUBLISH_HOLD=1: publish nothing.
                 Default ON while the site is in AdSense remediation/review.
  2. BACKLOG   — if more than max_probation_ratio of kept posts are in noindex
                 probation (adsense_fixes.editorial_policy), fix those first.
  3. WEEKLY    — rolling 7-day cap (default 3).
  4. DAILY     — at most 1 per calendar day.

All counts are DERIVED from docs/*/post.json created_at (no state file: CI
checkouts are fresh, a persisted counter silently reset every run).

Public API unchanged: can_publish(), record_publish(), today_count(),
effective_limit(), domain_age_summary().
"""

from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional

try:
    import yaml
except ImportError:  # pragma: no cover - yaml is in requirements.txt
    yaml = None

_ENV_LIMIT_KEY = "PUBLISH_DAILY_LIMIT"
_ENV_WEEKLY_KEY = "PUBLISH_WEEKLY_LIMIT"
_ENV_HOLD_KEY = "PUBLISH_HOLD"

DAILY_MAX = 1            # hard ceiling per calendar day
WEEKLY_DEFAULT = 3       # rolling 7-day cap
WEEKLY_MAX = 5           # hard ceiling; raise only in reviewed code
MAX_PROBATION_RATIO = 0.25

_SKIP_DIRS = {
    "static", "tag", "author", "about", "contact", "dmca", "page",
    "privacy-policy", "terms-of-service", "ai-content-policy",
}


def _load_config(path: Path = Path("config.yaml")) -> dict:
    if yaml is None or not path.exists():
        return {}
    try:
        return yaml.safe_load(path.read_text("utf-8")) or {}
    except Exception:
        return {}


class VelocityController:
    def __init__(self, docs_dir: Path = Path("./docs"), config: Optional[dict] = None):
        self._docs_dir = Path(docs_dir)
        self._config = config if config is not None else _load_config()
        self._dates_cache: Optional[List[date]] = None

    # ── Public API ─────────────────────────────────────────────────────────
    def can_publish(self) -> bool:
        return self.block_reason() is None

    def block_reason(self) -> Optional[str]:
        if self.on_hold():
            return "publishing_hold is on (AdSense remediation / review)"
        ratio = self.probation_ratio()
        if ratio is not None and ratio > self.max_probation_ratio():
            return (f"{ratio:.0%} of posts are hidden (probation/quarantine) "
                    f"(> {self.max_probation_ratio():.0%}); improve existing posts first")
        if self.week_count() >= self.weekly_limit():
            return f"weekly cap reached ({self.week_count()}/{self.weekly_limit()} in 7 days)"
        if self.today_count() >= self.effective_limit():
            return f"daily cap reached ({self.today_count()}/{self.effective_limit()})"
        return None

    def record_publish(self) -> None:
        """Invalidate caches; the saved post.json is the record."""
        self._dates_cache = None

    def today_count(self) -> int:
        today = date.today()
        return sum(1 for d in self._publish_dates() if d == today)

    def week_count(self) -> int:
        start = date.today() - timedelta(days=6)
        return sum(1 for d in self._publish_dates() if d >= start)

    def effective_limit(self) -> int:
        raw = os.getenv(_ENV_LIMIT_KEY, "").strip()
        if raw.isdigit():
            return min(DAILY_MAX, max(0, int(raw)))
        return DAILY_MAX

    def weekly_limit(self) -> int:
        raw = os.getenv(_ENV_WEEKLY_KEY, "").strip()
        val = int(raw) if raw.isdigit() else int(
            (self._config.get("publishing") or {}).get("weekly_cap", WEEKLY_DEFAULT))
        return min(WEEKLY_MAX, max(0, val))

    def on_hold(self) -> bool:
        env = os.getenv(_ENV_HOLD_KEY, "").strip().lower()
        if env in ("1", "true", "yes"):
            return True
        if env in ("0", "false", "no"):
            return False
        return bool((self._config.get("publishing") or {}).get("hold", True))

    def max_probation_ratio(self) -> float:
        return float((self._config.get("publishing") or {}).get(
            "max_probation_ratio", MAX_PROBATION_RATIO))

    def hidden_slugs(self) -> set:
        """Every live post that builds as noindex: editorial probation plus the
        regeneration-queue quarantine. Counting only probation reported 0% while
        79 posts were hidden by the queue (2026-12-01)."""
        try:
            from adsense_fixes.editorial_policy import probation_slugs
            from adsense_fixes.queue_noindex_guard import get_quarantined_slugs
        except Exception:
            return set()
        live = {pj.parent.name for pj in self._iter_posts()}
        hidden = probation_slugs(self._docs_dir) | get_quarantined_slugs(
            self._docs_dir.parent / "regeneration_queue.json")
        return hidden & live

    def probation_ratio(self) -> Optional[float]:
        total = self._post_count()
        if not total:
            return None
        return len(self.hidden_slugs()) / total

    def domain_age_summary(self) -> str:
        age = self._domain_age_days()
        reason = self.block_reason()
        ratio = self.probation_ratio()
        return (
            f"Domain age      : {age if age is not None else 'unknown'} days\n"
            f"Hold            : {'ON' if self.on_hold() else 'off'}\n"
            f"Hidden (noindex): {'n/a' if ratio is None else f'{ratio:.0%}'}"
            f" (max {self.max_probation_ratio():.0%})\n"
            f"Last 7 days     : {self.week_count()}/{self.weekly_limit()}\n"
            f"Today           : {self.today_count()}/{self.effective_limit()}\n"
            f"Can publish     : {'Yes' if reason is None else 'No — ' + reason}"
        )

    # ── Private ────────────────────────────────────────────────────────────
    def _iter_posts(self):
        if not self._docs_dir.exists():
            return
        for post_dir in self._docs_dir.iterdir():
            if not post_dir.is_dir() or post_dir.name in _SKIP_DIRS:
                continue
            pj = post_dir / "post.json"
            if pj.exists():
                yield pj

    def _post_count(self) -> int:
        return sum(1 for _ in self._iter_posts())

    def _publish_dates(self) -> List[date]:
        if self._dates_cache is not None:
            return self._dates_cache
        dates: List[date] = []
        for pj in self._iter_posts():
            try:
                data = json.loads(pj.read_text(encoding="utf-8"))
                md = data.get("monetization_data") or {}
                if isinstance(md, dict) and md.get("date_unreliable"):
                    continue
                raw = data.get("created_at", "")
                part = raw.split("T")[0] if "T" in raw else raw.strip()
                if part:
                    dates.append(date.fromisoformat(part))
            except (json.JSONDecodeError, ValueError, OSError):
                continue
        self._dates_cache = dates
        return dates

    def _domain_age_days(self) -> Optional[int]:
        env_age = os.getenv("DOMAIN_AGE_DAYS", "").strip()
        if env_age.isdigit():
            return int(env_age)
        dates = self._publish_dates()
        return (date.today() - min(dates)).days if dates else None


if __name__ == "__main__":
    print(VelocityController().domain_age_summary())
