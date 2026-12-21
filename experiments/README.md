# Article experiments

Each folder is named after a post slug and contains `experiment.py`: a small,
seeded simulation of the client-side behaviour that post argues about
(retries, idempotency keys, callback handling, reconciliation, minor units,
saga timeouts, settlement, KYC data retention).

* Standard library only, deterministic: identical output on every run and
  Python version (checked in `tests/test_experiments.py`).
* Runs against local mock providers, never a live payment API. Failure rates
  are inputs, printed with every result.
* Each experiment checks the article's claim and exits non-zero if it no longer
  holds; `scripts/run_experiments.py --apply` runs in the site build, embeds the
  output in `docs/<slug>/post.json`, and fails the build on any failure.
* `result.json` records the output hash and the date it last changed, so posts
  are only rewritten when a result actually changes.

Run one: `python experiments/<slug>/experiment.py`
Run all and embed: `python scripts/run_experiments.py --apply`
