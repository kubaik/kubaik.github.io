import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from adsense_fixes import editorial_policy as ep  # noqa: E402


def test_title_rules():
    assert ep.title_problem("Negotiate pay in 2026 with AI proof points")
    assert ep.title_problem("M-Pesa failures cost us 40 hours", "m-pesa-failures-cost-us-40-hours")
    assert ep.title_problem("Observe LLM features 90% faster")
    assert ep.title_problem("NDPR 2026 broke fintech APIs")
    assert ep.title_problem("Backpressure: the silent killer")
    assert ep.title_problem("Idempotency keys for M-Pesa STK push callbacks") is None
    assert ep.title_problem("Postgres 17 logical replication slots", "postgres-17-logical-replication") is None


def test_topic_scope():
    assert not ep.topic_in_scope("Freelance versus full-time remote engineering careers")
    assert ep.topic_in_scope("Reconciling M-Pesa C2B callbacks against settlement reports")


def test_source_domains_excludes_own_and_ugc():
    c = ("[a](https://docs.aws.amazon.com/x) [b](https://www.rfc-editor.org/rfc/rfc9110) "
         "[c](https://medium.com/x) [d](https://kubailabs.com/y/) [e](https://docs.aws.amazon.com/z)")
    assert ep.source_domains(c) == {"docs.aws.amazon.com", "rfc-editor.org"}


def _post(tmp, slug, title, content):
    d = tmp / slug
    d.mkdir()
    (d / "post.json").write_text(json.dumps({"title": title, "content": content}))


def test_probation_and_publish_gate(tmp_path):
    good = ("Body " * 400 + "[a](https://docs.python.org/3/) [b](https://www.postgresql.org/docs/)")
    _post(tmp_path, "pg-advisory-locks", "Postgres advisory locks for job queues", good)
    _post(tmp_path, "thin-one", "Kafka consumer lag basics", "Body " * 400)
    assert ep.probation_slugs(tmp_path) == {"thin-one"}
    assert "primary-source" in ep.publish_problem("Redis streams consumer groups", "redis-streams", "x " * 50, tmp_path)
    assert "career" in ep.publish_problem("Salary negotiation for engineers", "s", good, tmp_path)


def test_probation_attempts_roundtrip(tmp_path):
    f = tmp_path / "attempts.json"
    ep.record_probation_attempts([], {"a": ["e1"], "b": ["e2"]}, f)
    data = ep.record_probation_attempts(["b"], {"a": ["e3"]}, f)
    assert data == {"a": {"attempts": 2, "last_errors": ["e3"],
                          "last_attempt_at": data["a"]["last_attempt_at"]}}
