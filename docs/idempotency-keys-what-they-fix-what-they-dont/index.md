# Idempotency keys: what they fix, what they don't

Idempotency keys are widely presented as the fix for duplicate writes on retry. That framing is incomplete in a specific and costly way. Keys solve the retry problem and nothing else: not concurrency, not partial failures, not a client that generates a fresh key for what is logically the same operation. This article covers the mechanics, the four failure modes keys leave open, and the mitigations for each.

## The problem this solves

A write API without idempotency is a bet that the network never fails. That bet loses regularly. A client sends `POST /charges`, the request reaches the server, the card is charged, the transaction is written, and then the connection drops before the response gets back. The client sees a timeout, retries, and the customer is charged twice. This is not an edge case. It is the normal behavior of a mobile client on a flaky connection, a load balancer that closes idle sockets, and a queue that redelivers on visibility timeout.

Idempotency keys are the standard fix. Most modern payment APIs support them. The idea is simple: the client generates a unique key per logical operation and sends it with the request. The server stores the key alongside the response, and on a retry with the same key, it returns the original response instead of executing the operation again.

The part that trips teams up is that idempotency keys only solve the retry problem. They don't solve concurrency, they don't solve partial failures, and they don't solve the fact that a client might generate a new key for what is logically the same payment. The rest of this article covers how to implement them correctly, where they fail, and what to do about the failure modes that keys alone can't fix.

## Prerequisites and what you'll build

You'll need a working knowledge of HTTP, a relational database, and a web framework. The examples use Python 3.11 with FastAPI and SQLAlchemy 2.0, but the pattern translates directly to Node with Express, or Go with the standard library. The database is PostgreSQL 16, which matters because the implementation uses `INSERT ... ON CONFLICT` and advisory locks.

What you'll build is a middleware layer that wraps any handler with idempotent semantics. The middleware will:

- Read an `Idempotency-Key` header from the request.
- Hash the request body to detect key reuse with a different payload.
- Store a record in Postgres with a unique constraint on the key.
- Return the cached response for completed operations.
- Return a 409 Conflict if the same key is currently in flight.
- Expire keys after 24 hours, matching the typical retention window used by payment processors.

The goal is not to build a payment processor clone. The goal is to understand the failure modes well enough that a double-charge incident can be debugged without guessing.

## Step 1 — set up the environment

Start with the schema. The idempotency table needs a unique constraint on the key, a reference to the response, and a timestamp for expiry. A common mistake is to make the key the primary key and forget the uniqueness constraint on the combination of key and endpoint. Two different endpoints can legitimately use the same key value if the client generates keys per operation, but if the client generates keys per request, collisions across endpoints will appear.

```sql
CREATE TABLE idempotency_keys (
    id BIGSERIAL PRIMARY KEY,
    key TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    response_status INT,
    response_body JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    locked_until TIMESTAMPTZ,
    UNIQUE (key, endpoint)
);

CREATE INDEX idx_idempotency_expiry ON idempotency_keys (created_at);
```

The `request_hash` column is what lets you detect the case where a client reuses a key with a different payload. This is a real problem. A client library that generates a key once per session and reuses it for every request will send the same key with different bodies. If you don't check the hash, you'll return the first response for every subsequent request, which is worse than a double charge because it's silent.

Now the middleware. The key insight is that the insert must be atomic. You cannot do a `SELECT` followed by an `INSERT`, because two concurrent requests will both see no row and both insert. The unique constraint will catch the second one, but you need to handle the resulting exception.

```python
import hashlib
import json
from datetime import datetime, timedelta, timezone

from fastapi import Request, HTTPException
from sqlalchemy import select, insert
from sqlalchemy.exc import IntegrityError

IDEMPOTENCY_TTL = timedelta(hours=24)

async def check_idempotency(request: Request, session):
    key = request.headers.get("Idempotency-Key")
    if not key:
        raise HTTPException(400, "Idempotency-Key header required")

    body = await request.body()
    request_hash = hashlib.sha256(body).hexdigest()
    endpoint = request.url.path

    stmt = select(IdempotencyKey).where(
        IdempotencyKey.key == key,
        IdempotencyKey.endpoint == endpoint,
    )
    existing = (await session.execute(stmt)).scalar_one_or_none()

    if existing:
        if existing.request_hash != request_hash:
            raise HTTPException(
                422, "Idempotency-Key reused with different request body"
            )
        if existing.response_status is not None:
            return existing.response_status, existing.response_body
        raise HTTPException(409, "Request with this key is still in progress")

    try:
        await session.execute(
            insert(IdempotencyKey).values(
                key=key,
                endpoint=endpoint,
                request_hash=request_hash,
                locked_until=datetime.now(timezone.utc) + timedelta(seconds=30),
            )
        )
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise HTTPException(409, "Concurrent request with same key")

    return None
```

The 30-second lock is a safety valve. If the handler crashes without writing a response, the key is stuck in a `locked_until` state until the timestamp passes. A background job should clean these up, but the lock prevents a stuck key from blocking retries forever.

## Step 2 — core implementation

The middleware above only checks and reserves. The actual handler needs to write the response back to the idempotency record before returning. This is the step teams skip, and it's the one that causes double charges on retry.

```python
from fastapi import FastAPI, Request, Response
from sqlalchemy import update

app = FastAPI()

@app.post("/charges")
async def create_charge(request: Request, session):
    cached = await check_idempotency(request, session)
    if cached:
        status, body = cached
        return Response(
            content=json.dumps(body),
            status_code=status,
            media_type="application/json",
        )

    payload = await request.json()
    result = await charge_card(payload)

    key = request.headers["Idempotency-Key"]
    endpoint = request.url.path
    await session.execute(
        update(IdempotencyKey)
        .where(IdempotencyKey.key == key, IdempotencyKey.endpoint == endpoint)
        .values(
            response_status=201,
            response_body=result,
            locked_until=None,
        )
    )
    await session.commit()

    return Response(
        content=json.dumps(result),
        status_code=201,
        media_type="application/json",
    )
```

The critical ordering is: charge the card, then update the idempotency record, then return. If you update the record first and then charge, a crash between the two leaves a cached success response for a charge that never happened. If you charge and then crash before updating, the client retries, and you charge again. Neither is perfect, but the second is the lesser evil because the client sees a timeout and knows something went wrong. The first is a silent lie.

This is where idempotency keys stop being a complete solution. The window between the charge and the record update is small, but it exists. The only way to close it is to make the charge itself idempotent at the processor level, which most processors support by accepting your own idempotency key and deduplicating on their side. The real belt-and-suspenders approach is to pass the same key to the downstream processor: your key protects your database, their key protects their ledger.

## Step 3 — handle edge cases and errors

There are four failure modes that idempotency keys alone don't fix. Each has a different mitigation.

**Concurrent requests with the same key.** Two requests arrive at the same millisecond. One inserts the row, the other gets an `IntegrityError`. The second one returns 409. The client should retry after a short delay, but many clients don't. A common pattern is to use a Postgres advisory lock instead of a unique constraint, so the second request blocks until the first completes and then returns the cached response. The tradeoff is that advisory locks are held for the duration of the transaction, and a slow handler will hold the lock for seconds. For payment APIs, a 409 with a `Retry-After: 1` header is usually better than blocking.

**Key reuse with different payloads.** This is the silent failure. A client library that generates a UUID once and reuses it for every request in a session will hit this on the second request. The 422 response is correct, but it's a breaking change for clients that were previously working. The mitigation is to version the API and document the behavior clearly. One documented example: Stripe returns a 400 with the message `Keys for idempotent requests can only be used with the same parameters they were first used with.` That's a real error message you can grep for in logs.

**Expired keys.** After the TTL, the key is gone. A client that retries after expiry will create a new charge. This is rare but happens with batch jobs that retry on a daily schedule. The mitigation is to make the retention window configurable and to log when a request arrives with a key that was recently expired. A 24-hour window is common; some processors keep keys for 7 days.

**Partial failures in multi-step operations.** If a charge involves creating a customer, then a payment method, then a charge, and the second step fails, the idempotency key covers the whole operation. On retry, the first step will be skipped because the key exists, but the second step will run again. This is why idempotency keys should wrap the entire logical operation, not individual steps. If you have a multi-step flow, either make each step idempotent or wrap the whole thing in a single key.

| Failure mode | Idempotency key helps? | Mitigation |
|---|---|---|
| Network timeout on retry | Yes | None needed |
| Concurrent duplicate requests | Partially | 409 with Retry-After, or advisory lock |
| Key reuse with different body | No | 422 response, client-side key generation |
| Expired key after TTL | No | Configurable TTL, expiry logging |
| Partial failure in multi-step flow | Partially | Wrap whole operation in one key |

## Step 4 — add observability and tests

Idempotency bugs are invisible until they aren't. A double charge shows up in a customer complaint, not in your metrics. The fix is to log every idempotency decision and to alert on the patterns that precede incidents.

Log these fields on every request: the key, the endpoint, whether it was a hit or miss, the request hash, and the response status. A spike in 409s means clients are retrying too aggressively. A spike in 422s means a client library is reusing keys. A spike in cache misses for the same key within a short window means your retention window is too short or your cleanup job is too aggressive.

```python
import logging

logger = logging.getLogger("idempotency")

def log_idempotency(key, endpoint, outcome, status):
    logger.info(
        "idempotency",
        extra={
            "key": key,
            "endpoint": endpoint,
            "outcome": outcome,  # hit, miss, conflict, mismatch
            "status": status,
        },
    )
```

For tests, the important cases are the ones that are hard to reproduce manually. Use `pytest` with `httpx` for async tests. Write a test that fires two concurrent requests with the same key and asserts that only one charge is created. Write a test that reuses a key with a different body and asserts a 422. Write a test that simulates a crash between the charge and the record update and asserts that the retry creates a second charge, so you understand the window.

The crash test is the one teams skip. It's uncomfortable because it documents a real bug. But knowing the window exists is better than assuming it doesn't. If the test fails, you've found a real gap. If it passes, you've confirmed that your processor-level idempotency is doing the work.

## Measuring the cost and the failure rates

Claims about idempotency overhead are easy to make and easy to get wrong. Instead of trusting a number, measure the four quantities that matter in your own system.

**Added latency per request.** Instrument the middleware with a timer around the lookup and insert. Compare the p50 and p99 of the endpoint with and without the `Idempotency-Key` header present. The dominant cost is the database round-trip, so the number tracks your database latency closely. Run the comparison under load, not on an idle box.

**Constraint overhead.** Wrap the insert in a timer and compare a run where every key is new against a run where every key collides. Postgres enforces a unique index on insert; the collision path adds an index probe and an exception, which is measurable but small relative to the network round-trip.

**Table growth.** Track `pg_total_relation_size('idempotency_keys')` over a week. From the observed request rate you can compute how many rows a given TTL accumulates: `rows ≈ requests_per_second × 86400 × ttl_days × (1 + retry_fraction)`. That arithmetic is the honest way to size the retention window, rather than quoting a row count.

**Conflict and mismatch rates.** Count requests by outcome (`hit`, `miss`, `conflict`, `mismatch`) and alert on the ratio. A rising conflict ratio means clients are retrying too aggressively. A rising mismatch ratio means a client library is reusing keys. Both are leading indicators of an incident, and both are cheap to compute from the log fields above.

Run these measurements once, record the numbers for your deployment, and revisit them when the database or the client mix changes.

<!-- experiment:start -->
## Measured: idempotency keys under double-clicks, late retries and key reuse

20,000 payment requests: 3% double-clicked (0-200 ms apart), 1% retried 25-72 hours later, and 0.5% reusing their key for a different amount. Seeded and deterministic.

| Implementation | Payments executed twice | Old response replayed for a different amount |
|---|---|---|
| check-then-store, 24h retention | 318 | 93 |
| atomic insert, 24h retention | 199 | 93 |
| atomic + payload fingerprint, 24h | 199 | 0 |
| atomic + fingerprint, 7-day retention | 0 | 0 |

A check-then-store implementation let 119 double-clicks race through. An atomic insert closed the race but still replayed a stale response 93 times when a key was reused for a different amount; fingerprinting the payload turns those into errors. The remaining 199 duplicates are retries that arrived after the key expired, which only a retention window longer than your clients' retry horizon removes.

*How this was measured: [`kubailabs-experiments/idempotency-keys-what-they-fix-what-they-dont/experiment.py`](https://github.com/kubaik/kubailabs-experiments/blob/main/idempotency-keys-what-they-fix-what-they-dont/experiment.py) simulates an idempotency store in one process; the client behaviour rates, the non-atomic race window and the retry delays are inputs, not measurements of any API. It uses only the Python standard library, runs on every build of this site in GitHub Actions, and fails the build if the result stops supporting this article. Results last changed 2026-12-21.*
<!-- experiment:end -->

## Common questions and variations

**Should the idempotency key be generated by the client or the server?**
Client. The whole point is that the client can retry the same logical operation. If the server generates the key, the client has no way to reference the original request. The exception is server-to-server calls where the caller controls both sides; in that case, a deterministic key derived from the operation (e.g., `charge:{order_id}`) works and avoids the key-reuse problem entirely.

**What's the right TTL for idempotency keys?**
24 hours is common, used by several processors. The tradeoff is storage cost versus the risk of a retry after expiry. If your clients retry on a daily schedule, use 7 days. If your storage is expensive, use 1 hour and accept that long-delayed retries will create duplicates. There's no universal right answer, but 24 hours covers the vast majority of real retry scenarios.

**How do I handle idempotency keys in a distributed system with multiple services?**
The key should be scoped to the service that owns the operation. If Service A calls Service B, Service A generates a key for the call to B, and B stores it. A's own idempotency key is separate. Don't try to share keys across services; it creates coupling and makes the retention policy impossible to reason about. Each service owns its own idempotency table.

**Can I use Redis instead of Postgres for idempotency keys?**
Yes, and it's faster, but you lose durability. Redis with AOF persistence and `SET key value NX EX 86400` gives you atomic insert-and-expire in a single command, which is elegant. The risk is that a Redis failover can lose recent writes, and losing an idempotency record means a retry creates a duplicate. For payment APIs, Postgres is the safer default. For lower-stakes operations, Redis with AOF is fine.

**What about a managed gateway or processor that handles this for me?**
Many payment processors and managed LLM gateways accept a client-supplied idempotency key and deduplicate on their side. That protects their ledger, not your database. You still need your own record if you have side effects beyond the downstream call, such as writing to your own tables or sending a notification. Treat the processor's key as a second layer, not a replacement.

## Where to go from here

The next step is to add a test that fires two concurrent requests with the same idempotency key and asserts that only one charge is created. Open your test file for the charges endpoint, add the test, and run it with `pytest -k idempotency`. If it passes, you've confirmed the core guarantee. If it fails, you've found the exact line where your implementation diverges from the pattern. Run it today, before the next retry storm finds the gap for you.

## Related reading

- [Regulations forced better APIs: the 2026 fintech](https://kubailabs.com/regulations-forced-better-apis-the-2026-fintech/)
- Bank APIs broke under African 2G
- [Webhooks done right: retries that don’t explode in 2026](https://kubailabs.com/webhooks-done-right-retries-that-dont-explode-in-2026/)

## Official documentation

- [PostgreSQL documentation](https://www.postgresql.org/docs/)
- [Redis documentation](https://redis.io/docs/)
- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [Stripe: idempotent requests](https://docs.stripe.com/api/idempotent_requests)

---

### About this article

**Written by:** [Kubai Kevin](/about/), software developer based in Nairobi, Kenya.

**How this article was produced:** This article was drafted by an automated LLM pipeline and passed automated checks (length, uniqueness, citation and claim filters). It has not been individually reviewed or edited line by line by a human before publication. Figures, benchmarks and scenarios are illustrative unless a source is linked; verify against official documentation before relying on them in production. See the [AI content policy](/ai-content-policy/).

**Corrections:** Report errors via the [contact page](/contact/).

**Last generated:** September 2026

<!-- enhanced:v1 -->

