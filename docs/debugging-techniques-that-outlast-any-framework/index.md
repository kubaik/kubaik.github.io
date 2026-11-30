# Debugging techniques that outlast any framework

## The problem this solves

Debugging advice is usually framework advice wearing a general-sounding hat. "Check your middleware order." "Verify your effect dependencies." "Confirm the ORM isn't issuing an N+1 query." Each of these is useful in its moment and worthless the moment the tool changes. When the stack turns over — language, framework, deployment target — the developer who memorized that advice is back to square one, while the developer who learned how systems fail keeps working.

The techniques below target that durable layer. They assume you already know how to read a stack trace and set a breakpoint. What they address is the harder case: a bug that is real, reproducible only sometimes, and accompanied by framework logs that say nothing useful.

## The one-paragraph version

Debugging is the process of reducing the space of possible explanations until only one survives. Frameworks change which explanations are *likely*; they do not change the underlying categories — state, time, concurrency, boundaries, and data shape. Testing each category deliberately, instead of guessing, works in any language. The techniques below are ordered by how often they pay off, not by how clever they are.

## Two skills that get conflated

The confusion underneath most bad debugging advice is that two different skills get treated as one:

1. **Knowing where bugs hide in a specific tool.** Fast to learn, fast to lose.
2. **Knowing how to systematically narrow a hypothesis.** Slow to learn, never expires.

A concrete illustration: a developer whose entire experience is single-page app frameworks may reach for the browser devtools network tab as a reflex. Move them to a backend service and the reflex is useless, because the instrument is gone. The instrument was never the skill. The skill was "observe the actual bytes crossing the boundary." That skill transfers; the network tab does not.

## The mental model

Treat the system as a pipeline of transformations. A request enters, gets parsed, routed, authorized, touches state, gets serialized, and leaves. A bug is a place where the value you *expect* to flow through diverges from the value that *actually* flows through.

That yields one reliable move: **find the last point where the value was correct and the first point where it was wrong.** The bug lives between them. This is binary search applied to data flow, and it is language-agnostic the same way sorting is.

Everything else is a way of making that divergence observable. Logging makes it observable after the fact. A debugger makes it observable in the moment. A tracer makes it observable across process boundaries. A minimal reproduction makes it observable without the rest of the system interfering.

Here is a decision order, cheapest first:

1. **Can the failure be reproduced deterministically?** If not, that is the first bug to fix. Non-deterministic failures are almost always time, concurrency, external state, or uninitialized values.
2. **Can the failing input be made smaller?** Strip the request down until it is the minimum that still fails.
3. **Can the value be observed at the boundary?** Log or breakpoint the input and output of the suspected function.
4. **Can the failure be bisected in time?** If it used to work, find the change where it stopped. `git bisect` automates this when history is linear enough to bisect; see the [git-bisect documentation](https://git-scm.com/docs/git-bisect).
5. **Can the failure be bisected in space?** If it fails on one machine and not another, diff the environments.

None of these mention a framework. That is the point.

## A worked example

Assume a service returns a user's account balance. A bug report says the balance is sometimes wrong by exactly the amount of a recent transfer: intermittent, off by a specific amount, no crash.

**Step 1: classify the failure.** Intermittent plus a specific numeric discrepancy points at either a race condition or a cache serving stale data. These are different categories, so they get tested separately.

**Step 2: test the cache hypothesis.** Read the value directly from the source of truth, bypassing every cache. If the source is correct and the response is wrong, the cache is the suspect. If both are wrong, the write path is the suspect.

**Step 3: test the race hypothesis.** If reads and writes can interleave, look for a read that lands between the debit and the credit of a transfer. This is the classic non-atomic update: two writes that should have been one transaction.

Here is the shape of the fix, and why it is not framework-specific:

```python
# WRONG: two separate operations, a reader can observe the gap
balance = db.get_balance(user_id)
db.set_balance(user_id, balance - amount)

# RIGHT: one atomic operation, no observable intermediate state
db.execute(
    "UPDATE accounts SET balance = balance - :amount WHERE id = :id",
    {"amount": amount, "id": user_id},
)
```

The first version has a window between the read and the write. Under load, another request reads the old value and writes back a value that ignores the first update. The second version pushes the arithmetic into the database, where it is atomic. The technique — "look for read-modify-write sequences and check whether the intermediate state is observable" — is identical in every language with a database behind it. The syntax is not the lesson.

Note the second version is only atomic as a single statement under the default isolation level of most relational databases; the SQL standard defines isolation levels and the anomalies they permit in [ISO/IEC 9075](https://www.iso.org/standard/76583.html), and PostgreSQL's behavior is documented in its [transaction isolation page](https://www.postgresql.org/docs/current/transaction-iso.html). If the update spans multiple statements, wrap them in an explicit transaction and confirm the isolation level you actually get.

### The same pattern as a security bug

A read-modify-write on a balance is a correctness bug. The same pattern applied to an authorization check is a vulnerability. If a request reads a user's role and a separate request changes it, the window is a privilege-escalation path. The debugging instinct ("find the observable intermediate state") and the security instinct ("find the time-of-check-to-time-of-use gap") are the same instinct. The weakness class is catalogued as CWE-367 in the [MITRE CWE database](https://cwe.mitre.org/data/definitions/367.html). Treating them as separate disciplines is how teams fix the same class of bug twice.

### How to confirm the race rather than assume it

Instrumentation is what turns a hypothesis into a finding. Two cheap approaches:

- **Log with ordering information.** Emit a monotonic counter or high-resolution timestamp alongside the read and the write. If two reads of the same value appear before either write completes, the window is real.
- **Force the interleaving.** In a test, insert a deliberate delay between the read and the write, then issue a concurrent update. If the stale value is written back, the race is confirmed without needing production load.

What to compare: the value read, the value written, and the value subsequently read by a fresh request. If the third does not reflect the second, the intermediate state was observable.

## Instrumentation: what to measure and how

The recurring failure is not "not enough logs" but "logs in the wrong place." A useful diagnostic log records a value at a boundary. A hundred logs inside a function are worth less than one at its input and one at its output.

To make the last-correct/first-wrong search mechanical, record for each boundary crossing:

- the boundary identifier (which function, which service hop),
- the value itself, in a form you can diff,
- a correlation identifier that ties the crossing to a single request,
- a timestamp from a monotonic clock, not wall-clock time.

Then the search is a diff: sort crossings by correlation identifier, find the first entry whose value is wrong, and the previous entry is your last-correct point. This is the same procedure whether the boundaries are function calls, HTTP hops, or queue messages.

### Measuring whether the instrumentation helps

Instrumentation is itself a change, so measure it rather than assume it. A workable procedure:

1. Pick a sample of recently resolved bugs and record, for each, the wall-clock time from "bug reported" to "cause identified."
2. Add boundary logs and correlation IDs to the three services or modules involved in the most incidents.
3. Repeat the measurement on the next comparable sample.

Compare the medians of the two samples, not the means — a single outlier bug can dominate a mean. Report the sample sizes alongside the medians so the comparison is honest about its power. This is arithmetic from your own records, not a benchmark from elsewhere, and it is the only way to know whether the extra log volume is paying for itself.

### Illustrative example: log volume trade-off

*The following numbers are illustrative, not measured.*

Suppose a service handles 200 requests per second and you add two boundary log lines per request, each about 200 bytes. That is 400 lines per second, or 80,000 bytes per second — roughly 6.9 GB per day of raw log volume before indexing overhead. At that rate, a 30-day retention window implies about 207 GB of storage. If your logging backend charges per indexed byte, the cost of instrumentation is a real budget line, which is why boundary logs with structured fields beat verbose free-text logging.

## Common misconceptions, corrected

**"The framework's logging is enough."** Framework logs are optimized for the framework's own diagnostics, not for your data flow. They will report that a request was rejected; they will rarely report which field was the wrong shape. Add boundary logs for your own values.

**"If it can't be reproduced, it can't be debugged."** It can be made reproducible. Non-determinism usually comes from a small set of sources — time, concurrency, external state, uninitialized values — and each has a standard technique: freeze the clock, serialize the access, stub the dependency, initialize explicitly.

**"More logs are better."** More logs are more noise, and noise is what makes the last-correct/first-wrong search expensive. Log at boundaries with the value that crossed.

**"It's probably a framework bug."** Occasionally true, almost never the first thing to check. The base rate favors your code being wrong. Verify the framework's documented behavior before concluding it is broken.

**"Security is a separate review."** The failures that cause incorrect behavior cause vulnerabilities. An unvalidated input that corrupts a calculation is the same unvalidated input that enables injection.

## Advanced moves: change what you can observe

Once the fundamentals are automatic, leverage comes from widening observation rather than sharpening guesses.

**Distributed tracing.** When a request crosses process boundaries, a stack trace stops at the edge. A trace with a correlation ID follows the request across services. The durable part is propagating one identifier through every hop so the path can be reconstructed; the tooling is replaceable. The propagation format is standardized in the [W3C Trace Context specification](https://www.w3.org/TR/trace-context/), which defines the `traceparent` header and its fields — worth reading before hand-rolling your own header.

**Deterministic replay.** If the inputs to a system can be recorded and replayed, a production failure can be debugged offline. Record-and-replay debuggers and request-capture proxies both implement this. The idea is durable; the tool is not.

**Fault injection.** Instead of waiting for a dependency to fail, make it fail on purpose — add latency, return errors, drop packets. This converts "we think it handles failure" into a tested claim, and it is the cheapest way to find bugs that only appear under conditions that are hard to reproduce by hand.

**Differential debugging.** Run the same input through two versions of the system and diff the outputs. This surfaces regressions that pass every test but change behavior users notice.

**Reading the data, not the code.** When code looks correct and behavior is wrong, inspect the stored state. Type mismatches, encoding problems, and stale caches are invisible in source and obvious in data. A surprising share of "impossible" bugs are a field that is a string in one place and a number in another.

## Failure-mode analysis: why debugging stalls

Most debugging sessions that go nowhere fail in one of four recognizable ways. Naming the failure mode tells you which move to make next.

| Stall pattern | Symptom | Corrective move |
|---|---|---|
| Hypothesis lock | You keep re-testing the same theory after it has been falsified | Write down every hypothesis and its test result; move to the next category |
| Instrumentation gap | You cannot see the value at the point of divergence | Add a boundary log or breakpoint at the suspected transformation |
| Scope creep | The reproduction includes half the system | Minimize the input until the failure disappears, then step back one |
| Environment drift | Behavior differs between two machines with "the same" setup | Diff config, versions, and data; bisect in space |

Hypothesis lock is the most expensive because it feels like work. A useful discipline is to keep a written list of hypotheses and mark each one confirmed or eliminated; when the list is empty of live hypotheses, the next move is instrumentation, not another guess.

## Quick reference

| Situation | First move | Durable technique |
|---|---|---|
| Works locally, fails in prod | Diff environments and config | Bisect in space |
| Intermittent, no pattern | Look for time, concurrency, external state | Make it deterministic |
| Wrong value, no crash | Log the value at boundaries | Find last-correct / first-wrong point |
| Used to work, now doesn't | Find the change | Bisect in time (`git bisect`) |
| Crosses services | Follow the request | Correlation ID / tracing |
| Only fails under load | Reproduce the load | Fault injection / concurrency testing |
| Data looks wrong in the UI | Query the source of truth | Inspect stored state, not code |

## FAQ

**How do you debug a bug you can't reproduce?**

Identify which of four sources is causing the non-determinism: time, concurrency, external state, or uninitialized values. Freeze the clock, serialize the concurrent access, stub the external dependency, or initialize explicitly — one at a time — until the failure becomes reproducible. A reliably reproducible bug is a fixable bug.

**Why does code work locally but fail in production?**

The usual causes are environment differences: configuration values, dependency versions, network latency, and data volume. Diff the two environments systematically, starting with configuration and versions. This is bisection in space — find the smallest difference that flips the behavior.

**What is the fastest way to find where a value goes wrong?**

Find the last point in the pipeline where the value is correct and the first point where it is wrong, then log or breakpoint the input and output of the transformation between them. This narrows the search to a single transformation instead of the whole system.

**When should debugging stop and a rewrite begin?**

When no testable hypothesis about the cause can be formed, or when the cost of understanding the existing code exceeds the cost of replacing it. Until then, keep narrowing. A rewrite discards the accumulated knowledge embedded in the current code, so it is a last resort rather than a first instinct.

**Does this advice apply to frontend code, or only backend?**

It applies wherever values move through transformations. In a browser, the boundaries are component props, state updates, and network calls; in a service, they are function calls, database reads, and queue messages. The categories are the same; only the instruments change.

## What to do in the next 30 minutes

Open your current project and locate one function that reads and writes shared state in two separate steps. Insert a log line between the read and the write that prints the value read, the value written, and a monotonic timestamp. Run your test suite or a load test against it. If two reads of the same value appear before either write completes, you have found the class of bug that no framework upgrade will fix.

Debugging outlasts frameworks because it is not about frameworks. It is about search, observation, and reduction, applied with whatever tools the current stack provides. Learn the categories, and every new framework becomes a new place to apply skills you already have.
