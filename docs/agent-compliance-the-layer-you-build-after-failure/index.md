# Agent compliance: the layer you build after failure

A policy gate that blocks a prohibited tool call is cheap and useful. It is also, on its own, a weak basis for compliance in agent systems, because a large share of compliance-relevant failures involve permitted tool calls made with the wrong context. The argument of this article is that the governance artifact that carries the most weight after a failure is the decision trace: an append-only record of sequence, argument provenance, and policy outcomes that lets an investigator reconstruct what happened without correlating logs by hand.

## The conventional wisdom and where it stops

The standard advice for agent governance is to put a policy engine in front of every tool call, log every decision, require human approval for anything touching production data, and treat the result as sufficient. That advice is responsible in intent and correct for a specific class of failures. It also has a predictable failure mode: the governance layer becomes a tax on every iteration, teams either abandon the project or ship a minimal gate that satisfies a review checklist without preventing the failures that actually occur.

The incomplete assumption is that governance is primarily a *preventive* control. Many compliance-relevant failures in agent systems are discovered after the fact — through a customer complaint, a regulator inquiry, a security review, or an anomaly in a cost or access dashboard. The capability that determines how quickly a team recovers is not the breadth of its approval workflow but the quality of its reconstruction: the ability to answer, within hours, what the agent did, why it did it, what data it touched, and what should have stopped it.

Pre-execution policy is necessary for categorical rules. It is insufficient for context-dependent ones. The sections below explain why, then describe the trace design that closes the gap.

## What the standard advice produces

Following the standard advice literally produces a policy engine, a human-in-the-loop queue, and a logging pipeline. In a typical stack — an agent built on a framework that wraps a hosted chat model behind a FastAPI service — the policy layer looks something like this:

```python
# policy_gate.py — the standard pre-execution check
from fastapi import HTTPException
from pydantic import BaseModel

class ToolCall(BaseModel):
    tool: str
    args: dict
    user_id: str

POLICY = {
    "read_customer_record": {"allowed_roles": ["support", "admin"]},
    "issue_refund": {"allowed_roles": ["admin"], "max_amount": 500},
}

def check_policy(call: ToolCall, role: str):
    rule = POLICY.get(call.tool)
    if not rule:
        raise HTTPException(403, f"tool {call.tool} not governed")
    if role not in rule["allowed_roles"]:
        raise HTTPException(403, "role not permitted")
    if "max_amount" in rule and call.args.get("amount", 0) > rule["max_amount"]:
        raise HTTPException(403, "amount exceeds policy")
    return True
```

This handles the obvious cases: an ungoverned tool, a role that is not permitted, an amount over a limit. It does not handle the cases that most often cause incidents.

**Argument provenance.** The agent calls `read_customer_record` with a `user_id` that belongs to a different tenant because a retrieval step mixed context from a shared vector store. The policy gate sees a permitted tool and a permitted role, and passes. The leak is not in the tool or the role; it is in how the argument was constructed. A gate that evaluates the call in isolation cannot see that.

**Composite actions.** The agent chains three individually permitted calls — `read_customer_record`, `summarize`, `send_email` — and the summary includes personal data that the email tool then sends to an external address. Each call passes policy. The composite action violates data-handling rules. This is a confused-deputy pattern: the agent exercises its own permissions on behalf of a less-privileged input, and a per-call gate has no view of the chain.

The consequence is predictable. The incident surfaces weeks later. If only the final tool call was logged, the team cannot reconstruct the path. If every call was logged but not the retrieval context or the model's inputs, they cannot explain *why* the agent chose that record. The trace that would have helped was never built, because the standard advice focused on stopping actions rather than explaining them.

## Two layers: the brake and the flight recorder

A useful mental model is to separate governance into two layers. The *brake* is pre-execution policy: it stops actions that are categorically prohibited. The *flight recorder* is post-execution reconstruction: it records enough that any decision can be replayed and explained. The common pattern is to invest heavily in the brake and treat the recorder as an infrastructure afterthought. When compliance is a real requirement, the recorder deserves at least as much design attention.

The recorder provides three properties the brake cannot:

1. **Temporal completeness.** It captures the sequence, not just the final state. An investigator can see that the agent retrieved document A, then document B, then synthesized a response combining them. A policy gate sees the synthesis call, not the retrieval chain that fed it.

2. **Argument provenance.** It records not just that `read_customer_record(user_id="cus_123")` was called, but that `cus_123` came from a vector search result with a particular similarity score against a query that included a different tenant's identifier. That is the difference between "the agent read a record" and "the agent read the wrong record because retrieval leaked context."

3. **Counterfactual clarity.** It allows the question, after the fact, of what would have stopped this: a missing policy rule, a retrieval filter, a prompt constraint, or a session-key change. That question is answerable only with the full trace.

The shift is from *preventing* to *reconstructing*. Prevention is probabilistic; something will be missed. Reconstruction is deterministic if the relevant data was logged: the decision can be replayed. The goal is to turn an incident from a multi-week forensic project into a short query.

## A worked example: refund issued against the wrong session

Consider a customer-support agent running as a serverless function with a key-value store for session state and a search index for retrieval. It has access to `get_order`, `issue_refund`, and `send_email`. A compliance-relevant failure occurs when the agent issues a refund against the wrong order because the session key was reused across two concurrent conversations — a race condition in the state store.

With only pre-execution policy and a minimal audit log, the record looks like this:

```json
{"timestamp": "2026-01-15T10:23:41Z", "tool": "issue_refund", "args": {"order_id": "ord_9981", "amount": 120}, "result": "success"}
```

This establishes that a refund happened. It does not establish which conversation triggered it, which user was authenticated, or what the agent's inputs were. Reconstruction requires correlating request IDs, stream records, and application logs — work that spans multiple systems and typically consumes hours of engineering time.

With a decision trace, the record carries the decision context:

```json
{
  "trace_id": "tr_7f3a9c",
  "span": "tool_call",
  "tool": "issue_refund",
  "args": {"order_id": "ord_9981", "amount": 120},
  "provenance": {
    "order_id": {"source": "retrieval", "doc_id": "doc_4412", "score": 0.91},
    "session_id": "sess_abc",
    "authenticated_user": "user_5521",
    "concurrent_session": "sess_xyz",
    "model_input_summary": "User requested refund for order mentioned in previous message."
  },
  "policy_checks": [{"rule": "refund_max_500", "passed": true}],
  "latency_ms": 412
}
```

The reconstruction is now a single query: find traces where `session_id` was shared across distinct `authenticated_user` values. The root cause — session reuse — is visible immediately. The fix is a session key that includes the authenticated user ID, plus a policy rule that rejects tool calls when the session's user does not match the authenticated user.

Note the field named `model_input_summary` rather than `model_reasoning`. A model's chain-of-thought is itself a generated artifact, not a faithful log of computation. It belongs in the trace as one input among several — alongside retrieval scores, tool arguments, and policy results — and should not be treated as ground truth.

### Reasoning about cost with stated assumptions

The cost comparison is arithmetic, not a benchmark. State the assumptions and the conclusion follows.

*Illustrative example.* Assume a forensic process that requires two engineers for four hours each: 8 engineer-hours. At a fully loaded rate of $95/hour, that is 8 × $95 = $760 per incident. Assume a trace query that takes one engineer 15 minutes: 0.25 × $95 = $23.75, roughly $24. The difference is $736 per incident. These rates are assumed, not measured; substitute your own.

The ratio matters more than the dollar figure: time-to-remediation falls from days to hours, which matters when a regulator is asking for a timeline. To produce your own numbers, measure three things: (a) wall-clock time from incident report to root-cause identification, from your incident tracker; (b) the number of engineers involved, from the incident channel; (c) the fully loaded hourly rate your finance team uses for internal chargebacks. Multiply (a) × (b) × (c) for the pre-trace baseline, then repeat after the trace schema is in place. The measurement is cheap, and it replaces intuition with a number you can defend.

## The cases where pre-execution policy is the right answer

Pre-execution policy is not useless. It is exactly right for failures where the action itself is categorically prohibited, regardless of context. If an agent is never allowed to delete a production database, a gate that blocks `drop_table` is correct and sufficient. If a refund above a fixed threshold must always have human approval, a gate is the right control. These are action-level rules, and they are cheap to enforce.

The conventional wisdom is also right about human-in-the-loop for high-stakes, low-frequency actions. If an agent can move money, an approval step is appropriate. The mistake is extending that logic to every action. A support agent that reads customer records thousands of times a day cannot have a human approve each read; the queue becomes the bottleneck and the approvals become rubber stamps, which is worse than no approval because it creates a record of review that did not happen.

Finally, the conventional wisdom is right that governance must be designed rather than accreted. The disagreement is about ordering. Designing the trace schema and query interface first, then deriving policy rules from observed trace data, tends to produce a system that can both prevent and explain. Designing policy rules first and treating logging as an infrastructure concern is why post-incident reconstruction is so often painful.

## Choosing between the two

The decision hinges on two questions: how reversible are the agent's actions, and how sensitive is the data it touches?

| Action reversibility | Data sensitivity | Recommended governance |
|---|---|---|
| Reversible | Low | Pre-execution policy + basic audit log |
| Reversible | High | Pre-execution policy + decision trace |
| Irreversible | Low | Pre-execution policy + human approval for high-impact actions |
| Irreversible | High | Pre-execution policy + decision trace + human approval + replay testing |

For customer-facing agents that touch account data, the answer is usually one of the bottom two rows. In those rows the decision trace is a primary control, not an optional extra.

## Failure modes of the trace itself

A decision trace is not automatically trustworthy. Four failure modes are worth designing against.

**Sampling.** If traces are sampled to control volume — one in ten, say — a compliance-relevant incident is likely to fall in the unsampled portion. Log compliance-relevant paths at 100% and sample only high-volume, low-sensitivity spans. If you must sample, sample deterministically by trace ID so a known incident can be re-requested at full fidelity.

**Mutable storage.** If traces live in a store where application code can modify existing records, the trace is not evidence. Write once, then restrict the application's credentials to append-only. Object stores offer retention and immutability controls that can enforce this at the storage layer; see the [Amazon S3 Object Lock documentation](https://docs.aws.amazon.com/AmazonS3/latest/userguide/object-lock.html) for one implementation of write-once retention.

**Schema drift.** The trace schema will be extended as the agent gains tools. If old records lack fields the query layer expects, reconstruction queries silently return incomplete results. Version the schema and make the query layer fail loudly on unknown versions rather than returning partial rows.

**Stated reasoning treated as fact.** As noted above, a model's chain-of-thought is a generated artifact. A trace that records only the model's narrative of its reasoning, without the retrieval scores, tool arguments, and policy outcomes that surrounded it, will produce confident and wrong post-incident explanations.

## What to instrument

The trace has to be built from whatever the runtime exposes. In practice that means three instrumentation points.

**Model invocations.** Record the request (or a redacted summary), the response, the model identifier, and the token counts. If your provider returns a request identifier, store it so the raw exchange can be retrieved later within the provider's retention window. The [OpenTelemetry semantic conventions for generative AI](https://opentelemetry.io/docs/specs/semconv/gen-ai/) define attribute names for these spans, which keeps the schema portable across vendors.

**Tool calls.** Record the tool name, arguments, result status, and — critically — the provenance of each argument: which retrieval result, which prior tool output, which user message produced it. This is the field most often omitted and the one that answers the most incident questions.

**Policy decisions.** Record every check, including the ones that passed. A trace that only records denials cannot show that a gate was reached and let something through, which is exactly the fact an investigator needs when the question is "why wasn't this blocked?"

For the transport and storage layer, [OpenTelemetry](https://opentelemetry.io/docs/) provides vendor-neutral SDKs and a collector that can fan traces out to multiple backends. A columnar store or a search index is a reasonable destination for the query patterns described here; the choice matters less than the schema.

## Handling personal data in traces

A common objection is that decision traces cannot contain model inputs or retrieval documents because those contain personal data. The trace does not need raw values; it needs enough to reconstruct the decision.

Three techniques cover most cases. First, store a keyed hash of sensitive identifiers and keep the mapping in a separate, access-controlled store, so a trace can be correlated without exposing the value. Second, redact at write time using a deterministic tokenizer, so the same value maps to the same token across a trace and can be followed without being read. Third, store high-sensitivity content in a separate encrypted store with stricter access controls and reference it by pointer from the trace.

These techniques interact with data-protection obligations. Under the [GDPR](https://eur-lex.europa.eu/eli/reg/2016/679/oj), personal data must be processed lawfully and kept no longer than necessary, and data-subject rights such as access and erasure apply to records that identify a person. A trace that stores only keyed hashes and pointers is easier to reconcile with erasure requests than one that embeds raw content. Retention periods should be set deliberately and enforced at the storage layer rather than by application code.

## Common objections

**"Traces are too expensive to store."** Do the arithmetic with your own volume. A trace step with retrieval references, tool arguments, and policy outcomes might be 2–5 KB. An agent that executes 50 steps per conversation and handles 10,000 conversations per day generates 50 × 10,000 × 3 KB ≈ 1.5 GB per day, or roughly 45 GB per month. At an object-storage rate of about $0.023 per GB-month, that is on the order of $1 per month for storage. The real cost is schema design and query tooling, not bytes.

**"The framework doesn't support this."** Most agent frameworks expose callback hooks or event emitters that let you capture steps. If yours does not, wrap the tool-calling interface. The recorder is a cross-cutting concern and should not depend on framework support.

**"We'll add it after we have an incident."** That is the definition of building governance after a failure, which is the premise of this article. The reconstruction layer should exist before it is needed, because the incident will not wait for a schema design. The brake can start minimal; the recorder should be ready.

## A completeness check

Run a tabletop exercise before the first incident. Pick a plausible failure — a refund against the wrong order, a summary containing personal data — and try to answer, using only the trace, four questions: which conversation triggered it, which user was authenticated, what inputs the model saw, and which rule would have blocked it. If any question cannot be answered from the trace alone, the schema has a gap.

This exercise takes about an hour and is far cheaper than discovering the gap during a real inquiry. It also produces a concrete list of schema changes, which is more actionable than a general instruction to "log more."

## Summary

Pre-execution policy catches categorical violations. It does not catch wrong-context actions or composite actions, which are a large share of agent failures. A decision trace that captures sequence, argument provenance, and policy outcomes turns a multi-hour forensic project into a short query. The conventional wisdom is right about action-level rules and human approval for high-stakes actions, and wrong about treating logging as an afterthought. Design the trace schema first, derive policy from it, and treat reconstruction as a primary control.

## Frequently Asked Questions

**What is a compliance-relevant failure in an agent system?**
Any action or outcome that violates a legal, regulatory, or contractual obligation — a data leak, an unauthorized transaction, a failure to honor a deletion request. These are often caused not by a prohibited tool call but by a permitted call with incorrect context, such as the wrong customer record or an unredacted personal-data field. The governance layer that addresses them must capture context, not just actions.

**How can agent decisions be logged without storing personal data?**
Store keyed hashes or tokens instead of raw values, and keep a separate, access-controlled mapping if resolution is needed. Redact at write time with a deterministic tokenizer, or store high-sensitivity content in an encrypted store and reference it by pointer. The trace needs enough to reconstruct the decision path, not the raw data itself.

**Why isn't pre-execution policy enough?**
Pre-execution policy evaluates each tool call in isolation, so it cannot detect composite violations (three permitted calls that together leak data) or argument-provenance errors (a permitted tool called with an argument from the wrong tenant). Policy is necessary for categorical rules and insufficient for context-dependent ones.

**What can be used to build a decision trace?**
OpenTelemetry with custom spans is a common foundation, paired with a storage backend suited to your query patterns. Agent-specific tracing products exist, but a wrapper around the tool-calling interface is often enough. The key is a schema that includes provenance, not just the call and result.

**How do I know the trace is complete enough?**
Run the tabletop exercise described above. If the four questions cannot be answered from the trace alone, the schema has a gap.

## Your next 30 minutes

Open the tool-calling wrapper in your agent and add a single structured log line that captures the provenance of one argument — for example, the document ID and similarity score that produced an `order_id`. Run one conversation, then query the log for that provenance field. If the question "where did this argument come from" can be answered in under a minute, you have the start of a decision trace. If it cannot, you have found the gap that a compliance incident would expose.
