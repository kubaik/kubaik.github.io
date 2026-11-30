# Agent access for non-AI engineers

Exposing internal tools to an LLM agent looks simple until it has to survive real traffic. The failures are usually semantic rather than structural: a 200 OK response that did the wrong thing. This article covers what backend, frontend, data and SRE engineers need to build so that agents can call internal code without breaking it.

## The problem in one paragraph

An agent is not a microservice. A microservice is deterministic given its inputs; an agent is a stochastic policy over whatever tool space you expose. Internal tooling that brokers agent access safely usually has three parts: a policy layer that decides what an agent may do, a typed tool interface that makes every agent action inspectable, and a sandbox that limits blast radius when the model produces a plausible but wrong parameter. The classic failure mode when these are missing is an agent writing to production because the tool schema said `environment: string` instead of an enum. This article explains why "just call the API" does not work for agents, and what to build instead.

## Why the microservice analogy breaks

Engineers tend to treat an LLM agent like any other client, because the interface looks similar: you send JSON, you get JSON back. Three properties of the caller break that assumption.

**Argument validation is not optional.** When a human calls `POST /orders`, they read the schema. When an agent calls it, the model samples from a distribution over plausible arguments. A field typed as `string` in your OpenAPI spec is, to the model, a suggestion. A common failure: the schema says `quantity: integer`, the model emits `quantity: 3.0` because JSON numbers do not distinguish integer from float, and a strict Pydantic model raises `ValidationError: Input should be a valid integer, got a number with a fractional part`. That is a 400 the agent will retry, sometimes in a loop, sometimes with the same value.

**Idempotency is a different problem.** Humans click once. Agents retry. If an internal tool does not carry an idempotency key derived from the agent's reasoning step, a transient 503 becomes three refunds. The idempotency-key pattern is documented in the [Stripe API reference](https://docs.stripe.com/api/idempotent_requests); agents make it mandatory rather than nice-to-have.

**Observability does not transfer.** A trace of a normal request shows spans for HTTP calls and database queries. A trace of an agent request shows a reasoning chain, tool calls and tool results, and the interesting failures are semantic: the agent picked the wrong tool, or picked the right tool with a plausible-but-wrong argument. Standard dashboards show a 200 OK and tell you nothing about whether the action was correct.

All three problems are solvable with ordinary backend engineering — typed schemas, idempotency keys, structured logging — but only if you stop thinking of the agent as a client and start thinking of it as an untrusted caller with a fluent but unreliable understanding of your API.

## The mental model

Think of it like a database driver exposed to a SQL generator you did not write. You would not hand a generated query string to a driver and hope. You would parameterize, set a statement timeout, and run it against a read replica first. The agent is the SQL generator; your internal tool is the driver.

That analogy gives four concrete design rules:

1. **Parameterize everything.** Every agent-facing tool takes typed, validated arguments. No free-form `payload: object`. Where you need flexibility, use a discriminated union (Pydantic's `Field(discriminator=...)` or a TypeScript discriminated union) so the model has to pick from a closed set.

2. **Set a statement timeout.** Agents loop. Every tool call gets a wall-clock budget — for example 5 seconds for a read and 30 seconds for a write, hard-killed after that. These figures are illustrative starting points, not defaults from any framework; tune them to your own latency profile. This is the single highest-value guardrail and the one teams skip most often.

3. **Run against a replica first.** For any tool that mutates state, give the agent a dry-run mode that returns what *would* happen. Most agent frameworks support a two-phase call pattern where the model can inspect the dry-run result before committing.

4. **Log the query, not just the result.** You need the exact arguments the model produced, not just the outcome, because the interesting bug is "the model picked `region: 'us-east-1'` when the user meant `eu-west-1'`" — a semantic error that a 200 response hides.

Here is what rule 1 looks like as a minimal Python tool definition using Pydantic v2:

```python
from enum import Enum
from pydantic import BaseModel, Field, field_validator
from typing import Literal
from decimal import Decimal

class Region(str, Enum):
    us_east_1 = "us-east-1"
    eu_west_1 = "eu-west-1"
    ap_southeast_1 = "ap-southeast-1"

class RefundRequest(BaseModel):
    order_id: str = Field(pattern=r"^ord_[A-Za-z0-9]{16}$")
    amount: Decimal = Field(gt=0, le=Decimal("10000"))
    currency: Literal["USD", "EUR", "SGD"]
    region: Region
    idempotency_key: str = Field(min_length=16, max_length=64)
    dry_run: bool = True

    @field_validator("amount")
    @classmethod
    def quantize(cls, v: Decimal) -> Decimal:
        return v.quantize(Decimal("0.01"))
```

The `dry_run: bool = True` default is the important line. A model that forgets to set it still cannot issue a real refund. The `Region` enum means the model cannot invent a region that does not exist. The regex on `order_id` catches the common hallucination where the model produces `ord_123` because it pattern-matched from the prompt instead of from a real lookup. See the [Pydantic v2 model documentation](https://docs.pydantic.dev/latest/concepts/models/) for the field and validator semantics used here.

## Worked example: a deploy tool

Consider an internal "deploy service" tool. The naive version exposes `deploy(service: str, version: str, environment: str)`. Once an agent has access, three failure shapes recur:

- The agent deploys `service: "api"` to `environment: "prod"` when the user asked for staging, because "prod" appeared earlier in the conversation context.
- The agent retries a failed deploy three times, and the third retry succeeds against a partially-deployed state, leaving two versions running.
- The agent passes `version: "latest"`, which the tool accepts, and which silently resolves to whatever tag was pushed most recently — including from a feature branch.

The fix is not a better prompt. It is a tool that makes these failures structurally impossible:

```javascript
// Node.js, using zod for runtime validation
import { z } from "zod";

const DeployArgs = z.object({
  service: z.enum(["api", "worker", "web"]),
  version: z.string().regex(/^v\d+\.\d+\.\d+-[0-9a-f]{7}$/), // git SHA required
  environment: z.enum(["staging", "prod"]),
  confirmation: z.literal("CONFIRM_DEPLOY"), // model must echo this
  idempotency_key: z.string().uuid(),
});

export async function deploy(rawArgs) {
  const args = DeployArgs.parse(rawArgs); // throws on any mismatch
  if (args.environment === "prod") {
    await requireApproval(args); // human-in-the-loop via Slack
  }
  return runDeploy(args);
}
```

Three things changed. The `version` regex rejects `latest` and any tag that is not a full semver plus git SHA, so the model cannot pass a branch name. The `confirmation` literal is a speed bump: the model has to produce an exact string, which reduces (not eliminates) accidental prod deploys. And `requireApproval` makes prod deploys asynchronous with a human in the loop, which is the only reliable guardrail for irreversible actions. The validation semantics behind `z.enum` and `z.literal` are documented in the [zod documentation](https://zod.dev/).

The trade-off is consistent across teams that adopt this pattern: the agent's success rate on the *first* attempt drops, because the model now has to produce valid arguments, but the rate of *dangerous* actions drops sharply. That trade is almost always correct for internal tools.

## Measuring the trade-off in your own system

No published benchmark answers whether the trade-off is worth it for your tools; the numbers depend on your schemas, your model and your prompt. Measure it yourself. Instrument three counters per tool:

- `tool_calls_total` — every invocation.
- `tool_calls_validation_failed_total` — invocations rejected by the schema.
- `tool_calls_irreversible_total` — writes that passed every guardrail and changed state.

First-attempt success rate is `1 - validation_failed/total`. The dangerous-action rate requires a review step: sample irreversible calls weekly, have a reviewer mark each correct or incorrect, and divide incorrect by sampled. These are ordinary Prometheus counters; the review step is the expensive part, which is why replayable traces (below) matter. Run the comparison for two weeks before and two weeks after adding a guardrail, and compare the same tools, not the whole surface.

## How this connects to systems you already run

If you have built an internal API gateway, you already know most of this. The agent is a client with unusual properties:

- **Rate limiting** — same as any untrusted client. Agents burst. A token bucket per agent session is a reasonable shape.
- **Circuit breakers** — same. If a downstream tool fails repeatedly in a short window, stop calling it and return a structured error the agent can reason about.
- **Schema registries** — same idea as a registry for event schemas, but for tool definitions. Version your tool schemas; when you change one, agents running against the old version should fail loudly, not silently.
- **Audit logs** — same as any compliance-relevant write. Log the agent ID, the reasoning trace ID, the arguments and the outcome. Retention depends on your regulator and contract; 90 days is a common internal baseline, not a legal requirement.

The new thing is that the *caller* is non-deterministic, which means your error messages are now part of the interface. A `400 Bad Request` with a stack trace teaches the agent nothing. A `400` with `{"error": "invalid_region", "allowed": ["us-east-1", "eu-west-1"], "hint": "region must match the customer's data residency"}` lets the agent self-correct on the next turn. This is the same principle as good API design for humans, but the cost of a bad error message is now measured in retry loops rather than support tickets.

## Common misconceptions

**"This needs a dedicated ML platform team."** It does not. The work is backend engineering: schemas, validation, idempotency, observability. A small team of senior backend engineers can build the initial broker. The ML expertise required is narrow — understanding that models hallucinate plausible arguments — not understanding attention mechanisms.

**"The agent will figure out the right tool."** It will, if your tool descriptions are written like API documentation for a very literal reader. "Deploy a service to an environment" is worse than "Deploy a versioned build (git SHA required) of a service to staging or prod. Prod requires human approval." Description quality is a bigger lever than model choice in most internal-tool settings.

**"Guardrails can be added later."** They cannot, because the incident that makes you want guardrails is the incident that already wrote to prod. Add the `dry_run` default and the `confirmation` literal on day one. They cost an hour.

**"Structured output means we are safe."** Structured output guarantees the *shape* is valid. It does not guarantee the *values* are correct. A perfectly typed `region: "us-east-1"` is still wrong if the customer is in Frankfurt.

**"A bigger model will fix it."** Bigger models hallucinate fewer arguments but not zero, and they cost more per call. The guardrail work is orthogonal to model choice, and it is the part you control.

## Failure-mode analysis

Guardrails fail in predictable ways. Walking through the failure modes is more useful than memorizing the guardrail list.

**The default that never applies.** A tool ships with `dry_run: bool = True`, but the broker's wrapper constructs arguments explicitly and sets `dry_run=False` unconditionally, because a developer was debugging. The default never applies. *Detection:* assert in tests that a call with no explicit `dry_run` produces a dry run. *Fix:* make the wrapper pass through only caller-supplied fields.

**The confirmation that becomes boilerplate.** The model learns to always emit `confirmation: "CONFIRM_DEPLOY"` because the tool description says it must. The literal stops being a speed bump. *Detection:* track how often the literal appears in calls that also fail semantic validation; a high correlation suggests the model is echoing without reasoning. *Fix:* rotate the literal per session and include it in the tool description at call time, so it cannot be memorized across sessions.

**Retry amplification.** A tool times out client-side but succeeds server-side. The agent retries with a new idempotency key because the key is generated per attempt rather than per reasoning step. Two deploys happen. *Detection:* compare server-side write counts to client-side call counts per session. *Fix:* derive the idempotency key from `(session_id, reasoning_step_index, tool_name)` and never regenerate it on retry.

**Policy drift.** A rules engine rejects writes to regions outside the customer's contract. Six months later a new region is added to the enum but not to the policy file, so the policy silently allows it. *Detection:* a test that enumerates every enum value and asserts the policy has an explicit decision for each. *Fix:* generate the policy's allowed set from the same source as the enum.

**Traces you cannot replay.** Traces store the result but not the exact tool version, so a replay against current code produces different behavior and the investigation stalls. *Detection:* a nightly job that replays yesterday's traces against the recorded tool version and diffs the outcomes. *Fix:* store a tool-version hash alongside every turn.

## Advanced patterns, once the basics hold

**Per-agent capability tokens.** Instead of one tool surface, issue scoped tokens per agent session. A "read-only analytics" agent gets tokens that can call `query_metrics` but not `deploy`. This is the same principle as workload identity for service accounts, applied to agents. Implementation is usually a signed JWT with a `tools` claim, validated at the broker; see [RFC 7519](https://www.rfc-editor.org/rfc/rfc7519) for the token format and the [OAuth 2.0 security best current practice](https://www.rfc-editor.org/rfc/rfc9700) for the surrounding constraints.

**Semantic argument validation.** Beyond types, validate *meaning*. If `region: "eu-west-1"` but the customer's contract says data must stay in `ap-southeast-1`, reject. This is a rules engine, not an ML problem, and it catches the class of errors that typed schemas miss. A common implementation is a small policy file evaluated per tool call, using a policy engine such as [Open Policy Agent](https://www.openpolicyagent.org/docs/latest/) or a hand-rolled rule set.

**Replayable traces.** Store the full agent turn — prompt, tool calls, arguments, results, tool version — in a queryable store. Postgres with a JSONB column works at internal-tool scale. When an agent does something surprising, you can replay the exact sequence against a fixed tool version and see whether the model or the tool changed. This is the agent equivalent of a write-ahead log, and it is what turns "the agent did something weird" into a debuggable incident.

*Illustrative capacity calculation.* Assume 40 engineers, 200 agent sessions per day, 5 tool calls per session, and 1 turn per call: 200 × 5 × 1 = 1,000 turns per day, about 30,000 rows per month. A single Postgres instance with a BRIN index on the timestamp column handles that without tuning. A vector database or data lake is not required at this scale. These inputs are assumptions for the arithmetic, not measured figures; substitute your own.

## Quick reference

| Concern | Guardrail | Where it lives |
|---|---|---|
| Invalid arguments | Typed schema (Pydantic v2 / zod) | Tool definition |
| Hallucinated values | Enums, regex patterns, discriminated unions | Tool definition |
| Accidental writes | `dry_run: bool = True` default | Tool definition |
| Irreversible actions | Human approval, confirmation literal | Broker |
| Retry storms | Idempotency key, circuit breaker | Broker |
| Runaway loops | Wall-clock budget | Broker |
| Semantic errors | Policy rules (OPA or hand-rolled) | Broker |
| Debugging | Replayable traces in Postgres JSONB | Storage |
| Scope creep | Per-session capability tokens (JWT) | Auth layer |

## FAQ

**How do you stop an agent from calling a destructive tool by accident?**
Make the destructive path require an explicit, hard-to-hallucinate confirmation — a literal string the model has to echo — plus a human approval step for anything irreversible. Default every mutating tool to `dry_run: True` so the model has to opt in to real execution. This does not eliminate the risk, but it moves the failure from "accidental prod write" to "agent asks for approval," which is a recoverable state.

**Why does an agent keep retrying the same failing tool call?**
Because the error message does not tell it what to do differently. A generic `400 Bad Request` gives the model nothing to work with, so it resamples the same distribution and produces the same invalid argument. Return structured errors with the allowed values, the field that failed, and a hint. Also add a per-tool retry cap and a circuit breaker: after N failures in a window, stop calling and return a terminal error the agent must surface to the user.

**What is the difference between structured output and a validated tool schema?**
Structured output guarantees the JSON shape matches a schema you provided. A validated tool schema additionally checks semantic constraints — enums, regex patterns, numeric ranges, cross-field rules — at the point the tool executes. You want both. Structured output alone will happily produce `region: "us-east-1"` for a Frankfurt customer because the shape is valid; only a semantic validator catches that.

**Is a vector database needed for internal agent tooling?**
Almost certainly not. The storage you need is a trace table — prompt, tool calls, arguments, results, outcome — and Postgres with a JSONB column handles millions of rows fine. Vector databases solve similarity search over embeddings, which is a different problem. Reaching for one before trace replay works is solving the wrong problem first.

## Do this in the next 30 minutes

Open the tool definition for your most dangerous agent-callable function — the one that writes to prod, sends money, or deletes data — and add two things: `dry_run: bool = True` as the default for its arguments, and a `confirmation` literal field that the caller must set to a fixed string. Run your existing agent test suite against it. Any test that starts failing was exercising a path that could have written to prod without approval, and you have just found your first real guardrail gap.
