# Designing agent architectures with a deterministic policy layer

Benchmarks that report capability without describing failure conditions say little about production behavior. Production supplies neither a clean environment nor a patient timeline, and the gap between a demo and a deployed agent is where most incidents live.

## The conventional wisdom, and where it breaks

A common piece of advice about current frontier models runs roughly like this: models are capable enough that the old scaffolding is dead weight. Stop building state machines. Stop writing retry logic. Stop wrapping the model in layers of validation. Give it tools and memory, and let it reason its way through the task. The model *is* the agent.

This is seductive because part of it is true. Tool calling has become reliable enough that a single invocation with a well-described schema usually succeeds; the function-calling documentation for major providers describes the request and response contract in detail ([OpenAI function calling](https://platform.openai.com/docs/guides/function-calling), [Anthropic tool use](https://docs.anthropic.com/en/docs/build-with-claude/tool-use)). Long-context handling is usable rather than a demo trick. Instruction-following under multi-step constraints holds up better than it used to.

The conclusion drawn from that — delete the DAG, delete the hand-rolled retry loop, delete the state machine, ship the raw agent loop — does not follow. The models got better at *reasoning*. They did not get better at being *accountable*. In any system that touches production data, money, or a user's account, accountability is the entire problem. The trap is that the new models make the demo so easy that teams delete the wrong layer: they remove the deterministic boundary along with the redundant prompt scaffolding.

One clarification up front: "deterministic" here means the code path is fixed and reproducible, not that the inputs are. A permission check written as a pure function of role, amount and order state returns the same decision for the same arguments every time. The model's reasoning does not.

## What the standard advice produces

The failure mode is predictable, and it tends to appear weeks into a production deployment rather than on day one.

A typical trajectory: a team builds a customer-support agent on a current frontier model and wires up five tools — `lookup_order`, `issue_refund`, `send_email`, `update_shipping_address`, and `escalate_to_human`. They write a clean agent loop of perhaps 120 lines of Python. It works well in staging.

Then it hits production. A user asks to "cancel my order and refund me." The model calls `lookup_order`, sees the order is already shipped, and decides the right move is a partial refund plus a follow-up email explaining the situation. That is a *reasonable* decision. It is also a decision that the finance team, the refund policy, and an auditor may all disagree with, because partial refunds on shipped orders require manual approval above a threshold.

The model did not hallucinate. It did not call a wrong tool. It made a judgment call inside a policy boundary that existed only in a PDF, not in the code. With the orchestration layer deleted, nothing sits between the model's decision and the `issue_refund` API call.

A related failure is the runaway loop. Give the agent a `search` tool and let it iterate, and under a malformed query a capable model will sometimes retry with variations. Without a hard iteration cap enforced in code, one user request can trigger dozens of tool calls before the context limit forces a stop. Each call resends the accumulated conversation, so both call count and per-call input size grow together. The model is not malfunctioning; it is doing what it was told, and it was not told when to stop in a way it cannot override.

The third common failure is the audit gap. When a regulator or an internal auditor asks why an agent issued a particular refund on a particular date, the answer needs to be a reconstructable trace: which tool was called, with which arguments, under which policy version. A raw agent loop that logs the final message and the tool calls is not sufficient, because the *decision rationale* lives in the model's reasoning, which is non-deterministic and, depending on provider configuration, may not be retained at all. A non-deterministic model call cannot be replayed to produce the same answer. Only the deterministic boundary around it can be replayed.

## A different mental model

The model is a planner, not an executor. Current frontier models are genuinely good at deciding *what* should happen next. They should not be the thing that decides *whether* that action is permitted, *how many times* it may be attempted, or *what record* is kept of it.

The orchestration layer does not disappear; it shrinks and changes shape. In earlier architectures it did two jobs: (1) compensating for weak reasoning by breaking tasks into small, tightly-scoped prompts, and (2) enforcing policy, retries, and audit. Newer models let teams delete job (1) almost entirely. Job (2) becomes *more* important, because the model now makes higher-stakes decisions more autonomously.

So the architecture shifts from "many small prompts, thin policy layer" to "one capable planner, thick policy layer." The thick policy layer is deterministic code. It says: this tool call is allowed for this user role; this refund exceeds the threshold and must be escalated; this loop has run eight times and must terminate; this action must be written to an append-only audit log before it executes, not after.

This is not a return to the old DAG. A DAG hard-codes the sequence of steps. A policy layer does not care about sequence; it cares about *constraints on any sequence the planner chooses*. The planner can be creative because the policy layer is the guardrail, not the prompt.

## A worked example: payments-adjacent agent

The planner is a frontier model. The tools are real. The policy layer is a small Python module that wraps every consequential tool call.

```python
from dataclasses import dataclass
from datetime import datetime, timezone

MAX_REFUND_EUR = 50.00
MAX_TOOL_CALLS = 12

@dataclass
class PolicyDecision:
    allowed: bool
    reason: str

def evaluate_refund(user_role: str, amount_eur: float, order_shipped: bool) -> PolicyDecision:
    if order_shipped and amount_eur > 0:
        return PolicyDecision(False, "shipped_order_refund_requires_manual_review")
    if amount_eur > MAX_REFUND_EUR and user_role != "support_lead":
        return PolicyDecision(False, "refund_above_threshold_requires_lead")
    return PolicyDecision(True, "ok")

def guarded_tool_call(tool_name, args, state):
    state["tool_calls"] += 1
    if state["tool_calls"] > MAX_TOOL_CALLS:
        raise RuntimeError("tool_call_budget_exceeded")

    if tool_name == "issue_refund":
        decision = evaluate_refund(
            user_role=state["user_role"],
            amount_eur=args["amount_eur"],
            order_shipped=args["order_shipped"],
        )
        if not decision.allowed:
            audit_log.write({
                "ts": datetime.now(timezone.utc).isoformat(),
                "event": "refund_blocked",
                "reason": decision.reason,
                "args": args,
            })
            return {"error": decision.reason, "escalate": True}

    audit_log.write({
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": "tool_call",
        "tool": tool_name,
        "args": args,
    })
    return TOOL_REGISTRY[tool_name](**args)
```

Two details matter. First, the shipped-order check runs before the threshold check, so a shipped-order refund is refused regardless of amount or role; the ordering encodes the stricter rule. Second, the refund path writes an audit record before returning, so a blocked attempt is recorded even though no side effect occurred. The planner can still be creative; it just cannot exceed a 50 EUR refund without a lead role, and it cannot refund a shipped order at all without a human in the loop.

The second pattern is the budget cap. A capable model is good enough to keep trying, which means a single ambiguous request can consume a surprising amount of spend. A hard cap enforced outside the model is the only reliable fix.

```javascript
// Node 20 LTS, wrapping the Anthropic SDK call
const MAX_ITERATIONS = 10;
const MAX_WALL_CLOCK_MS = 30_000;

async function runAgent(userMessage, tools, policy) {
  const started = Date.now();
  let iterations = 0;
  const trace = [];

  while (iterations < MAX_ITERATIONS) {
    if (Date.now() - started > MAX_WALL_CLOCK_MS) {
      return { status: "timeout", trace };
    }
    iterations += 1;

    const response = await client.messages.create({
      model: "claude-sonnet-4-5",
      max_tokens: 1024,
      messages: buildMessages(userMessage, trace),
      tools,
    });

    const toolUse = response.content.find((b) => b.type === "tool_use");
    if (!toolUse) {
      return { status: "done", trace, final: response.content };
    }

    const decision = policy.check(toolUse.name, toolUse.input);
    if (!decision.allowed) {
      trace.push({ blocked: toolUse.name, reason: decision.reason });
      return { status: "blocked", trace, reason: decision.reason };
    }

    const result = await tools[toolUse.name](toolUse.input);
    trace.push({ tool: toolUse.name, input: toolUse.input, result });
  }

  return { status: "iteration_cap", trace };
}
```

The 10-iteration and 30-second values are illustrative starting points, not documented defaults; most interactive tasks complete in a handful of iterations, so a cap set this way rarely fires in normal operation while still bounding the tail.

**Illustrative example.** Suppose a normal request takes 3 iterations at 2,000 input tokens each and produces 200 output tokens per iteration. Input tokens total 6,000 and output tokens 600. If a malformed request instead runs to a 10-iteration cap, and input grows by roughly 400 tokens per iteration as the trace accumulates, the input total becomes 2,000 + 2,400 + 2,800 + … + 5,600 = 38,000 tokens — about 6.3 times the normal input volume, before any output tokens. The multiplier is arithmetic, not a measurement; substitute your own per-iteration growth to get your number.

To measure the real multiplier, instrument three things per request: iteration count, total input and output tokens, and wall-clock duration. Emit them as structured logs and compute p50, p95 and p99 for each. The gap between median and p99 iteration count is the tail you are paying for. If p99 is more than three times the median, a cap will pay for itself quickly.

The third pattern is audit. For EU users, GDPR Article 5(2) establishes the accountability principle ([GDPR Article 5](https://gdpr-info.eu/art-5-gdpr/)), and Article 22 restricts solely automated decisions with legal or similarly significant effects ([GDPR Article 22](https://gdpr-info.eu/art-22-gdpr/)). The engineering conclusion follows: if an agent can issue a refund, suspend an account, or reject an application without human review, you need a reconstructable record of *why*, and a documented path to a human. A policy layer that writes a structured event before every consequential tool call provides both.

## When the conventional wisdom is right

The "delete the orchestration layer" position is correct in more cases than the previous section implies, and it is worth steelmanning.

If the agent is read-only, the policy layer is mostly overhead. A research agent that searches a corpus and summarizes findings has no side effects. The worst outcome of a bad decision is a bad answer, which the user will notice and correct. A thin loop with a tool-call budget is genuinely sufficient.

If the agent is internal-only and low-stakes, the same logic applies. An agent that drafts tickets, summarizes incidents, or answers questions from an internal wiki does not need a pre-execution audit log. The cost of a wrong action is low and reversible.

If the agent's tools are themselves idempotent and bounded, the policy layer's job shrinks. A `search` tool that cannot mutate state does not need a pre-call permission check. A `fetch_document` tool with a fixed scope does not need a refund threshold.

The conventional wisdom is also right that *prompt-level* scaffolding should go. Chaining six prompts with hand-written JSON parsers between them is largely obsolete. Newer models handle multi-step reasoning in a single context window, and cutting that chaining removes a class of parsing bugs. When someone says "delete the orchestration layer," they are often right about the *prompt chaining* layer and wrong about the *policy* layer. Those are different layers that got conflated because they were often implemented in the same place.

| Layer | Old role | Current role | Delete it? |
|---|---|---|---|
| Prompt chaining | Compensate for weak reasoning | Mostly unnecessary | Yes, largely |
| Tool schema design | Basic function calling | Critical for reliability | No, more important |
| Policy / permission checks | Minimal | Central | No, expand |
| Retry logic | Model-level retries | Budget and loop caps | No, reframe |
| Audit logging | Optional | Required for consequential actions | No, expand |
| State machine / DAG | Enforce sequence | Rarely needed | Usually yes |

## A decision checklist

The decision rule is blunt: **does any tool the agent can call have a side effect that is hard to reverse, costs money, or affects a user's rights?**

If the answer is no across every tool, run the thin loop. Give the planner tools, cap iterations, cap wall clock, log the final trace, and move on.

If the answer is yes for even one tool, a policy layer is needed, and it is needed before the tool executes, not after. It does not have to be a framework. It can be a single function per consequential tool, as in the Python example. The point is that the check is deterministic code the model cannot reason its way around.

Useful intermediate heuristics:

- **Count state-mutating tools.** Zero: thin loop. One or two: wrap those two and leave the rest unwrapped. More than two, or any tool touching money or user rights: build the policy layer as a first-class module with its own tests and audit sink.
- **Check reversibility.** An action that can be undone with a second API call is cheaper to get wrong than one that cannot. Sort tools by reversibility and wrap from the least reversible end.
- **Check regulatory exposure.** If the system serves EU users and makes decisions with legal or similarly significant effects, GDPR Article 22 imposes a concrete obligation: keep a human in the loop, or be able to explain the decision and offer a path to contest it. That obligation lands on the policy layer, not on the model.
- **Check who can reach the agent.** An agent exposed to untrusted input needs a tighter policy layer than one only reachable by authenticated staff, because prompt injection from retrieved content or user text is a live risk for any tool-using system.

## Common failure modes and objections

**"The model is smart enough to follow the policy if I put it in the system prompt."** Sometimes, most of the time, until it is not. Prompt-level policy is a suggestion. A model under pressure from a persuasive user, an ambiguous request, or a long context will occasionally violate a prompt instruction. A code-level check cannot be talked out of a decision. For low-stakes tools, prompt policy is fine. For refunds and account actions, it is not.

**"A policy layer adds latency."** A permission check and an audit write are sub-millisecond operations. The model call dominates latency. The real latency cost of newer models is longer reasoning traces, not guardrails.

**"This is just bringing back the DAG."** No. A DAG dictates sequence. A policy layer constrains choices. The planner can call tools in any order; it just cannot exceed a budget, violate a permission, or skip the audit write.

**"Compliance has not asked for any of this."** GDPR Article 5(2) already establishes accountability as a principle, and Article 22 already restricts solely automated decisions. Building the audit sink now is a bounded task. Retrofitting it into a live agent loop that has been issuing refunds for months is considerably harder, because it means reconstructing history that was never recorded.

**The policy layer itself becomes the failure.** A policy check that raises an uncaught exception, or an audit sink that blocks on a slow write, can take down the whole agent path. Treat the policy layer as production code: fail closed on permission errors, make the audit write asynchronous with a durable buffer, and test the blocked paths, not just the allowed ones.

## What changes in practice

If teams adopt the planner-plus-policy model instead of the raw-loop model, three things change.

Incident response gets faster. When an agent does something wrong, the question "what did it decide and why" has a deterministic answer in the audit log rather than a probabilistic one in a re-run. Teams stop trying to reproduce non-deterministic model behavior and start reading structured events.

Cost predictability improves. A hard iteration and wall-clock cap turns a variable-cost agent into a bounded-cost one, and removes the long tail of expensive interactions that comes from a model that keeps trying.

The compliance conversation moves from "we think it is fine" to "here is the trace." That is a materially different posture when a regulator or an enterprise customer asks how the system behaves.

The tradeoff is real: the policy layer is code that must be written, tested, and maintained. But it is a bounded, well-understood cost, and it replaces an unbounded, poorly-understood risk. For any agent with consequential tools, that trade is worth making.

## Summary

Frontier models did not make orchestration obsolete. They made one kind obsolete — the prompt-chaining that existed to compensate for weak reasoning — and made another kind more important: the deterministic policy layer that decides what the planner is allowed to do. Teams that delete the wrong layer ship fast and then meet the failure mode in production, usually in the form of an action the model was never authorized to take.

The right architecture for any agent with consequential tools is a capable planner wrapped in a thin, deterministic policy layer that enforces permissions, caps iterations, and writes an audit record before each action. That layer is tens of lines of code, not a framework. It is the difference between an agent that can be explained to an auditor and one that cannot.

**Next step (30 minutes):** open the module where your agent dispatches tool calls and add a counter that increments on every call and raises past a fixed limit — start with 10. Log the count and the tool name on each call. That one change bounds your worst-case cost and gives you the insertion point for the rest of the policy layer.
