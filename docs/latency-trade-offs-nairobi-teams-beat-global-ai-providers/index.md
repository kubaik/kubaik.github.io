# Latency trade-offs: Nairobi teams beat global AI providers

For users on metered mobile connections, the cost of an AI feature is rarely the model's raw inference speed. It is the sum of compute, bytes transferred, retransmissions, device energy and user patience. Teams that serve these users well treat latency as a design constraint rather than a benchmark target: smaller or fine-tuned models, regional inference, aggressive caching, and a router that knows when to fall back to a large hosted model.

That is not an argument that local inference always wins. It is an argument that the objective function changes when users pay per megabyte and charge their phones from a shared source.

## Why the default assumption misleads

A common starting assumption is that a global provider's sub-100ms p99 is the number to beat. That number usually comes from a specific measurement context: a client inside a well-provisioned cloud region, on unmetered broadband, with a device that can afford to wait. Provider latency figures are typically measured from within or near the provider's network, not from a handset on a mobile network several thousand kilometres away.

When users are elsewhere, two additional costs dominate:

1. **Bandwidth and retransmission cost.** Mobile data is metered in many markets. A verbose response is not just slow to generate; it is more bytes to transmit, and transport behaviour under packet loss means more retransmits. Cost scales with payload size and with how often the connection stalls, not only with round-trip time. RFC 5681 describes the congestion-control behaviour that governs how aggressively a sender backs off after loss, which is why lossy links penalise large payloads disproportionately.

2. **Device and attention cost.** Users on shared chargers or solar power have a fixed daily energy budget. A feature that takes 1.2s per interaction uses more of that budget than one that takes 450ms. Attention is also finite: someone waiting at a bus stop has a window measured in tens of seconds.

Global providers optimise for p99 latency from their data centres because that is what their largest customers measure. That is a legitimate objective. It is simply not the same objective as total cost of interaction for a user on a metered 4G connection.

## A mental model: latency as a tax

Think of inference like ordering food. A centralised provider is a kitchen in another country: the food may be excellent, but the wait and the delivery cost are part of the meal. Regional or local inference is a kitchen next door: a smaller stove and a narrower menu, but the food arrives while the customer is still deciding whether to wait.

The useful framing is that **latency acts as a tax on attention**. Every extra 100ms is a small tax on patience and, on metered connections, on the data budget. The design question is not "how do we minimise latency" but "how do we minimise the total cost of a successful interaction."

### The three levers

| Lever | Centralised provider | Regional or local |
|-------|----------------------|-------------------|
| Model size | Larger models, more parameters | Smaller models, often fine-tuned |
| Infrastructure | Multi-region cloud | On-premises or regional edge |
| Cost model | Pay-per-token, egress billed separately | Fixed hardware plus power and cooling |

None of these levers is free. A smaller model can be less accurate on general benchmarks; fine-tuning on domain data is one way to recover the gap. On-premises hardware carries an upfront cost and an operational burden. The point is to choose deliberately rather than by default.

## A worked example (illustrative)

The figures below are illustrative and chosen to show the arithmetic. Substitute your own measured values before making a decision.

Assume a support chatbot serving 50,000 monthly active users at 20 interactions each: 1,000,000 requests per month.

**Setup A: hosted API in a distant region**
- Measured p99 latency from your users: 1.2s
- Price: $0.0008 per 1K tokens
- Average response: 400 tokens, so $0.0008 × 400 / 1000 = $0.00032 per request
- Monthly compute: 1,000,000 × $0.00032 = $320
- Average response size: 6KB including protocol overhead
- Monthly egress: 1,000,000 × 6KB = 6,000,000KB ≈ 6GB (using 1GB = 1,000,000KB for simplicity)
- At $0.09/GB egress list price: 6 × $0.09 = $0.54

**Setup B: self-hosted on regional GPUs**
- Measured p99 latency from your users: 450ms
- Hardware: 4 GPUs in a colo, amortised at $800/month including power and cooling
- Monthly compute: $800 (fixed at this volume)
- Average response size: 3.2KB with a local CDN edge
- Monthly egress: 3.2GB, negligible if you peer locally

The interesting result is not that one option is cheaper. It is that Setup A's cost scales with usage while Setup B's is largely fixed. At 1M requests/month, Setup B is more expensive on compute. At 10M requests/month, Setup A's compute alone reaches 10 × $320 = $3,200, while Setup B's fixed $800 is unchanged (assuming the hardware still has headroom). The break-even point is the number to compute for your own traffic; it depends on your token prices, egress rates and hardware amortisation.

The 750ms latency difference is plausible but should be measured from your users, not inferred from provider documentation.

## How to measure this yourself

Do not trust a table like the one above. Instrument your own system:

1. **Measure client-side latency, not server-side.** Capture time-to-first-token and time-to-last-token as experienced by the device. Server-side p99 will look much better than what users see.
2. **Measure payload size in bytes.** Log the actual response size including headers and framing. This is the number that drives bandwidth cost.
3. **Measure retransmission rate.** On a lossy mobile connection, retransmits can dominate. `mtr` and `tcpdump` on a representative device will show this; the TCP statistics counters in the Linux kernel documentation are a useful cross-check.
4. **Measure abandonment.** Track the fraction of interactions where the user closes the app or navigates away before the response arrives. This is the metric that matters for product outcomes.
5. **Compute total cost of interaction.** For each candidate architecture, sum compute cost per request, bandwidth cost per request, and a proxy for user friction such as abandonment rate × value per interaction.

A simple instrumentation sketch in Python:

```python
# app/metrics.py
import time
import logging

logger = logging.getLogger("ai_metrics")

async def timed_generate(llm, query, sampling_params, user_region):
    start = time.monotonic()
    first_token_at = None
    chunks = []
    async for chunk in llm.generate_stream(query, sampling_params):
        if first_token_at is None:
            first_token_at = time.monotonic()
        chunks.append(chunk)
    end = time.monotonic()
    response = "".join(chunks)
    logger.info(
        "ai_request",
        extra={
            "region": user_region,
            "ttft_ms": int((first_token_at - start) * 1000) if first_token_at else None,
            "total_ms": int((end - start) * 1000),
            "response_bytes": len(response.encode("utf-8")),
        },
    )
    return response
```

Run this for a week, then compare regions. The gap between your best and worst region is the size of the problem you are trying to solve.

## A concrete deployment sketch

The following Terraform and Python illustrate the shape of a regional deployment. Adjust names and paths to your environment.

```hcl
# main.tf
module "ai_inference" {
  source     = "./modules/ai-inference"
  model_path = "models/domain-7b-v3"
  replicas   = 4
  gpu_type   = "nvidia-tesla-t4"
  region     = "af-south-1"
  cdns       = ["cloudflare", "africaonline"]
}
```

```python
# app/ai_service.py
from vllm import LLM, SamplingParams
from fastapi import FastAPI

app = FastAPI()

local_llm = LLM(
    model="domain-7b-v3",
    tensor_parallel_size=1,
    dtype="float16",
    max_num_batched_tokens=2048,
)

@app.post("/chat")
async def chat(query: str, user_id: str):
    try:
        output = local_llm.generate(
            query,
            SamplingParams(temperature=0.7, max_tokens=512),
        )
        return {"response": output.outputs[0].text}
    except RuntimeError:
        # GPU memory pressure or other runtime failure: fall back to hosted model
        return await hosted_fallback.chat(query, user_id)
```

Two notes on the code. First, catch a specific exception type rather than string-matching an error message; message text is not a stable API. Second, `max_num_batched_tokens` controls how many tokens are batched before the scheduler runs. Set too high, it increases time-to-first-token for the earliest request in the batch; too low, it reduces throughput. The right value is workload-dependent and should be tuned against your own latency and throughput measurements.

## Common misconceptions

### 1. "Smaller models are always less accurate."

Accuracy depends on the data and the task, not only on parameter count. A small model fine-tuned on domain text — court rulings, local news, government transcripts — can outperform a much larger general-purpose model on that domain. The way to know is to build a held-out evaluation set from your own domain and measure both models on it.

### 2. "On-premises AI is only for large companies."

The relevant question is break-even volume. If hardware costs $3,200 upfront and $400/month to run, and the hosted alternative costs $320/month at current volume, self-hosting does not pay back until volume grows roughly tenfold. Below that threshold the hosted API is cheaper; above it, the fixed cost is amortised. The decision is arithmetic, not ideology.

### 3. "Edge AI requires exotic hardware."

Consumer and prosumer GPUs are sufficient for 3B–7B models at moderate throughput. The operational challenge is the surrounding system: model versioning, health checks, autoscaling, and a fallback path when the local cluster is saturated.

### 4. "Local inference automatically satisfies data protection requirements."

It does not. Data protection law typically constrains how personal data is collected, stored, transferred and processed, not which physical machine runs the model. Running inference locally can help with data residency, but encryption in transit and at rest, access controls, retention limits and an audit trail are still required. Seek jurisdiction-specific advice rather than assuming locality equals compliance.

## Latency-aware routing

Once a local deployment is working, the next step is routing. A router can direct each request to the cheapest path that meets the user's latency budget:

1. Serve from cache if the query is a known frequent one.
2. Use the local model if the local cluster has capacity.
3. Fall back to a hosted model if the local cluster is saturated or unhealthy.

A sketch in Go:

```go
// pkg/ai_router/ai_router.go
package ai_router

import (
	"context"
	"time"
)

type Route string

const (
	RouteCache  Route = "cache"
	RouteLocal  Route = "local"
	RouteHosted Route = "hosted"
)

type User struct {
	Country           string
	BatteryPercent    int
	HistoricalLatency time.Duration
}

type Router struct {
	localLatency  time.Duration
	hostedLatency time.Duration
}

func (r *Router) Route(ctx context.Context, user *User, query string) Route {
	if user.Country == "KE" && user.BatteryPercent < 20 {
		// Prefer cache to minimise radio use on low battery.
		if isCacheable(query) {
			return RouteCache
		}
	}

	if user.HistoricalLatency < 500*time.Millisecond {
		return RouteLocal
	}

	return RouteHosted
}
```

The thresholds are placeholders. The important design property is that the routing decision is explicit and observable: log which route was chosen and why, so you can tune it against real data.

## Caching, and how it goes wrong

Caching is often the single largest latency win, because a cache hit costs roughly one network round-trip instead of a full generation. It is also where subtle bugs live.

A common failure mode is caching a response under a key that omits variables affecting the answer. A query like "What is the transfer fee for 1000 KES?" has a different correct answer depending on destination country, sender account tier and the current fee schedule. If the cache key is only the query text, users in different contexts receive each other's answers.

The fix is to make the cache key a hash of the full input tuple: normalised query, locale, relevant account attributes, and a version identifier for the model and prompt. When any of those change, the key changes and the cache misses cleanly.

```python
# app/cache_service.py
import hashlib
import json
from redis import Redis

redis = Redis(host="redis-edge", port=6379, db=0)

def cache_key(query: str, locale: str, account_tier: str, model_version: str) -> str:
    raw = json.dumps(
        {
            "q": query.strip().lower(),
            "locale": locale,
            "tier": account_tier,
            "model": model_version,
        },
        sort_keys=True,
    )
    return "chat:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

async def cached_chat(query, locale, account_tier, model_version):
    key = cache_key(query, locale, account_tier, model_version)
    cached = redis.get(key)
    if cached:
        return json.loads(cached)

    response = await local_llm.generate(query)
    redis.setex(key, 300, json.dumps({"response": response}))
    return {"response": response}
```

Two things to note. First, the TTL is a policy decision: shorter TTLs reduce staleness risk, longer TTLs reduce cost. Second, the model version is part of the key, so deploying a new model invalidates old entries rather than serving answers from a model you no longer run.

## GPU failure and capacity planning

Local hardware fails. The design question is what happens when it does.

- **Redundancy.** Run more replicas than steady-state traffic requires, so a single failure does not take the service down.
- **Health checks.** Probe the model endpoint, not just the pod. A pod can be running while the model is unresponsive.
- **Fallback.** The router should detect a saturated or unhealthy local cluster and route to a hosted model rather than queueing requests indefinitely.
- **Capacity headroom.** If the local cluster runs at 80% utilisation at peak, a single replica failure pushes it past capacity. Plan for failure, not for average load.

Recovery time depends on your orchestration and health-check intervals. Measure it with deliberate failure injection rather than assuming a number.

## Decision checklist

Use this before committing to a regional or on-premises deployment:

- [ ] You have measured client-side p99 latency for your actual users, not just server-side latency.
- [ ] You have measured average response payload size in bytes.
- [ ] You know your monthly request volume and its growth rate.
- [ ] You have computed break-even volume for self-hosting versus hosted API.
- [ ] You have a held-out evaluation set from your domain to compare model accuracy.
- [ ] You have a fallback path when local capacity is exhausted.
- [ ] You have a cache invalidation strategy that accounts for all input variables.
- [ ] You have a data protection review, not just a locality assumption.
- [ ] You have a plan for hardware failure and a measured recovery time.

If most of these cannot be answered, the deployment is premature regardless of which architecture you choose.

## FAQ

**Why not just use a small hosted model instead of self-hosting?**

A small hosted model is often the right first step. It removes the hardware burden and lets you measure actual traffic before committing capital. Self-hosting becomes worthwhile when volume is high enough that the fixed cost is amortised, or when data residency requirements make hosted inference impractical.

**How do I compare accuracy between a fine-tuned small model and a large hosted model?**

Build a held-out evaluation set from your own domain: real queries with known correct answers, reviewed by someone qualified to judge them. Score both models on the same set. General benchmarks will not tell you which model is better for your users.

**Is self-hosting a compliance requirement?**

Not by itself. Data protection law typically governs how personal data is handled, not where compute runs. Locality can help with residency requirements, but encryption, access control, retention limits and audit logging are still needed. Get jurisdiction-specific advice.

**What is the biggest hidden cost?**

Power and cooling, especially in warm climates. GPUs draw significant power under load, and cooling them in a non-climate-controlled space requires planning. Budget for both before purchasing hardware, and monitor GPU temperatures under sustained load.

**How do I handle model updates without downtime?**

Version your models and include the version in cache keys and routing decisions. Deploy the new version alongside the old, shift traffic gradually, and roll back if quality metrics regress — the same pattern as any other canary deployment.

## Action for the next 30 minutes

Open your AI service's client-side latency instrumentation and pull the p99 for users in Kenya, Uganda and Tanzania over the last 24 hours. If there is no client-side instrumentation, add the `timed_generate` logging shown above and deploy it to 1% of traffic. The TCP behaviour that makes payload size expensive is documented in [RFC 5681](https://www.rfc-editor.org/rfc/rfc5681), and the kernel counters for retransmission are described in the [Linux kernel network documentation](https://docs.kernel.org/networking/index.html); both give you the vocabulary for the numbers you are about to collect. You cannot make an informed architecture decision without that number, and it can be available today.
