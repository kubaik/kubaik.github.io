# Why your multi-agent system degraded slowly

## The failure mode in one paragraph

Multi-agent systems rarely degrade because an agent crashes. A quieter pattern is that the messages between agents slowly get heavier: request IDs, trace headers, tags, retry counters and version strings accumulate one justified addition at a time. Agents keep succeeding and the process stays up, so no error-rate alert fires, yet p99 latency climbs while the mean stays flat. This article explains the mechanism, shows the arithmetic, and gives concrete instrumentation to find it.

## Why the failure stays invisible

Engineers expect degradation to announce itself through exceptions, timeouts or CPU saturation. In this pattern the system keeps returning correct results. A typical shape is an orchestrator that fans out to several agents over a message broker using JSON payloads. Each agent is fast and within budget. The orchestrator dispatches to eight agents per request, so every per-message cost is multiplied by eight.

Over months, teams add small fields to the envelope: a request identifier, trace context, agent tags, a retry counter, an agent version. Each addition is individually reasonable. Later, p99 latency has risen sharply while average latency is nearly unchanged, because only the slowest slice of requests is affected. Alerts on averages never fire, and p99 is often not tracked in staging.

The confusion is rooted in instrumentation. Most teams measure agent-level metrics such as CPU, memory, queue depth and error rate. Serialization and network framing between agents are invisible unless explicitly traced. The common error is to conclude that because each agent responds within its usual budget, the whole system is healthy, ignoring that the orchestration layer now adds far more per-request overhead.

## A mental model: the transit network

Treat the multi-agent system as a transit network. Agents are buses, each completing a route in predictable time. The orchestrator schedules routes. The problem is not the buses; it is the growing weight of luggage per rider.

- **Payload size** is the weight of luggage per rider.
- **Serialization overhead** is the time to load and unload luggage at each stop.
- **Network latency** is travel time between stops.
- **Orchestration latency** is the control system coordinating schedules.

A small increase in payload does not break the bus, but it adds time at every stop, and there are eight stops per trip. The buses still run on time. No alarm fires, but riders wait longer. Degradation is gradual, cumulative, and invisible unless transit time between agents is measured, not just time agents spend working.

The key insight: **correctness is preserved while responsiveness degrades, because coordination overhead grows silently.**

## A worked example with visible arithmetic

All figures in this section are illustrative, chosen to make the arithmetic explicit. Substitute your own measurements.

An orchestrator fans out to eight agents per request. Each agent processes a task in about 15 ms; initial p99 latency is about 80 ms. Over three months several small changes accumulate.

1. **Metadata creep.** The request envelope starts at 120 bytes. Added fields: request ID (16 bytes), trace context (32 bytes), agent tags (8 bytes), retry metadata (16 bytes), agent version (4 bytes). Total added is 76 bytes, so the envelope grows from 120 to 196 bytes.

2. **Serialization cost.** Assume, illustratively, a measured cost of 0.02 ms per agent per 100 bytes. At 120 bytes that is 0.02 × 1.2 = 0.024 ms per agent; at 196 bytes it is 0.02 × 1.96 = 0.039 ms. Across eight agents: 0.19 ms versus 0.31 ms, a delta of about 0.12 ms per request.

3. **Network framing.** The broker adds a roughly constant per-message framing cost. At 0.5 ms per message and eight agents, that is 4 ms per request. It does not grow with payload, but it is a fixed tax that is easy to overlook.

4. **Broker queueing.** As payloads grow, broker memory use grows. If the memory limit is untuned, occasional pauses appear. Suppose these add about 2 ms to p99 intermittently.

5. **Orchestrator GC.** In a garbage-collected runtime, larger payloads mean more live objects and longer pauses. Suppose pauses grow from about 1 ms to about 3 ms per cycle.

Summing the payload-scaled deltas: serialization adds about 0.12 ms, GC adds about 2 ms, broker queueing adds about 1 ms. That is a few milliseconds, not hundreds. So where does a large p99 increase come from? Usually from **queueing and retries**, not per-message arithmetic. As memory pressure grows, queueing becomes volatile. The orchestrator sees timeouts on a small percentage of requests and retries them. Retries add load, which increases queueing, which causes more timeouts. p99 balloons while the mean stays low, because only a small fraction of requests is affected.

The lesson is not that metadata is expensive in absolute terms. It is that metadata pushes the system toward a threshold where queueing and retry feedback take over.

## Orchestrator code: baseline and retry variant

A baseline orchestrator using a broker client looks like this:

```python
import asyncio
import json
import nats
from fastapi import FastAPI
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.nats = await nats.connect("nats://localhost:4222")
    yield
    await app.state.nats.close()

app = FastAPI(lifespan=lifespan)

async def call_agent(payload: dict) -> dict:
    subject = f"agent.{payload['agent_id']}"
    response = await app.state.nats.request(subject, json.dumps(payload).encode(), timeout=0.03)
    return json.loads(response.data)

@app.post("/task")
async def process_task(task: dict):
    agents = [f"agent{i}" for i in range(1, 9)]
    tasks = [call_agent({"task": task, "agent_id": agent}) for agent in agents]
    results = await asyncio.gather(*tasks)
    return {"results": results}
```

Note that the connection is created in the lifespan handler rather than at module import, because a top-level `await` outside an async context will not run. The NATS client's `request` method performs a publish and waits for a reply on an inbox subject, which is documented in the [NATS client API](https://docs.nats.io/using-nats/developer/sending/request).

After months, payloads grow and the orchestrator times out on a small percentage of requests. The natural reaction is to add retries:

```python
async def call_agent_with_retry(payload: dict, max_retries=3) -> dict:
    for attempt in range(max_retries):
        try:
            subject = f"agent.{payload['agent_id']}"
            response = await app.state.nats.request(
                subject, json.dumps(payload).encode(), timeout=0.03
            )
            return json.loads(response.data)
        except asyncio.TimeoutError:
            if attempt == max_retries - 1:
                raise
            payload["retry_count"] = attempt + 1
            await asyncio.sleep(0.01 * (attempt + 1))
```

This adds latency variability, and worse, it adds a field to the payload on every retry, so retries themselves enlarge the envelope. If timeouts and backoff are not revisited as payloads grow, retries increase queueing pressure, which increases latency, which triggers more retries. This is the classic retry amplification described in the [AWS Architecture Blog on exponential backoff and jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/), where the recommendation is capped exponential backoff with jitter rather than fixed short timeouts.

## How this connects to known patterns

The problem is a distributed cousin of the N+1 query problem. In a monolith, an N+1 query adds database latency proportional to rows fetched. In a multi-agent system, a fan-out to eight agents multiplies every per-message cost by eight, and retries multiply it again.

It also resembles the thundering herd: when many requests retry simultaneously, the broker is overwhelmed. The difference is that here it is silent, because brokers do not surface serialization or queueing latency by default.

A third familiar pattern is memory growth in long-running services. The growth is not a leak in the classic sense; it is payload size. Each request carries more metadata, broker memory use grows, and GC pauses increase — but the team is watching CPU, not serialization or broker memory, so the correlation is missed.

The key connection: **orchestration overhead is invisible unless measured explicitly.**

## Common misconceptions, corrected

### "If the agents are fast, the system is fast."

Agent speed is necessary but not sufficient. Orchestration overhead — serialization, network framing, queueing, GC pauses — can dwarf agent processing time. Eight agents at 15 ms each can still yield a high p99 if orchestration and queueing dominate.

### "Retries fix timeouts."

Retries can amplify the problem. Each retry increases queueing pressure, which increases latency, which triggers more retries. The fix is not more retries but reducing the need for them: raise timeouts to realistic values, shrink payloads, or fix the underlying bottleneck.

### "Monitoring message rate is enough."

Message rate measures throughput, not latency. A broker can sustain the same rate at very different latencies depending on serialization, queueing and GC overhead. Monitor message latency alongside rate.

### "Payload growth is unavoidable."

It is avoidable with discipline. Prefer compact binary encodings for internal messages, enforce size limits and log or reject oversized payloads, and measure the CPU cost of compression before adopting it.

### "GC pauses are a Python-only problem."

GC pauses occur in any runtime with garbage collection. Node.js has similar issues with large JSON payloads. Python's GC is more visible because it is synchronous and can block the event loop. In both cases, the fix is smaller payloads or a runtime with more predictable latency.

## The advanced layer: broker tuning and encoding

Once payload size and serialization are under control, the next source of degradation is broker queueing and connection handling.

### Tune broker memory and queueing

Brokers have configurable resource limits. If message rate is high and payloads are small, memory use grows slowly; as payloads grow, memory use grows proportionally, and queueing delays rise as the limit approaches. Set an explicit memory limit in the broker configuration. For a NATS server the relevant settings are documented in the [NATS server configuration reference](https://docs.nats.io/running-a-nats-service/configuration), which covers `max_memory`, `max_file` and related limits. Use persistent streams only where durability is required, since persistence adds latency, and monitor disk and memory with alerts well below the limit.

### Switch to a compact binary encoding

JSON is convenient but verbose. Schema-based binary encodings and compact formats such as MessagePack reduce size and serialization time, but the exact gains depend on the schema and data, so measure them. A simple benchmark: serialize a representative payload one thousand times in each format and compare total wall time and byte size. The [MessagePack specification](https://github.com/msgpack/msgpack/blob/master/spec.md) documents the wire format if you need to reason about encoded size.

### Reuse connections

Creating a broker connection per request adds a TCP handshake and protocol setup cost. At high request rates this is wasted work. Reuse a single connection created during application startup, as in the lifespan example above. The NATS client supports reconnect behavior configured at connect time; see the [NATS client documentation](https://docs.nats.io/using-nats/developer/connecting) for options such as reconnect attempts and wait intervals.

### Instrument orchestration overhead explicitly

Tracing attributes latency to serialization, network and broker queueing. A minimal setup with OpenTelemetry looks like this:

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

provider = TracerProvider()
processor = BatchSpanProcessor(OTLPSpanExporter(endpoint="http://otel-collector:4317"))
provider.add_span_processor(processor)
trace.set_tracer_provider(provider)

tracer = trace.get_tracer(__name__)

async def call_agent(payload: dict) -> dict:
    with tracer.start_as_current_span("call_agent") as span:
        body = json.dumps(payload).encode()
        span.set_attribute("payload_size", len(body))
        subject = f"agent.{payload['agent_id']}"
        response = await app.state.nats.request(subject, body, timeout=0.03)
        return json.loads(response.data)
```

The OpenTelemetry Python SDK and its OTLP exporter are documented in the [OpenTelemetry Python instrumentation guide](https://opentelemetry.io/docs/languages/python/instrumentation/). Alert on the metrics that actually matter: broker message latency at the 99th percentile, average and maximum payload size per subject, broker queue depth, and orchestrator GC pause duration.

### Consider a runtime with more predictable latency

For high-throughput systems, a runtime with less GC pressure can reduce latency variability, at the cost of development effort and ecosystem maturity. Measure before committing: run the same workload against two orchestrator implementations and compare p99 latency under sustained load.

## Quick reference

| Problem | Symptom | Root cause | Fix |
|---|---|---|---|
| Payload size growth | p99 rises, agent CPU flat | Added metadata, verbose encoding | Compact encoding, enforce size limits |
| Broker queueing pressure | Intermittent timeouts, memory growth | Memory pressure from larger payloads | Tune broker memory, use persistence carefully |
| Orchestrator GC pauses | High latency variability | Large payloads in a GC runtime | Reduce payload size, change runtime |
| Retry amplification | p99 spikes, retry count rises | Timeouts too low, no backoff | Raise timeouts, add exponential backoff with jitter |
| Connection overhead | Fixed per-request cost | New connection per request | Reuse connections |

## FAQ

### How do I know if degradation is from orchestration overhead?

Check three things: p99 latency, payload size, and broker queue depth. If p99 is rising while agent CPU and memory are flat, orchestration overhead is likely. If payload size has grown over the same period, that is a strong signal. Trace message flow to see where latency is added; often most of it sits in serialization and network layers, not agent processing.

### Should I switch to gRPC instead of JSON-RPC?

Switching transport will not help unless payload growth and broker queueing are also addressed. The real win is smaller payloads with a compact encoding plus a tuned broker. gRPC offers streaming and schema-based encoding, but for request-reply orchestration a compact encoding over the existing broker is often simpler.

### We use Node.js for the orchestrator. Is this the same?

Yes. Node.js has similar issues with large JSON payloads and GC pauses. The fix is the same: reduce payload size, reuse connections, and trace orchestration overhead. The event loop adds per-message overhead that compounds with fan-out.

### We tuned the broker and switched encodings. Why is p99 still high?

Check for retry loops and connection reuse. If the orchestrator retries a small percentage of requests without adjusting timeouts, retry overhead can dominate p99. Verify that broker connections are reused rather than created per request. Then check GC pauses in the orchestrator runtime, which can persist after an encoding change.

### How much latency does a single retry add?

It depends on the timeout and the queueing state. With a 30 ms timeout, the retry costs at least 30 ms plus whatever queueing delay it causes. Under pressure that second cost can be much larger than the first. Retries are a positive feedback loop: the more you retry, the worse latency gets, so raise timeouts or remove the need to retry.

## Do this in the next 30 minutes

Open your orchestrator's request handler and add one line that records the serialized payload size as a metric, tagged by subject or route. Then graph the 99th percentile of that metric over the last 30 days next to your p99 request latency. If payload size has grown while agent latency has not, you have found the start of the failure mode.
