# Designing a personal AI assistant to avoid vendor lock-in

Documentation for personal AI assistants tends to cover the happy path: one model call, a few function hooks, a working demo. Production adds the parts the docs skip — tail latency across chained tools, schema drift when a model changes, and the slow accumulation of vendor-specific assumptions. Designing the assistant as a small distributed system from the first commit keeps those problems replaceable rather than structural.

## Where demo assumptions break in production

Three predictable failure points separate a demo from a working assistant.

**Latency budgets built from single-call numbers.** Published latency figures typically describe a warm model, a single call, and no failures. A real assistant chains several tools — search, lint, diff, test — and each hop has its own tail latency. If seven hops each carry a 200 ms P95, the series alone is 1.4 s before network variance, retries, or tool execution. The arithmetic is worth doing on paper: sum the P95 of every hop, add retry probability multiplied by retry cost, and compare the total to the interactive target.

**Tooling sprawl.** A production assistant usually ends up with an embeddings store, a search engine, a cache, a secrets backend, and a task queue. Sprawl is not inherently a problem. It becomes one when those components are glued together through vendor-specific SDKs instead of narrow contracts, so replacing any single one means touching all of them.

**Lock-in by convenience.** The fastest path to a demo is the vendor SDK, and that SDK tends to wire the prompt format, the embedding model, and the billing model into the same code. Migration later means rewriting prompts, re-embedding the corpus, and re-architecting tooling. The lock-in is rarely one dependency; it is the accumulated assumption that the vendor's shape is your shape.

## The architecture: a graph of replaceable services

A lock-in-resistant assistant is a graph of mostly stateless services connected by open protocols. Each node owns one responsibility — embed, search, lint, diff, commit, test, notify — and the edges are JSON over HTTP or gRPC with explicit schemas. The parts:

- **Embedding service.** Chunks code or text and produces vectors using a local model or a self-hosted inference server. No external embedding API, no key sprawl.
- **Search service.** A vector or hybrid engine holding embeddings plus metadata (file path, language, last commit hash). The engine choice matters less than the fact that it is queried through a client interface you own.
- **Tooling layer.** Each tool is a small service. A linter runs in a container with a memory limit; a diff service computes git diffs and applies them in memory; a commit service signs commits and pushes through a forge's REST API.
- **Orchestrator.** A coordinator that fans requests out to tools, aggregates results, and streams back to the user. It owns the prompt template, retries with exponential backoff, and rate limits.
- **Cache and state.** A shared cache in front of every service for caching, rate limiting, and distributed locks. A stream type in the same store can serve as a task queue, avoiding a third-party SaaS queue.

The property that matters is replaceability. Swapping the inference server changes one container tag. Swapping the search engine means updating one client and re-indexing. No SDK rewrites, no prompt migrations.

## Implementation walkthrough

The example below builds a personal code assistant that answers questions like "What changed in the auth module since last week?" without a vendor API in the request path.

### 1. Define the contract

Use JSON Schema to enforce the boundary between the orchestrator and its callers. The assistant accepts a query and returns tool calls plus a final answer.

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "type": "object",
  "properties": {
    "query": { "type": "string" },
    "tools": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "name": { "type": "string", "enum": ["search", "lint", "diff", "commit", "test"] },
          "args": { "type": "object" }
        },
        "required": ["name", "args"]
      }
    },
    "answer": { "type": "string" }
  },
  "required": ["query", "tools"]
}
```

JSON Schema draft-07 is specified in the [JSON Schema specification](https://json-schema.org/draft-07/json-schema-release-notes).

### 2. Route the query

A lightweight router classifies intent and fans out to the right tool. The snippet uses keyword rules for clarity; a real router would use a small classifier or a model call, but the contract stays the same.

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

class AssistantRequest(BaseModel):
    query: str

def classify_intent(query: str) -> str:
    if query.startswith("diff "):
        return "diff"
    return "search"

@app.post("/assistant")
async def assistant(request: AssistantRequest):
    intent = classify_intent(request.query)

    if intent == "search":
        search_result = await search_code(request.query, limit=5)
        return {
            "tools": [
                {"name": "search",
                 "args": {"query": request.query, "results": search_result}}
            ],
            "answer": f"Found {len(search_result)} matches. Run diff to review."
        }

    if intent == "diff":
        target = request.query[len("diff "):].strip()
        if not target:
            raise HTTPException(status_code=400, detail="Missing path after 'diff'")
        diff_result = await compute_diff(file_path=target, since="2026-04-01")
        return {
            "tools": [{"name": "diff", "args": {"diff": diff_result}}],
            "answer": "Here is the diff since last week."
        }

    raise HTTPException(status_code=400, detail="Unknown intent")
```

The FastAPI request/response model behavior is documented in the [FastAPI documentation](https://fastapi.tiangolo.com/).

### 3. Self-hosted embeddings with a deterministic cache key

A small sentence-transformers model on CPU is enough for many code-retrieval tasks. Cache embeddings to avoid recomputation — but key the cache on a stable digest, not Python's `hash()`, which is randomized per process unless `PYTHONHASHSEED` is fixed.

```python
import hashlib
from sentence_transformers import SentenceTransformer
import redis.asyncio as redis

model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
redis_client = redis.from_url("redis://localhost:6379")

async def embed(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    cache_key = f"embed:{digest}"

    cached = await redis_client.get(cache_key)
    if cached:
        return [float(x) for x in cached.decode().split(",")]

    embedding = model.encode(text).tolist()
    await redis_client.setex(
        cache_key, 60 * 60 * 24 * 7, ",".join(map(str, embedding))
    )
    return embedding
```

`hashlib.sha256` is stable across processes and restarts; see the [Python `hashlib` documentation](https://docs.python.org/3/library/hashlib.html).

### 4. Search through your own client

Index code with metadata and retrieve by keyword or vector similarity. The search service returns file paths and line ranges.

```python
from opensearchpy import AsyncOpenSearch

client = AsyncOpenSearch(
    hosts=[{"host": "localhost", "port": 9200}],
    http_compress=True,
    use_ssl=False,
)

async def search_code(query: str, limit: int = 5):
    body = {
        "size": limit,
        "query": {
            "bool": {
                "must": [
                    {"match": {"content": query}},
                    {"term": {"language": "python"}},
                ]
            }
        },
        "_source": ["file_path", "line_start", "line_end"],
    }
    response = await client.search(index="code_index", body=body)
    return [hit["_source"] for hit in response["hits"]["hits"]]
```

The query DSL used here is OpenSearch's; see the [OpenSearch documentation](https://opensearch.org/docs/latest/).

### 5. Isolate tools in containers

Each tool runs in its own container with a memory limit and a health check. Docker Compose wires them together.

```yaml
services:
  lint:
    image: python:3.11-slim
    command: ["sh", "-c", "pip install --no-cache-dir pylint && pylint --rcfile=/app/.pylintrc /app/src"]
    volumes:
      - ./src:/app/src
      - ./.pylintrc:/app/.pylintrc
    mem_limit: 512m
    cpus: 0.5
    healthcheck:
      test: ["CMD", "pylint", "--version"]
      interval: 30s
      timeout: 10s
      retries: 3
```

The `mem_limit` and `cpus` keys and health-check semantics are documented in the [Docker Compose file reference](https://docs.docker.com/reference/compose-file/).

### 6. Orchestrate with retries, locks, and rate limits

The orchestrator uses a semaphore for rate limiting and retries tools with exponential backoff. Redis provides distributed locks so the same tool does not run twice on the same input.

```python
import asyncio
import httpx
import backoff
from redis.asyncio import Redis

redis = Redis()
semaphore = asyncio.Semaphore(10)

@backoff.on_exception(backoff.expo, Exception, max_tries=3)
async def run_tool(tool_name: str, args: dict):
    lock_key = f"tool:{tool_name}:{args.get('file_path', 'default')}"
    async with semaphore:
        async with redis.lock(lock_key, timeout=60):
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"http://{tool_name}:8000/{tool_name}",
                    json=args,
                    timeout=10.0,
                )
                response.raise_for_status()
                return response.json()
```

`backoff.expo` and `max_tries` are documented in the [backoff project](https://github.com/litl/backoff).

### 7. Stream responses with Server-Sent Events

Stream partial results so users see progress instead of a blank screen.

```python
from fastapi.responses import StreamingResponse
import json

async def stream_response(query: str):
    async def generate():
        yield f"data: {json.dumps({'chunk': 'Thinking...'})}\n\n"
        tools = await plan_tools(query)
        for tool_call in tools:
            result = await run_tool(tool_call["name"], tool_call["args"])
            yield f"data: {json.dumps({'tool': tool_call['name'], 'result': result})}\n\n"
        yield f"data: {json.dumps({'answer': 'Done'})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
```

The `data:` framing and double-newline event terminator are defined in the [HTML Living Standard's server-sent events section](https://html.spec.whatwg.org/multipage/server-sent-events.html).

### 8. Keep the local topology close to production

A file-watching rebuild tool that runs the whole graph locally avoids cloud tunnels and drift between environments. Any equivalent watch mode works; the goal is that the local stack has the same services, ports, and health checks as the deployed one.

## Measure your own latency instead of trusting a table

Benchmark tables from other systems are not evidence about yours. Latency depends on repository size, chunking strategy, cache hit rate, and the hardware actually running the workload. Instrument and measure.

Per request, record:

- Total wall-clock time, split into orchestrator time, each tool call, and model or embedder time.
- Cache hit and miss counts for embeddings and search.
- Retry counts and the reason for each retry.
- Peak resident memory of the orchestrator process.

How to measure:

- For an HTTP endpoint, `curl -w "%{time_total}\n" -o /dev/null <url>` repeated at least 20 times gives a rough distribution. Report the median and the 95th percentile, not the mean. The `-w` variable list is documented in the [curl man page](https://curl.se/docs/manpage.html).
- For in-process functions, wrap them with a timing decorator and log to a structured sink; aggregate with a query rather than reading logs by eye.
- For memory, sample process metrics every few seconds across a full working day, including after an overnight idle period.

Compare the same query set before and after each change. A change that improves the median but worsens the tail is often a regression for an interactive tool.

## Failure modes worth planning for

**Prompt drift when the model changes.** Swapping model servers can change JSON formatting slightly, and an orchestrator that assumes a specific shape receives malformed output. Pin tool output schemas in the contract and validate every response before use.

**Cache stampede on cold starts.** After a quiet period, many users may hit the same uncached key at once. Without request coalescing, the embedder or search service gets hammered. A single-flight layer keyed by cache key ensures only one request computes each value while the rest wait.

**Runtime drift across tools.** If one service runs Python 3.11 and another 3.12, a tool can pass locally and fail in CI. Pin every tool's runtime in a container and add a pre-flight health check that fails the assistant early when any tool is unhealthy.

**Mixed workloads in one Redis instance.** Locks, caches, and queues have very different memory and persistence needs. Splitting them is a common fix, but measure before and after — the benefit depends on access patterns.

**Unbounded memory in long-running orchestrators.** An orchestrator that accumulates tool results in memory will eventually exhaust it. Cap the result buffer and stream results instead of buffering them.

**Thundering herds during tool restarts.** When a tool container restarts, an orchestrator retrying with the same timeout multiplies the load. Circuit breakers backed by shared state let the orchestrator mark a tool unhealthy for a short window after repeated failures.

## Choosing components without locking yourself in

The table compares categories of choice, not specific vendors. The decisive question is whether each component is reachable through an interface you own.

| Decision | Lock-in-resistant option | Lock-in-prone option | Question to ask |
|---|---|---|---|
| Model serving | Self-hosted inference server behind your own HTTP contract | Vendor SDK called from business logic | Can I swap the model by changing one adapter? |
| Embeddings | Local model or self-hosted endpoint, cached locally | Hosted embeddings API called inline | Where is my code text stored? |
| Search | Engine queried through a thin client you own | Vendor search SDK with proprietary query DSL | Can I re-index elsewhere without rewriting callers? |
| Queue | Self-hosted stream or queue | Managed queue tied to one cloud | Does my task volume justify the operational cost? |
| Prompt format | Your own template, validated against a schema | Vendor prompt format baked into code | If the vendor changes the format, how much code changes? |

## When this approach is the wrong choice

The pattern fits teams that own their codebase end to end, need data residency or compliance controls, and can absorb some operational work. It breaks down in three cases.

**No operations capacity.** If nobody can run a search engine, a cache, and containers, maintenance overhead can outpace the savings. Estimate the operational work honestly before committing; a starting assumption of a few hours per week for a small stack, scaling with the number of components, is a reasonable planning figure.

**Dependence on vendor-specific capabilities.** If the workflow depends on tool use with structured outputs, custom fine-tuning, or proprietary retrieval, an open stack will not match out of the box. A reasonable split is to use the vendor for the core model capability while keeping workflows and data contracts vendor-free.

**Global low-latency requirements.** If developers are spread across continents, a single self-hosted stack in one region will not deliver low response times. Edge deployments or a multi-region cache add complexity that may not be worth it for a small team.

## Cost: do the arithmetic on your own numbers

Cost comparisons are only meaningful with your own traffic and hardware prices. The method:

1. Count assistant calls per day and average tokens or characters per call.
2. Measure CPU time per call for embedding and search, and GPU or CPU time for generation.
3. Convert compute time to instance-hours at your provider's published rate, plus storage and egress.
4. Compare against the vendor's published per-token or per-call price at the same volume.

Two factors commonly dominate the result: whether the model runs on hardware already paid for, and cache hit rate. A high hit rate reduces both cost and tail latency, which is why embedding caches with a TTL measured in days rather than hours are often a good default for code that changes less often than it is queried.

## Decision checklist before building

- Can every component be replaced by changing one adapter, without touching business logic?
- Is every tool response validated against a schema before use?
- Is there a single-flight mechanism for expensive cache misses?
- Are tool runtimes pinned in containers, with health checks that fail fast?
- Is the orchestrator's memory bounded, with results streamed rather than buffered?
- Is there a circuit breaker for tools that fail repeatedly?
- Have median and P95 latency been measured for your own query set?
- Has the self-hosted stack been priced against the vendor using your own call volume?

If most answers are yes, the design is on solid ground. If several are no, fix those before adding features.

## FAQ

**How do you avoid vendor lock-in when building an AI assistant?**
Define contracts between components using JSON Schema or Protocol Buffers, and never call a vendor API directly from core logic. Put adapter layers between your contract and any vendor SDK so a swap touches one adapter. Self-host what is reasonably feasible — embeddings, search, and linting are all replaceable.

**Why might self-hosted embeddings be preferable to API-based embeddings?**
Two reasons: data residency and cost predictability. API calls send code text to someone else's servers, which can conflict with GDPR or SOC 2 obligations. Self-hosting keeps data on your infrastructure. On cost, the comparison depends on hardware and volume; compute it with the method above rather than assuming a fixed ratio.

**What is the simplest way to start without cloud costs?**
Run a local model server on a laptop, pull a small model, and put a small HTTP service in front of it. Add a local cache and you have a working assistant with no cloud bill. The trade-off is model quality and speed, both lower than hosted large models.

**How do you handle rate limits and retries in a distributed assistant?**
Use a shared rate limiter with a sliding window, and wrap each tool call in a retry policy with a small maximum attempt count and a per-call timeout. Add a circuit breaker so a tool failing repeatedly is marked unhealthy for a short period, which prevents thundering herds and gives users a clear error instead of a long hang.

## Next 30 minutes

Pick one tool the team already runs daily — a linter, a formatter, or a diff — and wrap it in a container with a memory limit and a health check. Write a JSON Schema for its input and output, and a ten-line HTTP handler that validates both before returning. Run `curl -w "%{time_total}\n" -o /dev/null` against it twenty times and record the median and the 95th percentile. That measurement plus the schema boundary is the smallest unit of a lock-in-resistant assistant.
