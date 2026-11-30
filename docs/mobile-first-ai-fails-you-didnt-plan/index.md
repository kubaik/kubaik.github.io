# Mobile-first AI fails you didn’t plan…

## Why mobile-first AI fails

The default configuration of most AI tutorials is fine right up until it isn't. Tutorials typically assume fast, cheap internet and a GPU on every device. In markets where mobile data is metered and 4G coverage is uneven, those assumptions collapse. An API that returns a 500 kB JSON blob to a React frontend becomes painful when round-trip latency exceeds 300 ms and effective throughput drops below 200 KB/s. On-device models don't rescue the situation when OEMs ship large models to handsets with limited RAM.

The part that trips teams up is rarely the model architecture. It's the network boundary and the device boundary. This article explains why common patterns fail and what to swap in before launch.

## The mental model: two serial bottlenecks

Think of the network and the device as two serial bottlenecks, not one. Every AI feature has to pass through both, and the slowest step defines the ceiling.

- **Network bottleneck:** radio access, middle-mile latency, packet loss, TLS setup.
- **Device bottleneck:** RAM, CPU, thermal throttling, storage I/O, JavaScript parse time.

In a mobile-first market the network is usually the tighter constraint. A 256 kB model running locally might still need to fetch a 128 kB vocabulary file, and that 128 kB is charged against the user's data bundle. The device bottleneck only shows up once the model runs at all; many users never get that far.

Contrast this with a desktop-first market, where the network is wide and cheap and the device is powerful. There the model bottleneck dominates, and teams spend their time on quantization and pruning. In mobile-first markets, tuning quantization is pointless if the app never finishes loading the model.

A useful rule: **optimize the first byte and the last byte before you optimize the middle.** The first byte is what the user waits for before anything renders. The last byte is what the device has to parse and execute. Model accuracy sits in the middle and matters least if the user has already abandoned the flow.

## What to measure before you change anything

The three realities below are the ones teams most often discover only after launch. Each one has a measurement attached, so you can confirm or refute it on your own traffic.

**1. Latency compounds across every hop.** A 100 ms API call inside a single cloud region becomes several hundred milliseconds from a mobile network in another continent, because you add DNS, TCP, TLS, and the last-mile radio. You cannot estimate this from a laptop on office Wi-Fi. Measure it from the actual network:

```bash
curl -w "\nTotal: %{time_total}s\nDNS: %{time_namelookup}s\nTCP: %{time_connect}s\nTLS: %{time_appconnect}s\nFirst byte: %{time_starttransfer}s\nSize: %{size_download} bytes\n" \
  https://api.example.com/embed \
  -H "Content-Type: application/json" \
  -d '{"text": "sample prompt"}'
```

Run this from a tethered phone on the target carrier, not from a CI runner. Repeat it ten times and look at the spread, not the average. The `time_appconnect` minus `time_connect` figure is your TLS cost; if it is large and stable, connection reuse is your cheapest win. The fields and their meanings are documented in the curl manual page ([curl.se](https://curl.se/docs/manpage.html)).

**2. Payload size matters more than model size.** A large JSON response from an embedding API is billed to the user twice: once in time and once in money. To put a number on it, take the response size in kilobytes, divide by 1,024 to get gigabytes, and multiply by the local price per gigabyte. A 500 kB response is roughly 0.000488 GB. At a metered rate of $1.80/GB that is about $0.00088 per request — small per call, but it becomes material when a single user session makes dozens of calls. Instrument response size in your server logs and aggregate it per session.

**3. On-device models often fail silently.** A large model shipped by an OEM may be killed after a few inference steps because the vendor's memory management caps the process. This does not raise a clean error; it usually manifests as a tab crash or a stalled worker. Measure it by logging peak heap usage and catching worker termination events:

```javascript
// Run inside the inference worker
let peak = 0;
const sample = () => {
  if (performance.memory) {
    peak = Math.max(peak, performance.memory.usedJSHeapSize);
  }
};
setInterval(sample, 250);

self.addEventListener('beforeunload', () => {
  navigator.sendBeacon('/telemetry/worker-exit', JSON.stringify({ peak }));
});
```

If `peak` approaches the device's per-tab limit before the model finishes loading, the model will not run reliably regardless of how accurate it is. Note that `performance.memory` is a non-standard, Chromium-only extension; on other engines the guard above simply records nothing, so pair it with a server-side timeout and a visible fallback.

## A worked example: shrinking the network hop

The following walkthrough uses illustrative numbers to show the reasoning. Substitute your own measurements.

**Scenario.** A fintech app serves an AI chat for loan eligibility. The backend runs a sentence-embedding model behind a managed API gateway. The frontend is a React PWA served from a CDN edge in a distant region.

**Step 1 — Baseline.** Measure cold-start latency from a phone on the target carrier using the curl command above. Suppose it returns 1.42 s total, of which 0.41 s is TLS, 0.69 s is gateway cold start, 0.16 s is model inference, and the response is 487 kB.

**Step 2 — Translate to user cost.** 487 kB is 0.000476 GB. At $1.80/GB that is about $0.00086 per request. That is the number to reduce, and the two levers are response size and cold start.

**Step 3 — Compress the response.** Most JSON embedding responses compress extremely well because they are arrays of similar floats. Enable gzip or Brotli at the proxy and confirm with `Accept-Encoding`:

```bash
curl -s -H "Accept-Encoding: br,gzip" -o /dev/null \
  -w "encoded size: %{size_download}\n" https://api.example.com/embed
```

Compare that against the same request without the header. If the ratio is poor, the payload is probably already compressed or is dominated by high-entropy data such as base64-encoded binary. The `Accept-Encoding` header and its negotiation rules are defined in [RFC 9110, Section 12.5.3](https://www.rfc-editor.org/rfc/rfc9110#section-12.5.3).

**Step 4 — Cut cold start.** Move the handler to a runtime with snapshot-based startup and an ARM64 architecture, and keep the model warm with provisioned concurrency for your busiest regions. A minimal configuration looks like this:

```yaml
# serverless.yml
functions:
  embed:
    handler: embed.handler
    runtime: python3.12
    memorySize: 1792
    ephemeralStorageSize: 1024
    snapStart: true
    architecture: arm64
    environment:
      MODEL_PATH: /tmp/model
    package:
      patterns:
        - 'model/**'
        - '!node_modules/**'
```

**Step 5 — Re-measure.** Run the same curl from the same network. If the total drops to roughly 0.49 s and the encoded response to roughly 156 kB, the per-request data cost falls to about $0.00027 and the first meaningful paint moves from around 2.6 s to around 1.1 s — below the point at which users commonly abandon a flow.

The exact figures will differ. The method does not: measure, change one variable, re-measure from the same network.

## Familiar concepts, higher stakes

If you have ever tuned a REST API for high traffic, you already know connection pooling and compression. The same knobs apply here, but a missed optimization costs more because every extra kilobyte is billed and every extra millisecond is felt.

- **Compression.** JSON responses compress heavily because of repeated keys and float formatting. Enable it at the proxy, not in application code, and verify the ratio with curl.
- **Connection reuse.** HTTP/2 and keep-alive let one TLS handshake serve many requests. On high-latency links the handshake is often the single largest fixed cost per new connection.
- **Snapshot startup.** Snapshot-based cold starts cut the initialization phase of a function. The benefit is largest for runtimes that load heavy libraries at import time.
- **Caching.** In desktop-first apps you cache responses in a shared store to cut backend load. In mobile-first apps you cache on the device so the user does not pay for the same bytes twice. A server-side cache still serves the first request; the second request should never leave the phone. Service worker caching behavior is specified in the [Service Workers specification](https://www.w3.org/TR/service-workers/).

The difference is one of degree. In a desktop-first world, compression is a nice-to-have. In a mobile-first world, it is the difference between a user completing the flow and churning.

## Failure modes to design against

**Failure mode 1: shipping a large model over the air.** A multi-gigabyte model download is charged to the user and will not complete on many handsets. Most users will never finish it, and those who do may uninstall after the first failed inference. A better pattern is progressive loading: start with a small distilled model and offer the larger one only when the user explicitly opts in to better accuracy.

**Failure mode 2: quantizing the model but not the tokenizer.** Quantization shrinks the weights, but the tokenizer vocabulary can still be tens of megabytes. If the vocabulary is fetched separately, the user pays for it on every cold start. Ship the tokenizer with the app when the size budget allows, and prune the vocabulary to the languages you actually serve.

**Failure mode 3: assuming edge caching solves cold start.** Edge caching helps repeat users in the same city. It does not help first-time users or users roaming between networks. For those users the cold start is still the bottleneck.

**Failure mode 4: assuming users will wait for better AI.** Users abandon flows based on perceived responsiveness, not on model quality. A slow but accurate model loses to a fast, adequate one. Treat time-to-first-useful-output as a product requirement, not an optimization.

**Failure mode 5: trusting a single latency number.** Averages hide the tail. A median of 400 ms with a p95 of 3 s means one in twenty users waits three seconds. Log percentiles per carrier and per device class, and set your budget against p95, not the mean.

## A decision checklist

Before shipping an AI feature to a mobile-first audience, answer these in writing:

1. What is the measured round-trip latency from the target carrier, not from your office?
2. What is the encoded response size, and what does that cost per request at the local data rate?
3. Does the flow render something useful before the model responds?
4. What is the peak memory of the on-device path, and what is the smallest device you support?
5. What happens when the model fails to load — is there a fallback that still works?
6. Which responses are cached on the device, and for how long?
7. How will you detect a regression in latency or payload size after launch?

## Implementation patterns

**Progressive model loading with fallback.** Load the smallest model first and only escalate when the user asks for it. Always keep a fallback path.

```javascript
// src/workers/model.worker.js
const MODEL_URLS = [
  { url: '/models/distilled-int8.onnx', size: '128 MB', accuracy: 0.82 },
  { url: '/models/full-int4.onnx', size: '420 MB', accuracy: 0.91 },
];

let currentModel = null;

async function loadModel(stage = 0) {
  if (currentModel) return currentModel;
  try {
    const model = await ort.InferenceSession.create(MODEL_URLS[stage].url);
    currentModel = model;
    return model;
  } catch (e) {
    // Fall back to the distilled model if the larger one fails to load.
    if (stage === 1) return loadModel(0);
    throw e;
  }
}
```

The accuracy figures above are illustrative placeholders; replace them with results from your own evaluation set. The `InferenceSession.create` API is documented in the ONNX Runtime JavaScript reference ([onnxruntime.ai](https://onnxruntime.ai/docs/api/js/interfaces/InferenceSession.html)).

**Capping concurrency in constrained regions.** Where capacity is scarce, cap concurrency rather than letting the queue grow unbounded, and route failures to a queue you can inspect.

```yaml
# serverless.yml
functions:
  embed:
    handler: embed.handler
    events:
      - http:
          path: /embed
          method: post
    destinations:
      onFailure:
        type: sqs
        arn: !GetAtt FailuresQueue.Arn
      onSuccess:
        type: sqs
        arn: !GetAtt SuccessQueue.Arn
    reservedConcurrency: 500
    provisionedConcurrency: 100
```

Both `reservedConcurrency` and `provisionedConcurrency` are documented function settings in the AWS Lambda configuration reference ([docs.aws.amazon.com](https://docs.aws.amazon.com/lambda/latest/dg/configuration-concurrency.html)); `destinations` for async invocations are documented separately.

**Pre-fetching model chunks with a service worker.** A service worker can cache model files during idle time so the user does not wait for the download at inference time.

```javascript
// src/sw.js
self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open('model-cache-v1').then((cache) => {
      return cache.addAll([
        '/models/distilled-int8.onnx',
        '/models/tokenizer.json',
      ]);
    })
  );
});

self.addEventListener('fetch', (event) => {
  if (event.request.url.includes('/models/')) {
    event.respondWith(
      caches.match(event.request).then((response) => {
        return response || fetch(event.request);
      })
    );
  }
});
```

Decide which chunks to cache from your own telemetry. If most requests are in one language, cache that tokenizer first. Be aware that the `install` handler fails as a whole if any `addAll` request fails, so a flaky network at install time will leave the cache empty; consider `cache.add` per file with individual error handling if partial caching is acceptable.

## Comparison: where to spend your effort

| Bottleneck | Symptom to look for | Typical fix | How to verify |
|---|---|---|---|
| Cold start | Long first request, fast subsequent ones | Snapshot startup, ARM64, provisioned concurrency | Compare `time_starttransfer` on a cold vs warm call |
| Payload size | Large encoded response, high per-request data cost | Brotli/gzip at the proxy, smaller embedding dimensions | Compare `size_download` with and without `Accept-Encoding` |
| TLS setup | High `time_appconnect` on every new connection | HTTP/2, keep-alive, connection reuse | Diff `time_appconnect` and `time_connect` across calls |
| Tokenizer fetch | Extra request before first inference | Ship tokenizer in the app, prune vocabulary | Count requests before first token is produced |
| Device memory | Worker terminated mid-inference | Smaller model, progressive loading, fallback | Log peak `usedJSHeapSize` per worker |

## FAQ

**Why does the PWA still feel slow after compression and snapshot startup?**
The remaining latency is often on the device: JavaScript parse time and garbage collection. On low-end Android devices, parsing a large response can take hundreds of milliseconds and the collector can pause for more. Measure Total Blocking Time in Lighthouse on a throttled profile; a value above roughly 300 ms on a low-end device is worth investigating. Lighter component trees and smaller bundles help more than server-side changes at this point.

**Should the tokenizer ship with the app or be fetched on demand?**
Ship it with the app when your install-size budget allows, because it removes a round trip before the first inference. Fetch it on demand only when storage is genuinely tight. Either way, prune the vocabulary to the languages you serve; a full multilingual vocabulary is mostly dead weight for a single-language product.

**How do I detect a high-latency network at runtime?**
Use `navigator.connection.effectiveConnectionType` together with `navigator.onLine`. When the effective type is `2g` or `slow-2g`, switch to the smallest model and disable non-critical features. Treat this as a hint, not a guarantee: the Network Information API is not implemented uniformly across browsers, so always keep a server-side timeout as the real safety net.

**How small can a model be before quality suffers?**
There is no universal answer. Build a small evaluation set from real user prompts, then measure quality and latency at each candidate size. Pick the smallest model that clears your quality bar on that set. Comparing sizes on a public benchmark that does not match your language or domain will mislead you.

## Do this in the next 30 minutes

Pick one production AI endpoint and run the curl timing command from a tethered phone on your primary carrier. Record `time_appconnect`, `time_starttransfer`, and `size_download`, then compute the per-request data cost from your local price per gigabyte. That single measurement tells you whether your bottleneck is the network, the cold start, or the device — and which of the fixes above is worth your next sprint.
