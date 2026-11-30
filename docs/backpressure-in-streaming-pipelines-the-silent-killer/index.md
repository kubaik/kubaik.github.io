# Backpressure in Streaming Pipelines: Design and Failure Modes

A streaming pipeline that never says no is not reliable — it is delaying the moment it fails. Backpressure is frequently mistaken for a performance tuning knob or a network protocol detail, when it is actually the feedback loop that keeps a pipeline from becoming a memory leak with a schedule. The sections below separate backpressure from hop-by-hop flow control, show where pressure can go when a queue fills, and walk through a consumer that buffers itself to death along with the bounded redesign that fixes it.

## Backpressure is not the same as flow control

"Backpressure" and "flow control" are often used interchangeably, but they describe different layers of the same problem. Flow control is a hop-by-hop mechanism — TCP receive windows, HTTP/2 stream and connection windows, gRPC flow-control credits. It stops a fast sender from overwhelming a single receiver on one connection. The TCP specification defines flow control through a receiver-advertised window that limits unacknowledged data in flight ([RFC 9293](https://www.rfc-editor.org/rfc/rfc9293)), and HTTP/2 defines its own per-stream and per-connection windows on top of that ([RFC 9113](https://www.rfc-editor.org/rfc/rfc9113)).

Backpressure is end-to-end: it is the signal that travels from the slowest stage in a pipeline back to the source, telling it to slow down or buffer. A pipeline can have perfectly correct TCP flow control and still exhaust its heap, because TCP flow control only governs one socket — it says nothing about the queue sitting between your poll loop and your thread pool. That internal queue is where application-level backpressure either exists or doesn't.

The practical consequence: most streaming outages attributed to "traffic spikes" are backpressure failures. The system had no way to tell the producer to wait, so it buffered until it died, and the postmortem recorded the symptom rather than the cause.

## The model: queues and the three places pressure can go

A streaming pipeline is a series of queues connected by processors. Each queue has a bounded capacity (or should). Backpressure is what happens when a downstream queue fills and the upstream processor must block, drop, or buffer. There are only three places pressure can go:

1. **Into memory** — the queue grows without bound until the process is killed by the OOM killer or the JVM throws `OutOfMemoryError: Java heap space`.
2. **Into the source** — the consumer stops fetching, and the source (Kafka, Kinesis, a database, a stream) retains the data. This is the healthy path, but it requires the source to support retention and the consumer to actually stop fetching.
3. **Onto the floor** — the pipeline drops messages, either explicitly (a dead-letter queue) or silently (a full ring buffer that overwrites).

Many systems default to option 1 because it is the easiest to implement and the hardest to notice until it is too late. The design question is not "do we have backpressure?" but "which of these three paths does each queue take when it fills?"

### Where the signal actually travels

In a pull-based system (Kafka consumers, Kinesis with the KCL), backpressure is implicit: the consumer polls at its own rate, so the source naturally retains data. The danger is when the consumer decouples polling from processing — for example, by handing messages to an unbounded thread pool or an internal queue. That internal queue is where backpressure dies.

In a push-based system (HTTP servers, gRPC streams, brokers configured for push delivery), backpressure must be explicit. The receiver has to signal "stop" or "slow down" through a protocol mechanism — HTTP/2 flow control, gRPC's readiness-based flow control, or an application-level ack window. If the receiver accepts everything into memory, the sender has no reason to slow down.

In a batch-oriented stream processor, backpressure is typically managed by the scheduler: if a downstream operator is slow, upstream operators are throttled through checkpoint barriers and buffer limits. Even there, misconfigured buffer timeouts or per-trigger offset limits can turn a healthy pipeline into a memory hog.

## Worked example: a Kafka consumer that buffers itself to death

Consider a common pattern: a Kafka consumer reads messages, deserializes them, and submits them to a thread pool for processing. The code looks innocent:

```java
// WARNING: unbounded queue — backpressure is lost here
ExecutorService executor = Executors.newFixedThreadPool(16);
KafkaConsumer<String, String> consumer = new KafkaConsumer<>(props);
consumer.subscribe(Collections.singletonList("events"));

while (true) {
    ConsumerRecords<String, String> records = consumer.poll(Duration.ofMillis(100));
    for (ConsumerRecord<String, String> record : records) {
        executor.submit(() -> process(record)); // no limit on pending tasks
    }
}
```

The problem is not the thread pool size — it is that `executor.submit` returns immediately and the queue behind the pool is unbounded. `Executors.newFixedThreadPool` uses an unbounded `LinkedBlockingQueue` internally ([Java API documentation](https://docs.oracle.com/en/java/javase/21/docs/api/java.base/java/util/concurrent/Executors.html)), so submitted tasks accumulate with no ceiling.

Work the arithmetic with stated assumptions. Suppose `process()` takes 50 ms per message and the consumer receives 10,000 messages per second. Sixteen threads at 50 ms each complete 16 ÷ 0.05 = 320 messages per second. The backlog therefore grows by 10,000 − 320 = 9,680 tasks per second. After 60 seconds the queue holds roughly 580,800 pending tasks. These figures are illustrative — substitute your own latency and arrival rate — but the shape is the point: the queue grows linearly with time and the heap follows it. Kafka sees no backpressure because the consumer keeps polling on schedule.

The fix is to bound the in-flight work and stop fetching when the bound is reached. One correct pattern uses a semaphore:

```java
int maxInFlight = 64; // tune based on memory per task
Semaphore inFlight = new Semaphore(maxInFlight);

while (true) {
    ConsumerRecords<String, String> records = consumer.poll(Duration.ofMillis(100));
    for (ConsumerRecord<String, String> record : records) {
        inFlight.acquire(); // blocks when 64 tasks are pending
        executor.submit(() -> {
            try {
                process(record);
            } finally {
                inFlight.release();
            }
        });
    }
}
```

When the pool is saturated, `acquire()` blocks the poll loop, the consumer stops fetching, and consumer lag grows — which is the desired outcome: the source retains the data, and lag is an alertable signal instead of a crash. The trade-off is that `maxInFlight` must be sized to the memory budget and processing latency. A common starting point is the thread count times a small multiplier, adjusted based on measured heap usage.

This example also shows why backpressure is not just a library feature. The Kafka client has internal buffers (`fetch.max.bytes`, `max.poll.records`), but they only control how much data is fetched per poll. They do not control how many tasks are queued after deserialization. That gap is where backpressure must be implemented explicitly.

## What backpressure is not

**"Backpressure means dropping messages."** Dropping is one possible response to pressure, but it is not the signal itself. A well-designed pipeline propagates pressure upstream first; dropping is a last resort, often after a dead-letter queue.

**"If we use a managed service, backpressure is handled for us."** Managed services handle flow control at the network layer and may provide consumer-level throttling, but they cannot know your application's memory limits or processing semantics. You still own the in-flight window.

**"Increasing consumer parallelism solves backpressure."** It can help if the bottleneck is CPU, but if the downstream sink is slow, more consumers just move the queue elsewhere. Backpressure is about matching rates, not adding capacity blindly.

**"Backpressure is only a concern for high-throughput systems."** Even a pipeline processing a few messages per second can fail if a downstream dependency stalls and the consumer keeps buffering. The failure mode is identical; only the timescale changes.

## Choosing a pressure path per queue

Not every queue needs the same strategy. The decision depends on whether the source can retain data and on the cost of delay versus the cost of loss.

| Queue location | Source retains data? | Cost of delay | Recommended pressure path |
|---|---|---|---|
| Source → consumer (Kafka, Kinesis) | Yes | Low (lag is visible) | Stop fetching; alert on consumer lag |
| Consumer → thread pool | No (in-memory) | Medium | Bounded queue + block or reject with retry |
| Processor → external API | Depends on API | High (timeouts) | Circuit breaker + bounded retry queue; drop after limit |
| Processor → database | No (transaction) | High (locks) | Batch writes with backoff; fail fast on pool exhaustion |
| Stream processor internal | Yes (checkpointed) | Low | Tune buffer timeouts and network buffers |

The rule is simple: if the source can retain data, prefer blocking — it converts a potential outage into a lag alert. If the source cannot retain data (an in-memory queue, a synchronous API), bound the queue and decide explicitly whether to drop, reject, or retry with backoff. Never leave a queue unbounded.

## When backpressure becomes the bottleneck

Backpressure is not free. Blocking a poll loop reduces throughput and can cause consumer group rebalances if the block lasts longer than `max.poll.interval.ms`. The Kafka consumer configuration documentation specifies a default of 300,000 ms for that setting, and warns that the consumer is considered failed if `poll()` is not called within the interval ([Kafka consumer configuration](https://kafka.apache.org/documentation/#consumerconfigs)). A common misconfiguration is to set `max.poll.records` very high and then block on a semaphore for minutes — the consumer gets removed from the group, triggering a rebalance storm.

The fix is to keep the poll loop responsive: use a smaller `max.poll.records`, or process in batches and call `poll` between batches. Alternatively, use pause/resume: when the in-flight limit is reached, call `consumer.pause(partitions)` and resume when capacity frees up. The Kafka consumer API documents `pause` and `resume` as suspending and resuming fetching on the given partitions without leaving the group ([KafkaConsumer API](https://kafka.apache.org/39/javadoc/org/apache/kafka/clients/consumer/KafkaConsumer.html)).

```java
// Using pause/resume to avoid rebalance timeouts
if (inFlight.availablePermits() == 0) {
    consumer.pause(consumer.assignment());
} else {
    consumer.resume(consumer.assignment());
}
```

This pattern is preferable to blocking the poll loop for long periods. The trade-off is added complexity: you must track which partitions are paused and resume them correctly.

## Edge cases that break naive backpressure designs

The semaphore pattern above is correct in isolation and wrong in a fair number of real deployments, because the failures that page an on-call engineer are not the clean case of one slow consumer. They are the cases where several mechanisms interact.

**The poison message that never releases its permit.** A message that causes `process()` to throw before the `finally` block runs — or a task that hangs on a dead socket with no timeout — holds its semaphore permit forever. With `maxInFlight = 64`, sixty-four poison messages stall the entire consumer permanently while lag climbs and no single error appears in the logs. The fix is two-part: every external call inside `process()` needs an explicit timeout (not the client default), and the semaphore release must happen in a `finally` that cannot itself throw.

**Rebalance during in-flight work.** When partitions are revoked mid-processing, tasks already submitted to the pool are still running against records from a partition the consumer no longer owns. If offsets are committed on a timer, the consumer can commit past records that never finished. This is not a backpressure bug, but it surfaces the moment backpressure causes a pause long enough to trigger a rebalance. A `ConsumerRebalanceListener` has to drain or cancel in-flight work for revoked partitions before returning from `onPartitionsRevoked`; the API contract for these callbacks is documented in the [KafkaConsumer Javadoc](https://kafka.apache.org/39/javadoc/org/apache/kafka/clients/consumer/ConsumerRebalanceListener.html).

**The downstream that accepts data and then stalls.** A database connection pool that hands out connections but whose writes block on a lock, or an HTTP sink that returns `200` but whose body is never read, both look healthy to metrics while silently filling the in-flight window. Backpressure only works if the "done" signal is honest. Wrap sinks in a deadline and treat a missed deadline as a failure, not a slow success.

**Clock skew across regions.** If watermark or timeout logic compares timestamps from a producer in one region against a processor in another, a few minutes of skew can make healthy messages look late and get dropped, or make stalled messages look fresh and never time out. Use monotonic clocks for in-process timeouts; use event time with an explicit allowed-lateness window for anything crossing a region boundary.

## Wiring backpressure into the stack

Abstract patterns are cheap. What matters is whether the libraries in use expose a real signal or just a buffer that cannot be seen.

**The Kafka Java client.** The consumer's `pause`/`resume` API is the honest signal, and `max.poll.records` is the lever that keeps processing under `max.poll.interval.ms`. The client also exposes consumer metrics including `records-lag-max` per partition, which is the metric to alert on rather than heap usage ([Kafka consumer metrics](https://kafka.apache.org/documentation/#consumer_monitoring)).

**A managed stream processor.** Scheduler-managed engines typically expose network buffer settings and per-trigger offset limits; the general advice is to size buffers to measured throughput rather than leaving fixed pools that starve operators under bursty load. Check the engine's own documentation for the specific keys, since they change between major versions.

**A log-structured message store with consumer groups.** A capped stream (`MAXLEN` on append, in the case of Redis Streams) gives a bounded source, and reading with `COUNT` and `BLOCK` gives a pull loop you control ([Redis Streams documentation](https://redis.io/docs/latest/develop/data-types/streams/)). The trap is acknowledging without tracking pending entries: it removes the pending-entries list, which is also the only place a stuck consumer could have been detected.

Here is a combined pattern — pause/resume with a bounded in-flight window, a rebalance listener that drains, and commits placed deliberately:

```java
Properties props = new Properties();
props.put("bootstrap.servers", "broker:9092");
props.put("group.id", "orders-processor");
props.put("enable.auto.commit", "false");
props.put("max.poll.records", "200");           // keep poll loop responsive
props.put("max.poll.interval.ms", "120000");
props.put("key.deserializer", "org.apache.kafka.common.serialization.StringDeserializer");
props.put("value.deserializer", "org.apache.kafka.common.serialization.StringDeserializer");

KafkaConsumer<String, String> consumer = new KafkaConsumer<>(props);
Semaphore inFlight = new Semaphore(64);
ExecutorService pool = Executors.newFixedThreadPool(16);

consumer.subscribe(List.of("orders"), new ConsumerRebalanceListener() {
    public void onPartitionsRevoked(Collection<TopicPartition> parts) {
        // drain in-flight work for revoked partitions before returning
        inFlight.acquireUninterruptibly(64 - inFlight.availablePermits());
    }
    public void onPartitionsAssigned(Collection<TopicPartition> parts) { }
});

while (running) {
    ConsumerRecords<String, String> records = consumer.poll(Duration.ofMillis(200));
    if (inFlight.availablePermits() < records.count()) {
        consumer.pause(consumer.assignment());   // stop fetching, stay in group
    }
    for (ConsumerRecord<String, String> r : records) {
        inFlight.acquireUninterruptibly();
        pool.submit(() -> {
            try { processWithDeadline(r, Duration.ofSeconds(5)); }
            finally { inFlight.release(); }
        });
    }
    if (inFlight.availablePermits() > 16) {
        consumer.resume(consumer.assignment());
    }
    consumer.commitSync(Duration.ofSeconds(2));  // after submit, not after process
}
```

Note the commit placement: committing after `submit` is at-least-once and will reprocess on crash, which is the correct trade for a pipeline that would rather duplicate than lose. If exactly-once semantics are required, that decision moves into the sink, not the consumer.

## How to measure whether the fix worked

No before/after table from someone else's deployment substitutes for measuring your own. The instrumentation is small and the comparison is direct.

- **Instrument queue depth and in-flight count.** Export `inFlight` permits in use and the executor's queue size as gauges on every scrape. An unbounded executor's queue size rising monotonically under steady input is the signature of the failure described above.
- **Track lag, not heap, as the primary health signal.** For Kafka, scrape `records-lag-max` per partition and alert on sustained growth. Heap growth without lag growth points at an internal queue or a leak; lag growth with flat heap points at a healthy bounded consumer waiting on a slow sink.
- **Compare p99 end-to-end latency before and after.** Timestamp at ingestion and at sink acknowledgement, and compute the difference. In the unbounded version the p99 trends upward until restart; in the bounded version it should plateau at roughly the sink's service time plus queueing delay.
- **Count restarts and OOM kills.** `kubectl get pods` restart counts, or `dmesg | grep -i 'killed process'` on a VM, give the before/after directly. The expected change is from periodic OOM kills to none, with lag alerts replacing them.
- **Run a sink-stall drill.** Pause the sink for five minutes under production-like load and watch which signal fires first: heap alarm, restart, or lag alert. Only the last one is a controlled failure.

The honest cost of the bounded design is code: the control loop roughly doubles in length, and the rebalance and timeout handling add branches that the unbounded version did not need. What that code buys is an invariant — process memory becomes a function of `maxInFlight` and message size rather than of input rate. That invariant is what allows a consumer to run on modest hardware without headroom reserved for a queue that grows without limit, and it is why the latency improvement tends to appear as a side effect: a bounded queue keeps the working set small and keeps the sink from being hammered by a backlog it cannot drain.

The failure-mode difference matters more than any performance number. When the sink stalls, the bounded consumer pauses, lag rises, the alert fires, and a human looks at the sink. When the unbounded consumer's sink stalls, the heap fills, the process dies, the group rebalances, the replacement consumer re-reads from the last commit, and the cycle repeats — each restart looking like a "traffic spike" in the postmortem. Fixing backpressure is not a performance project. It is the difference between a system that reports that it is in trouble and one that hides it until it cannot.

## Frequently asked questions

**How do I know if a pipeline has a backpressure problem?**
Rising consumer lag alongside a stable or increasing input rate, combined with memory growth or GC pauses in the consumer, is the classic signature. If the consumer keeps up with input but heap usage climbs, the queue is likely internal. Kafka's `records-lag-max` metric, or the pending-task count of a thread pool executor, are direct indicators.

**Why does a Kafka consumer keep rebalancing under load?**
A common cause is blocking the poll loop longer than `max.poll.interval.ms`. When processing is slow, the consumer does not call `poll()` often enough, and the group coordinator treats it as failed. Use pause/resume instead of long blocking, or reduce `max.poll.records` so each poll returns less work.

**What is the difference between backpressure and rate limiting?**
Rate limiting caps the number of requests or messages over time, usually at the edge. Backpressure is a dynamic signal that adjusts the rate based on downstream capacity. Rate limiting is a policy; backpressure is a feedback loop. Many systems need both.

**Can backpressure be implemented without changing producer code?**
Yes, if the source supports it. For pull-based sources such as Kafka, the consumer controls the rate by polling less. For push-based sources, a protocol-level mechanism (HTTP/2 flow control) or an application-level ack window is required. If the producer cannot be changed, a bounded buffer with a rejection policy can be inserted, but that is a band-aid rather than a feedback loop.

## The next 30 minutes

Open the configuration and source for the most critical streaming consumer you operate and search for `newFixedThreadPool`, `newCachedThreadPool`, `LinkedBlockingQueue` without a capacity argument, and any internal queue that accepts work without a bound. For each hit, record the maximum number of pending items the queue can hold — if the answer is "unbounded," replace it with a bounded queue (or a semaphore around the submit path) and export the queue depth as a metric. That single change converts a silent memory leak into a visible, alertable signal.
