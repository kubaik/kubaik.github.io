# Graceful shutdown: SIGKILL is not the enemy

SIGKILL is often treated as the villain in shutdown incidents. The usual response is to add a signal handler, a preStop hook, and a terminationGracePeriodSeconds value copied from a blog post, then wonder why in-flight jobs are still lost. The more useful framing is that SIGKILL is a safety net, not the failure. The failure is a worker with no concept of a shutdown deadline and no way to checkpoint work that cannot finish in time. Fix those two things and SIGKILL becomes harmless. Skip them and no amount of signal handling will help.

Graceful shutdown for long-running work is therefore a state-durability problem, not a signal-handling problem. The signal is the messenger. The engineering work is making every long-running job resumable or abortable within a bounded time, and treating the orchestrator's kill as a deadline to beat rather than a courtesy to ignore.

## The common advice: catch SIGTERM, drain, exit

The standard recipe: register a SIGTERM handler, stop accepting new work, wait for in-flight work to finish, exit. In Kubernetes, add a preStop hook that sleeps a few seconds so the load balancer stops sending traffic before the process begins shutting down, and set terminationGracePeriodSeconds high enough that the longest job can finish. Done.

The advice is not wrong; it is incomplete in a way that fails at the worst moment. The recipe assumes work finishes within the grace period and that the grace period covers p99 job duration. For a request-serving API that is often true. For a long-running worker — batch processor, queue consumer, transcoder, report generator — it is almost never true. Jobs run for minutes or hours; the grace period is measured in seconds. The arithmetic does not close.

When the arithmetic does not close, teams do one of two things. They set terminationGracePeriodSeconds to something enormous, which makes every deploy slow and makes eviction logic sluggish. Or they accept that jobs are killed mid-flight and rely on retries. Retries work only if the job is idempotent and cheap to restart. Many are not.

Kubernetes documents the actual sequence: when a pod is deleted, the API server records a deletion timestamp, kubelet runs any preStop hook, then sends SIGTERM to the container, and if the container is still running when the grace period expires, kubelet sends SIGKILL ([Kubernetes Pod Lifecycle](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/)). The grace period timer starts when the pod is marked for deletion, not when SIGTERM is delivered, so any preStop hook consumes part of the same budget.

## Why the drain-and-wait pattern breaks for long jobs

The drain-and-wait pattern has three failure modes that recur in production.

**The unbounded wait.** A worker receives SIGTERM, stops pulling new messages, and waits for the current job. The job has no timeout. It hangs on a network call, a lock, or a slow downstream. The grace period expires, the orchestrator sends SIGKILL, and the job is lost. Because the worker never acknowledged the message, the queue redelivers it — possibly to another worker that hits the same hang. This is a poison-message loop in which the message is not poisonous; the shutdown logic is.

**The in-flight acknowledgement gap.** Many queue clients acknowledge a message only after the handler returns. If the process is killed between the handler finishing and the acknowledgement being sent, the message is redelivered even though the work was done. For non-idempotent work that is a duplicate side effect; for idempotent work it is wasted compute. Either way, the shutdown path did not coordinate with the acknowledgement path.

**The preStop sleep illusion.** A preStop hook that sleeps five seconds is meant to let a load balancer deregister the pod. For a worker consuming from a queue there is no load balancer in the path. The sleep does nothing except delay shutdown. Copying the hook from an HTTP service manifest into a worker manifest creates the belief that a problem was solved when it never existed.

The common thread: the pattern treats shutdown as a sequence of signals and sleeps rather than a deadline that forces the worker to decide, at a specific moment, whether to finish, checkpoint, or abort.

## The better mental model: shutdown as a deadline

A worker's shutdown logic should be a deadline-aware state machine, not a signal handler. The signal is an input; the output is a decision made against a clock.

The model: when the worker starts a job, it records a deadline — the job must either complete or reach a checkpoint by `start_time + max_job_duration`. When SIGTERM arrives, the worker computes the remaining time until the orchestrator's kill deadline (terminationGracePeriodSeconds minus a safety margin). It compares the job's remaining work against that budget. If the work fits, it finishes. If not, it checkpoints and exits cleanly. If it cannot checkpoint, it aborts and lets the queue redeliver — but only after marking the attempt so a poison message does not loop forever.

The key shift is ownership: the worker owns the deadline and makes an explicit, testable decision at a known time instead of waiting passively for SIGKILL.

This requires two things the drain-and-wait pattern does not: a checkpoint mechanism, and a job-level timeout shorter than the orchestrator's grace period. Both are engineering work. Neither is optional if jobs are long.

## Checkpointing: the part nobody wants to build

Checkpointing sounds like distributed-systems research. For most workers it is a small, boring change: persist enough state that a restarted job can resume without redoing everything.

The simplest form is a progress marker. A worker processing a large file writes the byte offset it has reached to a durable store every N records; on restart it reads the offset and seeks. A worker generating a report writes partial results to object storage keyed by job ID and page number; on restart it skips pages that already exist.

The harder form is transactional checkpointing, where the job's side effects and its progress marker must commit together. If they do not, a crash between the side effect and the marker causes duplicate work. This is why idempotency keys matter: the side effect carries a key and the downstream deduplicates, so the checkpoint only needs to be approximately right because the key handles the boundary.

A minimal Python example shows the shape. A signal handler only sets a flag; a deadline check inside the work loop makes the decision. The checkpoint is a JSON file; in production it would be Redis, Postgres, or object storage.

```python
import json
import os
import signal
import time
from pathlib import Path

CHECKPOINT = Path("checkpoint.json")
shutdown_requested = False

def handle_sigterm(signum, frame):
    global shutdown_requested
    shutdown_requested = True

signal.signal(signal.SIGTERM, handle_sigterm)

def load_offset():
    if CHECKPOINT.exists():
        return json.loads(CHECKPOINT.read_text())["offset"]
    return 0

def save_offset(offset):
    tmp = CHECKPOINT.with_suffix(".tmp")
    tmp.write_text(json.dumps({"offset": offset}))
    os.replace(tmp, CHECKPOINT)  # atomic on POSIX

def process(record):
    time.sleep(0.01)  # stand-in for real work

def run(records, grace_seconds=20):
    offset = load_offset()
    deadline = time.monotonic() + grace_seconds
    for i in range(offset, len(records)):
        if shutdown_requested and time.monotonic() > deadline:
            save_offset(i)
            print(f"checkpointed at {i}, exiting")
            return
        process(records[i])
        if i % 100 == 0:
            save_offset(i)
    save_offset(len(records))
    print("completed")

if __name__ == "__main__":
    run(list(range(10000)))
```

The important details: the signal handler does almost nothing (sets a flag), the deadline uses `time.monotonic()` rather than wall clock, and the checkpoint write is atomic via `os.replace`. The handler does not call `save_offset` directly because doing I/O in a signal handler is unsafe; Python's `signal` module documents that handlers run in the main thread between bytecode instructions, which is why keeping them minimal matters ([Python signal docs](https://docs.python.org/3/library/signal.html)). The loop checks the flag and the deadline at a safe point.

This example is illustrative, not a library. The point is the shape: signal sets a flag, loop checks flag and clock, checkpoint is atomic, exit is clean.

## Where the common advice is still right

Drain-and-wait is correct for short-lived work. If p99 job duration is well under the grace period, the simple recipe is fine and checkpointing is over-engineering. The decision rule is arithmetic: if `p99_job_duration + safety_margin < terminationGracePeriodSeconds`, drain-and-wait works. If not, the deadline model is needed.

The preStop hook is also right for HTTP services behind a load balancer, where the delay lets endpoint propagation catch up. Kubernetes notes that the hook runs before SIGTERM and that its time counts against the grace period ([Kubernetes Container Lifecycle Hooks](https://kubernetes.io/docs/concepts/containers/container-lifecycle-hooks/)). It is wrong for pure queue consumers, where there is no endpoint to propagate.

SIGTERM handling remains necessary. The deadline model does not remove the signal; it gives the signal a job to do. Without a handler, the process dies immediately on SIGTERM and never gets the chance to checkpoint. The handler is the trigger; the deadline logic is the response.

## A decision rule for choosing a shutdown pattern

| Workload shape | Typical job duration | Checkpointable? | Recommended pattern |
|---|---|---|---|
| HTTP request server | milliseconds to seconds | N/A | Drain-and-wait with preStop |
| Short queue consumer | seconds | Usually not needed | Drain-and-wait, ack after handler |
| Long batch job | minutes to hours | Yes | Deadline model with periodic checkpoints |
| Long batch job | minutes to hours | No | Deadline model with abort-and-redeliver plus attempt cap |
| Streaming consumer | continuous | Offset-based | Commit offsets on shutdown, not per message |

In words: if the job cannot finish inside the grace period, it must either checkpoint or abort. If it can neither checkpoint nor abort safely, the design is wrong and no shutdown pattern will fix it. Graceful shutdown is a constraint on job design, not a patch applied at the process level.

For jobs that cannot checkpoint, the abort path needs an attempt counter. Without one, a job that always times out during shutdown is redelivered forever. The counter can live in message metadata or a side table; after N attempts, route to a dead-letter queue and alert. This is the same poison-message logic that applies to any retry loop; shutdown is just one source of retries.

## The orchestrator settings that actually matter

Three settings determine whether the deadline model has room to work.

**terminationGracePeriodSeconds** is the total budget from pod deletion to SIGKILL. Set it to `max_expected_shutdown_time + safety_margin`. If the checkpoint write takes up to two seconds and in-flight work should get ten seconds to finish, fifteen is a defensible value. Do not set it to an hour to avoid thinking about the problem; that makes deploys slow and evictions sluggish.

**The preStop hook** should be omitted for queue consumers unless there is a specific reason. For HTTP services a short sleep is reasonable to let endpoint updates propagate. Because the hook runs before SIGTERM and consumes part of the grace period, account for it in the budget.

**The queue's visibility timeout** must be longer than the longest expected processing time, including shutdown. If a worker checkpoints and exits, the message may remain invisible to other consumers until the visibility timeout expires. If the timeout is shorter than the job duration, another worker picks up the message while the first is still working, causing duplicate processing. Amazon SQS documents that a received message stays invisible for the visibility timeout and becomes available for redelivery afterward, and that visibility can be extended with ChangeMessageVisibility ([Amazon SQS visibility timeout](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-visibility-timeout.html)).

A worked example makes the arithmetic concrete. Assume a grace period of 30 seconds, a preStop sleep of 5 seconds, a checkpoint write of up to 2 seconds, and a desired in-flight finish window of 10 seconds. The budget after preStop is 30 − 5 = 25 seconds. Subtracting the checkpoint write leaves 25 − 2 = 23 seconds for work. If the job's remaining work is under 23 seconds, finish; otherwise checkpoint. These are illustrative assumptions, not measured values, but the arithmetic is the point: every second in the budget has a name.

## Measuring instead of guessing

The inputs to the budget should be measured, not assumed. Three measurements cover most of it.

**Shutdown duration distribution.** Instrument the worker to record `time.monotonic()` at SIGTERM receipt and at process exit, and emit the delta as a histogram. The p99 of that delta is the real shutdown cost. Compare it to terminationGracePeriodSeconds; if the p99 is close to the budget, the margin is too thin.

**Checkpoint write latency.** Time each checkpoint write and emit it as a histogram. The p99 of that latency is the number to subtract from the budget. If checkpoint writes occasionally take seconds because of a slow store, that tail is what SIGKILL will hit.

**Kill events.** Count SIGKILL-adjacent outcomes by checking, on startup, whether the previous run ended without a clean checkpoint. A rising counter of unclean exits per deploy is the signal that the shutdown path has a gap.

For the orchestrator side, `kubectl get pod <pod> -o jsonpath='{.spec.terminationGracePeriodSeconds}'` confirms the effective value, and `kubectl describe pod <pod>` shows termination events and exit codes. Comparing the worker's own shutdown histogram against the configured grace period is the check that matters; a unit test cannot catch a mismatch between the two.

## Testing shutdown without waiting for a deploy

Shutdown logic is rarely tested because it runs only during deploys or evictions. That is backwards: it runs at the worst possible time, so it deserves more coverage than the happy path.

The cheapest test is a local signal. Start the worker, send SIGTERM with `kill -TERM <pid>`, and assert that it checkpoints and exits within the budget. This catches handlers that block, checkpoints that are not atomic, and loops that ignore the flag.

The next test is a kill during checkpoint. Send SIGKILL at a random point during the checkpoint write and assert that the next start reads a consistent state. This is where non-atomic writes show up: if the checkpoint is written in place rather than via a temp file and rename, a kill mid-write leaves a truncated file and the next start either crashes or resumes from a corrupt offset.

The third test is the orchestrator path. In Kubernetes, deleting a pod triggers the real sequence — preStop, SIGTERM, grace period, SIGKILL — and running it in a staging cluster with a synthetic long job is the only way to confirm that the grace period and the job's deadline logic agree.

A useful assertion: after the test, the job should be either completed or checkpointed, never lost. If it is lost, the shutdown path has a gap, usually between the side effect and the acknowledgement or checkpoint.

## Frequently Asked Questions

**How long should terminationGracePeriodSeconds be for a worker?**

The sum of the maximum checkpoint write time, the desired in-flight finish window, and a safety margin, measured rather than guessed. For a worker that checkpoints in under two seconds and finishes in-flight work in ten, fifteen to twenty seconds is a reasonable starting point. Setting it to an hour to avoid the problem makes deploys slow and does not fix jobs that cannot finish anyway.

**Why does a worker lose jobs on deploy even with a SIGTERM handler?**

Because the handler waits for the job to finish and the job outlasts the grace period. The orchestrator sends SIGKILL and the job is lost. The fix is not a longer handler; it is a deadline check inside the job loop that checkpoints or aborts before the grace period expires. The handler sets a flag; the loop makes the decision.

**What is the difference between graceful shutdown and checkpointing?**

Graceful shutdown is the process of stopping work cleanly when asked. Checkpointing is the mechanism that makes it possible for long jobs. Without checkpointing, graceful shutdown for a long job is a slower way to lose it. With checkpointing, shutdown becomes a pause and resume.

**When should a worker abort instead of checkpoint?**

When it cannot persist enough state to resume safely, or when the remaining work is too large to checkpoint within the budget. Abort and let the queue redeliver, but cap the attempts. Without a cap, a job that always aborts during shutdown becomes a poison message that loops forever.

## The one thing to check first

Open the worker's main loop and find where it handles SIGTERM. If the handler does anything other than set a flag, that is the first problem. If the loop has no deadline check against the orchestrator's grace period, that is the second. Fix the flag first, then add the deadline check, then add checkpointing. The next 30 minutes: run `kubectl get deployment <worker> -o jsonpath='{.spec.template.spec.terminationGracePeriodSeconds}'` and compare the result to the worker's measured maximum checkpoint write time plus in-flight finish window. If the grace period is smaller, that is the gap that loses jobs on every deploy.
