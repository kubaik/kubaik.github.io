# Platform engineering ROI: metrics that fund teams

## Why platform ROI conversations go wrong

Platform engineering teams ship internal developer platforms, CI/CD pipelines, observability stacks, and golden paths. The output is not a customer-facing feature; it is a reduction in friction for other engineers. That makes the ROI conversation structurally difficult, because the value shows up in someone else's delivery metrics rather than in the platform team's own ticket queue.

A common failure mode is presenting activity metrics — pipelines migrated, tickets closed, dashboards built — to an audience that funds outcomes. A finance director does not care that 47 services moved to a new CI system. They care whether the migration reduced the cost of a deploy or the time a product team spends waiting on infrastructure.

The problem this article addresses is not whether platform engineering is valuable. It is how to demonstrate it with numbers that survive a budget review, and how to choose metrics that connect platform work to business outcomes without overclaiming.

## The trap of measuring what is easy

A typical first attempt is a large dashboard: pipeline duration, queue wait time, cache hit rate, runner utilization, deploy frequency, change failure rate, mean time to recovery, and a dozen more panels. Presented in a quarterly business review, it usually draws a fair but brutal response: this shows that things are happening, not that things are better.

The core mistake is treating platform metrics as self-evident. They are not. A 12% improvement in cache hit rate means nothing to a VP of Engineering unless it translates into a developer waiting less time or a deploy failing less often. Teams fall into the trap of measuring what is easy to collect rather than what matters to the people funding the work.

A second common mistake is asymmetric attribution. When a product team's cycle time improves, the platform team claims credit; when it worsens, the platform team blames the product team's process. That asymmetry destroys credibility. A platform team that only takes credit for wins is a platform team that eventually gets defunded.

A third failure is tooling. Homegrown scripts that pull data from CI systems, issue trackers, and incident tools into a CSV, then build charts by hand in a spreadsheet, break every time an API changes. They consume maintenance time, and the data is often weeks stale by the time it reaches leadership. Stale data in a budget conversation is worse than no data, because it invites the question of what has been done lately.

## A three-layer metric chain

The approach that tends to work is shifting from activity metrics to a small set of flow metrics with an explicit causal chain. The chain has three layers:

1. **Platform health metrics** — things the platform team directly controls. Examples: pipeline queue time, runner cold-start latency, artifact pull time, deploy success rate.
2. **Developer flow metrics** — things product teams experience. Examples: lead time for changes (commit to production), deployment frequency, change failure rate, mean time to restore.
3. **Business proxy metrics** — things leadership already tracks. Examples: number of customer-impacting incidents per month, time to ship a compliance fix, cost per deploy.

Layer 2 is the set of four software delivery metrics described in the DORA research program, which publishes how each is defined and measured ([DORA software delivery metrics](https://dora.dev/guides/dora-metrics-four-keys/)). Using those published definitions matters: if two teams compute "lead time" differently, the numbers cannot be compared across quarters.

Do not claim that platform changes caused all movements in layers 2 and 3. Present associations, state the confidence you have, and name other factors that were in play. That honesty makes the numbers more credible, not less.

The key insight is to pick a single north-star metric for the platform team: **lead time for changes**, the time from a commit being pushed to that change running in production. It is well understood, and it is directly affected by platform quality. If lead time drops, developers ship faster. If it rises, something in the platform is slowing them down.

Instrument lead time using CI workflow events and deployment markers. Break it down by team, by service, and by change type (feature, bugfix, config). That breakdown enables specific conversations: one team's lead time is four hours because its test suite takes 90 minutes; another's is 40 minutes because it has a fast suite and a warm runner pool. That specificity turns the platform conversation from abstract to actionable.

## Instrumenting lead time

A lightweight data pipeline can be built in Python against a source-control provider's API and a deployment API. It can run on a schedule — every 15 minutes is a reasonable starting point — pull the last 24 hours of workflow runs and deployments, and write aggregated metrics to a relational database. SQLAlchemy handles the ORM and Alembic handles migrations. The pipeline itself can be a few hundred lines of Python, excluding tests.

For GitHub-hosted repositories, the REST API exposes deployments per repository and environment, and each deployment carries the commit SHA that triggered it ([GitHub deployments REST API](https://docs.github.com/en/rest/deployments/deployments)). A simplified lead time calculation looks like this:

```python
from datetime import datetime, timezone
import requests

# Token with read access to deployments and commits
HEADERS = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
BASE = "https://api.github.com"

def latest_production_lead_time(owner: str, repo: str) -> float:
    # Most recent deployment to the production environment
    resp = requests.get(
        f"{BASE}/repos/{owner}/{repo}/deployments",
        headers=HEADERS,
        params={"environment": "production", "per_page": 1},
        timeout=30,
    )
    resp.raise_for_status()
    deployments = resp.json()
    if not deployments:
        raise RuntimeError("no production deployments found")

    deploy = deployments[0]
    commit_sha = deploy["sha"]

    # Author date of the commit that triggered the deploy
    commit_resp = requests.get(
        f"{BASE}/repos/{owner}/{repo}/commits/{commit_sha}",
        headers=HEADERS,
        timeout=30,
    )
    commit_resp.raise_for_status()
    commit_time = datetime.fromisoformat(
        commit_resp.json()["commit"]["author"]["date"].replace("Z", "+00:00")
    )

    deploy_time = datetime.fromisoformat(deploy["created_at"].replace("Z", "+00:00"))
    return (deploy_time - commit_time).total_seconds() / 60  # minutes
```

Two cautions on this calculation. First, the commit author date is when the change was written, not when it was pushed; for a true commit-to-deploy measure, use the push timestamp from the push event or the commit's committer date, and state which one you chose. Second, a single deployment is an anecdote. Aggregate over a window and report the median and the 95th percentile.

Also instrument the CI pipeline itself to capture queue time and execution time separately. That distinction matters because queue time is often a large fraction of total pipeline duration during peak hours, and it points to a runner capacity problem rather than a slow test problem.

On the observability side, OpenTelemetry can carry a custom span for deploys that records the deployment ID, service name, and environment ([OpenTelemetry traces specification](https://opentelemetry.io/docs/concepts/signals/traces/)). That allows correlation of deploy events with error rate spikes and latency changes. The correlation is not proof of causation, but it is good enough to answer questions like whether the last deploy preceded the p99 latency increase.

Store metrics in a table with columns `timestamp`, `team`, `service`, `metric_name`, `value`, `unit`. That schema is simple enough to query with plain SQL and flexible enough to add new metrics without migrations.

Present the data in two places: a dashboard for the platform team and a short weekly digest for leadership. The digest should carry exactly three numbers — median lead time for changes, deploy success rate, and number of customer-impacting incidents — each with a trend arrow and one sentence explaining what changed. That format forces conciseness and outcome focus.

## How to measure your own baseline

The table below is not a benchmark. It is a measurement plan: for each metric, it names what to instrument and what to compare. Run the queries against your own systems to produce your own numbers.

| Metric | What to instrument | What to compare |
|--------|-------------------|-----------------|
| Median lead time for changes | Timestamp of commit push vs. timestamp of production deploy marker | Current quarter vs. previous quarter, split by team and service |
| 95th percentile lead time | Same events, percentile calculation over all deploys in the period | Same period comparison; investigate outliers individually |
| Deploy success rate | CI workflow conclusion for deploy jobs (success/failure) | Rolling 30-day rate vs. prior 30-day rate |
| Mean time to restore | Incident start and resolution timestamps from the incident tool | Median and p95 across incidents in the period |
| Pipeline queue time | Time between job queued and job started, from CI API | Median and p95, segmented by runner pool |
| Manual interventions per deploy | Count of approval steps, retries, and manual fixes logged per deploy | Percentage of deploys requiring any intervention |
| Customer-impacting incidents | Incidents tagged as customer-facing in the incident tool | Count per month, with severity breakdown |

Every number in that table is reproducible from data most organizations already hold. There is no magic benchmark to chase; the trend inside one organization is the only number that matters for a budget conversation.

## A worked example of the arithmetic

*Illustrative example.* Suppose a platform team supports 100 developers. Suppose the median deploy wait time (queue plus pipeline) is 30 minutes, and each developer triggers 2 deploys per day. That is 100 × 2 × 30 = 6,000 developer-minutes per day spent waiting, or 100 developer-hours per day. Over a 20-working-day month, that is 2,000 developer-hours per month.

Now suppose a runner capacity change cuts median wait to 10 minutes. The new figure is 100 × 2 × 10 = 2,000 developer-minutes per day, or 33.3 developer-hours per day. Over a month, that is 667 developer-hours. The difference is 2,000 − 667 = 1,333 developer-hours per month recovered.

If the fully loaded cost of a developer hour is $90 (an illustrative figure — substitute your own), the recovered time is worth 1,333 × $90 = $119,970 per month. If the runner capacity change costs an extra $800 per month in compute, the net is $119,170 per month. That is the arithmetic that belongs in a budget review, with every assumption stated so leadership can challenge it.

The honest caveat: recovered developer-hours are not automatically cash. They become value only if the time is reinvested in delivery or absorbed as reduced hiring pressure. Say which of those you expect, and how you will check.

The same arithmetic applies to manual deploy interventions. If 22% of deploys require a human to approve, retry, or fix something, and there are 200 deploys per month, that is 44 interventions. If each intervention costs 30 minutes of engineer time, that is 22 engineer-hours per month. Reducing the intervention rate to 6% gives 12 interventions, or 6 engineer-hours — a recovery of 16 engineer-hours per month. At $90 per hour, that is $1,440 per month. Small, but easy to explain and easy to verify.

## Failure modes to watch for

**The stale data failure.** If the dashboard is two weeks behind, leadership will ask what has been done lately. Automate the pipeline and the digest so the numbers are always current. A scheduled job that fails silently is worse than no automation; emit an alert when the pipeline has not written fresh rows within its expected interval.

**The attribution failure.** If the platform team claims credit for every improvement, it will eventually be caught. When a product team's lead time improves because it hired more engineers, say so. That honesty makes the claims that are made more believable.

**The vanity metric failure.** Cache hit rate, runner utilization, and dashboard count are inputs. They do not tell anyone whether the platform is working. If a metric cannot be connected to a developer or business outcome in one sentence, it does not belong in the leadership digest.

**The single-number failure.** A single metric can be gamed. Lead time can be reduced by deploying smaller, less tested changes. Pair lead time with change failure rate and mean time to restore so that speed cannot be bought with instability.

**The stale-baseline failure.** Comparing against a baseline from two years ago is meaningless if the organization has changed. Re-baseline every two quarters and state the period explicitly.

## A decision checklist

Before presenting platform metrics to leadership, verify each of the following:

- The metric connects to a business outcome in one sentence.
- The data is no more than 24 hours old.
- The baseline period is stated and recent.
- Attribution is honest — other contributing factors are named.
- The metric is paired with a counter-metric (speed with stability, cost with quality).
- The trend, not just the absolute number, is shown.
- The specific platform change that moved the metric is named.
- A dollar estimate is provided with all assumptions stated.
- The target was set before the period, not after.
- The digest is consistent — the same three numbers every week.

## Building the narrative

A dashboard shows the numbers. A narrative explains why they moved and what was done to move them. Without the narrative, leadership sees random fluctuations. With it, they see a team that understands its impact and can steer it.

The narrative should answer three questions: What changed? Why did it change? What is next? For example: "Median lead time dropped from four hours to two hours. The cause was moving from a shared runner pool to autoscaling runners with a warm pool, which cut queue time. Next quarter we are targeting test suite duration, which is now the dominant component."

That narrative turns the budget conversation from a request to keep funding into a request to fund a specific improvement. It also makes the platform team accountable for a named change rather than a vague promise of value.

## Frequently asked questions

**How do you measure platform engineering ROI?**

Connect platform changes to business-relevant outcomes. Start with flow metrics such as lead time for changes, deployment frequency, and change failure rate, using the DORA definitions so the numbers are comparable over time. Then relate those to business metrics such as incident cost or time to ship a compliance fix. Avoid activity measures like pipeline count or tickets closed. The goal is a documented causal chain, not a bare correlation.

**What metrics convince leadership to fund platform teams?**

Leadership typically cares about risk reduction and cost avoidance. Metrics showing a drop in customer-impacting incidents, a reduction in manual deploy interventions, or a lower cost per deploy are persuasive. Lead time for changes also works because it affects how fast the business can respond to market changes. Present each with a clear before-and-after and a dollar estimate where the assumptions are visible.

**Why do platform engineering metrics fail in budget reviews?**

They fail when they are disconnected from business outcomes, when the data is stale, or when the platform team claims credit for all improvements without acknowledging other factors. Credibility is fragile. Keep the metrics few, relevant, and honest, and pair every speed metric with a stability counter-metric.

**What is a good lead time for changes benchmark?**

There is no universal target. DORA publishes performance bands and distributions, but the right target depends on deployment model, test suite duration, and compliance requirements. A defensible approach is to measure the current median, set a target before the period, and aim for a meaningful reduction over two quarters. The trend and the stability of counter-metrics matter more than the absolute number.

## What to do in the next 30 minutes

Open your CI system's API documentation and write one query that returns, for the last 100 production deployments, the commit timestamp and the deploy timestamp. Compute the median and 95th percentile of the difference, and write the result to a file with the date and the query parameters. That single number, computed reproducibly and dated, is the first defensible line of an ROI story — and the baseline every later claim is measured against.
===END===
