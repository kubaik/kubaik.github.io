# Codebase due diligence: read the tests first

Interview loops tend to optimize for signals that are easy to produce under time pressure: algorithm puzzles, whiteboard sketches, and the impressions of a few interviewers. The codebase a new hire will actually maintain often gets far less scrutiny — frequently just a README and a scroll through the repository tree. That gap matters, because a codebase's health is not visible from the README. It shows up in the tests, the CI configuration, the dependency graph, and the commit history.

This article describes a repeatable way to read those artifacts before signing, so that questions and decisions rest on evidence rather than on an interviewer's enthusiasm. It assumes read access to the repository, which many employers grant at the offer or final-interview stage; where access is not granted, the same questions can be asked verbally, and the concreteness of the answers is itself informative.

## The README is aspirational; the test suite is a record

Every README tends to claim the project is well-tested and easy to set up. That is less a lie than aspirational documentation, written by someone who believed it at the time. The test suite, by contrast, is a fossil record of what the team actually cares about. It shows which modules get attention, which edge cases are treated as real, and whether tests are a first-class deliverable or an afterthought bolted on before a release.

Start with the test directory structure. If tests mirror the source tree — `src/auth/` has a corresponding `test/auth/` — that suggests tests are written alongside features. If there is a single `tests/` folder with a handful of files covering only the happy path of the most recent feature, the team is likely testing reactively, often after a production incident.

Look at the ratio of test files to source files, but do not treat it as a score. A codebase with high line coverage of trivial getters is worse than one with lower coverage concentrated on payment reconciliation. The question is not "how many tests" but "what do these tests protect?" Find the most business-critical module — payments, auth, data ingestion — and check whether it has tests that exercise failure paths, not just success paths. A suite that only asserts the happy path is documentation of intent, not a safety net.

Coverage tooling can help, but read it carefully. Tools such as [Istanbul/nyc](https://istanbul.js.org/) and [Coverage.py](https://coverage.readthedocs.io/) report line and branch coverage, and both document that coverage measures which code ran, not whether assertions are meaningful. A file at 100% coverage can still have no assertion that would fail on a bug.

One more signal: do the tests mock everything? Heavy mocking of internal modules often means the code is tightly coupled and hard to test in isolation. Tests that hit a real database (even a containerized one) or use fixtures usually indicate the team has invested in test infrastructure. Neither approach is universally right, but a team that mocks every internal dependency has often given up on integration testing.

## The dependency graph is a liability ledger

Open the manifest the project uses — `package.json`, `go.mod`, `requirements.txt`, `Cargo.toml`, or similar. Count the direct dependencies. Then count the transitive ones; most lockfiles will tell you. That number is not inherently bad, but it is a proxy for how much surface area is trusted to strangers.

A project with 40 direct dependencies and 600 transitive ones is not automatically worse than one with 5 direct dependencies. The question is whether the team knows why each dependency is there. Look for dependencies that duplicate functionality: two HTTP clients, three date libraries, two testing frameworks. That pattern suggests dependencies were added ad hoc by different contributors without a review process, and it means inheriting the maintenance burden of upgrading all of them.

Check the age of the lockfile. If the last lockfile update was six months ago and the project is actively developed, dependencies are drifting. That is not always a crisis — some teams deliberately pin versions — but it means security patches are not flowing. Look at whether an update bot is configured to open upgrade pull requests; GitHub's [Dependabot documentation](https://docs.github.com/en/code-security/dependabot) describes how automated version updates and security updates are configured. If a bot is present, check whether its pull requests are merged or pile up ignored. An ignored upgrade queue is a strong signal that maintenance work is deprioritized.

The counterintuitive part is that a very small dependency graph can also be a warning. If the team has hand-rolled its own HTTP client, ORM, and date parser to avoid dependencies, a new hire inherits a lot of bespoke code that nobody outside the team understands. The right question is not "how many dependencies" but "is there a coherent policy, and is it followed?"

## Reading CI is reading the team's priorities

Continuous integration configuration is among the most honest documents in any repository. It shows what the team considers a merge blocker. If CI runs only a linter and a build, tests are optional. If it runs tests but not on every branch, the team is comfortable merging untested code. If it runs a full matrix of tests, security scans, and deployment previews, the team has invested in guardrails.

Open the CI config file — `.github/workflows/`, `.gitlab-ci.yml`, `Jenkinsfile`, and so on — and answer these questions:

- What triggers a run? Every push, or only pull requests to main?
- What steps are required to pass? Are tests required, or can they be skipped?
- Is there a deploy step? If so, is it automated or manual?
- How long does a typical run take? Timeout settings and caching configuration give hints.

A CI pipeline that takes 45 minutes to run is a pipeline people will bypass. Look for signs of caching (dependency caches, build caches) and parallelism. A team that has optimized CI has done so because it feels the pain of slow feedback, which is a good sign. GitHub's [workflow syntax documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax) covers triggers, jobs, caching, and matrix builds, so the configuration is readable even if the team uses a different CI system.

Also check the failure history. If repository access allows it, look at recent CI runs. A high failure rate on the main branch is a red flag: it means the team tolerates a broken build, which erodes trust in the pipeline. If every run is green, that is either a very healthy team or a pipeline that does not test anything meaningful. Distinguishing the two requires looking at what the pipeline actually runs.

## The commit history tells you how work actually happens

Git history is a narrative of the team's development process and can be read like a log file. Start with `git log --oneline -50` and look at commit message quality. Messages like "fix", "update", "wip" suggest a team that does not value traceability. Messages that reference ticket numbers and describe the change ("fix: handle null user in payment webhook (#1234)") suggest a review process and care for future maintainers.

Next, look at commit size. Large commits that touch dozens of files are harder to review and harder to revert. A healthy codebase tends to have smaller, focused commits. Approximate this with `git log --stat` and scanning the summary lines. If most commits touch 20+ files, the team is probably batching work, which often means reviews are superficial.

Branching strategy matters too. A long-lived `develop` branch with many feature branches suggests a GitFlow-style process that can lead to integration pain. A trunk-based approach with short-lived branches and frequent merges suggests a team that prioritizes continuous integration. Neither is universally better, but the former often correlates with release trains and merge conflicts, while the latter correlates with feature flags and faster feedback.

Finally, look at the ratio of commits to merges. If the history is full of merge commits from pull requests, the team uses pull requests. If it is a linear history of direct pushes, the team may not have a review process at all. Check with `git log --merges --oneline | wc -l` and compare to total commits. A team that never merges pull requests is a team where code review is optional. For the mechanics of the commands themselves, the [Git reference documentation](https://git-scm.com/docs) covers `log`, `shortlog`, `--stat`, and `--merges`.

## A worked example: reading a repository in 20 minutes

Assume read access to a repository before a final interview. The sequence below can be run in a terminal, with reasoning for each step. The commands are illustrative; adapt them to the project's language and tooling.

```bash
# 1. Clone and enter the repo
git clone <repo-url> && cd <repo>

# 2. Get a sense of size and activity
git log --oneline | wc -l          # total commits
git shortlog -sn --all | head -20  # top contributors

# 3. Check test coverage configuration (if any)
ls -a | grep -i coverage           # .coveragerc, .nycrc, etc.
find . -name "*test*" -type d | head

# 4. Inspect CI configuration
ls .github/workflows/ 2>/dev/null || ls .gitlab-ci.yml 2>/dev/null

# 5. Look at dependency manifests
cat package.json 2>/dev/null | jq '.dependencies | length'
cat go.mod 2>/dev/null | grep -c '^\s'  # rough count

# 6. Check recent commit messages
git log --oneline -20

# 7. See how often tests are updated alongside source
git log --name-only --pretty=format: -- '*test*' | sort | uniq -c | sort -rn | head
```

After running these, a rough picture should emerge. For example, if you see 2,000 commits, 15 contributors, a `.github/workflows/test.yml` that runs on every push, a `package.json` with 30 direct dependencies and a lockfile updated last week, and commit messages that reference issue numbers, that is a team with process. If you see 200 commits, 2 contributors, no CI directory, and commit messages like "stuff", that is a different story. These figures are illustrative, not benchmarks.

The goal is not to judge the team harshly — early-stage projects often lack process. The goal is to calibrate expectations and generate specific questions. "I noticed the CI only runs on main; how do you handle testing feature branches?" is a better question than "Do you have tests?"

## How to measure the signals yourself

Rather than relying on any single number, instrument the repository and compare it against its own history. The table below lists what to measure and how.

| Signal | Command or artifact | What to compare |
|---|---|---|
| Test-to-source layout | `find . -name "*test*" -type d` | Mirror of source tree vs. single folder |
| Coverage configuration | `.coveragerc`, `.nycrc`, `lcov.info` | Whether critical modules are excluded |
| Dependency churn | Lockfile mtime; update-bot PRs | Open vs. merged upgrade PRs |
| CI triggers | Workflow config | Push vs. pull-request-only, required checks |
| CI duration | Recent run times, cache config | Minutes per run vs. team's tolerance |
| Commit focus | `git log --stat` | Files touched per commit |
| Review usage | `git log --merges --oneline \| wc -l` | Merge commits vs. total commits |
| Bus factor | `git shortlog -sn --all` | Share of commits by top contributor |

For each row, the useful comparison is against the project's own past, not against an industry average. A lockfile that has not changed in six months in an otherwise active repository is a different signal from a lockfile that has not changed in six months in a repository that has also not changed.

## Failure modes: when a clean repo hides a messy reality

A polished repository can be misleading. Some failure modes to watch for:

- **The abandoned monorepo.** A large repository with many packages, but the last commit to most of them is years old. The active code is a small corner, and the rest is maintenance you may inherit.
- **The test suite that always passes.** Tests exist but are so heavily mocked or so shallow that they cannot fail. Look for assertions that only check for non-null or that mock the function under test. A long run of passes over hundreds of commits is suspicious.
- **The documentation drift.** The README describes a setup process that no longer works. That suggests the team does not onboard new members often, or does not value reproducibility, and the first week may be spent fighting the environment.
- **The single maintainer.** One contributor accounts for most commits. That is a bus factor of one: if they leave, the project stalls. `git shortlog -sn` shows the distribution.
- **The force-push culture.** If the main branch history is frequently rewritten, the team prioritizes a clean history over traceability. That can be fine, but it means `git bisect` and historical context are less reliable.

None of these are automatic disqualifiers. They are conversation starters, and the point is to enter a final interview with specific observations rather than generic enthusiasm.

## When this approach is the wrong choice

Reading a codebase before joining is not always possible or useful. If you are joining a team about to start a greenfield project, the existing repository may be irrelevant. If the company is under strict confidentiality before signing, access may not be granted at all. And if you are joining as a manager or designer, team dynamics may matter more than code quality.

Also, beware of over-indexing on code quality. A slightly messy codebase with a healthy team and a clear product direction is often a better bet than a pristine codebase maintained by a burned-out team. The code is a means, not an end. Use it as one input among many, weighted according to your role: if you will be writing code daily, it matters a lot; if you will be managing, it matters less.

Finally, codebases change. A team with poor practices today may be actively improving. Look for signs of investment: recent refactoring commits, new CI steps, documentation updates. Trajectory matters more than a snapshot.

## Frequently Asked Questions

**How do I evaluate a codebase if I can't see it before accepting an offer?**

Ask for a code walkthrough during the interview process. Many companies will let a candidate pair with an engineer on a small task or review a pull request. If they refuse, that itself is a signal. You can also ask specific questions about their testing and deployment process and listen for whether the answers are concrete or vague.

**What is the most important file to check in a new codebase?**

The CI configuration. It reveals what the team considers non-negotiable. A close second is the test directory structure, because it shows where the team invests in safety.

**How can I tell if a codebase is well-maintained?**

Look at the age of the lockfile, the frequency of dependency updates, and the ratio of open issues to closed ones. Also check whether there is a recent commit that is not a feature — refactoring, documentation, or test improvements. A well-maintained codebase has ongoing maintenance work, not just feature work.

**Should I avoid a codebase with no tests?**

Not necessarily. Early-stage projects often lack tests. The question is whether the team acknowledges the gap and has a plan to address it. If they are proud of having no tests, that is a red flag. If they are embarrassed and actively working on it, that is a sign of self-awareness.

## Your next step: run the 20-minute audit

Before your next interview, ask for read access to the repository (or a sample of it). If granted, run the commands in the worked example above. If not, ask the hiring manager for a 15-minute screen-share walkthrough of the codebase and request that they show you the CI config and the test directory. Then write down three specific observations and three questions. You will walk into the final interview with evidence, and you will make a decision based on what the code actually says, not what the recruiter promised.
