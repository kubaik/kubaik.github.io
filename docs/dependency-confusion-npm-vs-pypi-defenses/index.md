# Dependency confusion: npm vs PyPI defenses

Dependency confusion is an attack on name resolution, not on code. An attacker publishes a package to a public registry using a name that an organization also uses internally, then waits for a build to resolve the public copy. The mechanism works because most package managers treat a package name as a key and a registry as a source, and when more than one source is configured, the client has to pick a winner. That pick is where the risk lives.

The two largest ecosystems made different trade-offs here. npm has scopes, which give a client a syntactic way to say "this name comes from this registry." PyPI has a flat, global namespace, which means the client has no such handle and the index configuration becomes the control point. A mitigation that works in one ecosystem can produce false confidence in the other, which matters for polyglot builds where a Node service and a Python pipeline share an internal artifact repository.

## Why the npm/PyPI split is the useful frame

Framing dependency confusion as "npm is vulnerable" or "PyPI has no namespaces, so you're stuck" misses the actual structure. The vulnerability lives in the gap between how a client resolves a name and how a registry assigns ownership. npm and PyPI made different choices in that gap, and those choices determine which defenses are available.

Comparing the two is useful because the failure modes differ enough that a mitigation proven on one side can leave a hole on the other. A team that assumes npm's scoping model carries over to Python will under-configure its index. A team that assumes PyPI's flat namespace makes defense impossible will over-invest in network controls and under-invest in the resolution rules that actually stop the attack.

## How npm resolves a name when two registries answer

The npm client resolves a package by name and version against a configured registry. The default is the public npm registry. A project can map a scope to a different registry in `.npmrc`, and the client will then send requests for that scope to the mapped URL. The documented behavior is that scoped packages are routed by scope, while unscoped packages go to the configured default registry ([npm registry configuration](https://docs.npmjs.com/cli/v10/using-npm/registry)).

A minimal `.npmrc` that pins a scope to an internal registry looks like this:

```ini
@mycompany:registry=https://npm.internal.example.com/
//npm.internal.example.com/:_authToken=${NPM_TOKEN}
registry=https://registry.npmjs.org/
```

With this file, `@mycompany/*` requests go only to the internal registry, and unscoped packages still go to the public registry. That is the intended model: scope internal packages, and the client never asks the public registry for them. The failure mode appears when a team publishes an internal package unscoped — `mycompany-utils`, for example — and relies on the private registry being the default. If the default is ever the public registry, whether because a fresh CI container lacks the `.npmrc`, a laptop was never configured, or a Docker build copied the wrong file, the package resolves publicly. An attacker who registered `mycompany-utils` on npm wins.

The defense is structural rather than automatic: use scopes, and make the scope mandatory in the build. That can be enforced with a CI check that fails when a scoped package resolves to a host outside the allowlist, or when an unscoped package with an internal-looking name resolves to the public registry. The mechanism exists; it just has to be wired up.

## How PyPI resolves a name when there is no namespace

PyPI has no scopes. A package name is global and flat, so `requests` is `requests` and there is no `@mycompany/requests` equivalent. The pip documentation describes index configuration through `--index-url`, which replaces the default index, and `--extra-index-url`, which adds additional indexes ([pip install options](https://pip.pypa.io/en/stable/cli/pip_install/)).

The distinction between those two flags is the core of the PyPI risk. `--extra-index-url` is additive: pip collects candidates from every configured index and the resolver selects among them. If an attacker publishes a package on PyPI with the same name as an internal package and a higher version, pip can prefer the public one. `--index-url` pointing at a single index that proxies PyPI avoids the ambiguity because there is only one source of truth.

```bash
# Risky: pip may resolve from either index
pip install --index-url https://pypi.org/simple \
            --extra-index-url https://pypi.internal.example.com/simple mypackage

# Safer: one index that proxies both, with internal packages taking precedence
pip install --index-url https://pypi.internal.example.com/simple mypackage
```

The second form requires the internal index to proxy PyPI and serve internal packages from the same endpoint. Repository managers such as Artifactory, Nexus, and devpi can be configured this way, but their precedence rules differ and need to be tested rather than assumed. The point is that on PyPI the defense is architectural — you control the index and its resolution order — rather than syntactic. There is no scope to pin.

## Head-to-head: where each ecosystem gives you leverage

The axes that matter are namespace ownership, client-side resolution control, registry-side namespace protection, and the maturity of tooling for enforcing a single source of truth.

| Axis | npm | PyPI |
|---|---|---|
| Namespace model | Scoped (`@scope/name`) and unscoped | Flat, no namespaces |
| Client resolution control | Scope-to-registry mapping in `.npmrc` | Index URL configuration; `--extra-index-url` is additive |
| Registry-side namespace protection | Scope ownership is tied to the npm organization; unscoped names are first-come | No namespace reservation; name squatting is possible |
| Enforcement tooling | Lockfiles record resolved URLs; CI can check registry host per package | Lockfiles pin versions and hashes; index origin is recorded by some tools and not others |
| Typical failure mode | Unscoped internal package resolved from the public registry in a fresh environment | `--extra-index-url` lets a higher public version win |

The asymmetry is the takeaway. npm gives you a syntactic handle — the scope — that maps directly to a registry URL. PyPI gives you no such handle, so you have to control the index itself. That does not make PyPI less secure in principle, but it does mean the mitigation is different and easier to get wrong when porting an npm mental model.

## The lockfile question: does pinning actually help?

Lockfiles are often presented as the answer to dependency confusion. They help, but not in the way teams assume. npm's `package-lock.json` records the resolved version and, for each dependency, a `resolved` URL. A fresh `npm ci` installs from the lockfile rather than re-resolving ranges, so a committed lockfile prevents a silent switch to the public registry for packages already recorded in it ([npm ci](https://docs.npmjs.com/cli/v10/commands/npm-ci)).

The limit is that lockfiles only protect what is already in them. The attack often lands during the first install of a new internal package, or when a developer adds a dependency without regenerating the lockfile. In Python, `requirements.txt` with pinned versions and hashes, generated for example by `pip-compile --generate-hashes`, protects against tampering with a known package, but it does not record which index a package came from ([pip-tools](https://pip-tools.readthedocs.io/en/latest/)). If an attacker publishes a higher version of an internal package on PyPI and the requirements file pins the internal version, the pin holds. If it pins a range, or the internal version is unavailable in the environment, it does not.

Whether lockfiles should record index origin as a first-class field is the more interesting question. npm's `resolved` URL is a de facto origin record. Python lockfile formats vary: Poetry's lockfile records a source repository per package, while pip-tools output carries hashes but not origin. That gap is worth knowing when choosing tooling, because it determines whether a CI check can answer "where did this package come from?" without extra instrumentation.

## Registry-side controls: what each registry actually offers

On npm, scope ownership is tied to an npm organization. If an organization owns `@mycompany` on the public registry, no one else can publish under that scope, which is why scoped packages are the recommended pattern for internal code. Unscoped names have no such protection: the first publisher wins, and npm's dispute process is reactive.

PyPI has no equivalent reservation. Anyone can register any unused name, and the flat namespace is the current model. The practical implication is that if an internal package name is guessable and not already taken on PyPI, an attacker can take it. Defending on PyPI means either registering internal names on PyPI defensively or ensuring builds never consult PyPI for those names. The first option is a stopgap with ongoing maintenance cost and does not scale past a handful of names. The second is more reliable.

A private index that proxies PyPI and applies an allowlist or a precedence rule is the robust answer. The registry-side control is not on PyPI; it is on the proxy. That is a meaningful difference from npm, where the registry itself enforces scope ownership.

## A detection script to run against an npm lockfile

The most useful immediate step is an audit of which dependencies resolve from a public registry when they should not. The script below reads `package-lock.json`, flags scoped packages whose `resolved` URL is not the internal host, and flags unscoped packages with internal-looking names that resolve publicly. It is not a complete defense, but it surfaces the packages that are one misconfiguration away from being hijacked.

```javascript
// audit-lockfile.js — run with: node audit-lockfile.js
const fs = require('fs');

const INTERNAL_HOST = 'npm.internal.example.com';
const lock = JSON.parse(fs.readFileSync('package-lock.json', 'utf8'));

const offenders = [];
for (const [name, info] of Object.entries(lock.packages || {})) {
  if (!name || name === '') continue; // root
  const resolved = info.resolved || '';
  const isScoped = name.startsWith('@');
  const isInternalHost = resolved.includes(INTERNAL_HOST);
  // Flag scoped packages not on internal host, and unscoped packages that look internal
  if (isScoped && !isInternalHost) {
    offenders.push({ name, resolved, reason: 'scoped but not internal' });
  }
  if (!isScoped && /mycompany|internal/i.test(name) && !isInternalHost) {
    offenders.push({ name, resolved, reason: 'unscoped internal-looking name' });
  }
}

if (offenders.length) {
  console.error('Potential dependency confusion risks:');
  for (const o of offenders) console.error(`- ${o.name} -> ${o.resolved} (${o.reason})`);
  process.exit(1);
} else {
  console.log('No obvious risks found in lockfile.');
}
```

For Python, the equivalent check is to inspect `poetry.lock` for the per-package source field, or to run `pip download --no-deps -d /tmp/pkg <name>` against the configured index and inspect the URL it fetched. Neither is as clean as the npm lockfile, which is itself a signal about the relative maturity of origin tracking in the two ecosystems.

## Measuring exposure rather than guessing

Claims about how exposed a codebase is should come from instrumentation, not intuition. Three measurements are worth setting up.

First, count the packages in each lockfile whose origin differs from the expected origin. For npm, that is the script above. For Python, parse the lockfile and compare each package's recorded source against the allowlist. Record the count per repository and track it over time; a rising count is a regression.

Second, log index resolution at the proxy. A repository manager that proxies PyPI can log which upstream served each request. Compare the log against the list of names the organization considers internal. A request for an internal name that was served by the upstream PyPI proxy rather than the internal repository is exactly the event to alert on.

Third, test the failure mode directly in a disposable environment. Remove the `.npmrc` or the pip index configuration, run an install with a lockfile present, and observe whether the install succeeds and from where. This reproduces the "fresh CI container" scenario rather than assuming it behaves like a developer laptop.

None of these measurements requires a benchmark. They produce counts and log lines that either match the expected configuration or do not.

## Failure-mode analysis: how the defenses break

Each mitigation has a characteristic way of failing, and knowing the failure mode is more useful than knowing the mitigation exists.

The npm scope defense fails through drift. A new internal library gets published unscoped because the publishing pipeline never enforced the scope, or a `.npmrc` is missing from a container image because the build copied only `package.json`. The lockfile still records the public URL, so `npm ci` faithfully installs the attacker's package. The control that catches this is a CI gate on the lockfile contents, not a policy document.

The PyPI proxy defense fails through fallback. A proxy configured to serve internal packages first and fall through to PyPI will do exactly that when an internal package is missing or renamed. The fallback is often intentional — it keeps builds working when an internal package is temporarily unavailable — but it is also the path the attack takes. The control that catches this is proxy-side logging with an alert on internal names served upstream.

The lockfile defense fails through staleness. A lockfile protects the dependency graph as recorded, but a developer who runs `npm install <new-package>` or `pip install <new-package>` outside the lockfile workflow bypasses it entirely. The control is to make lockfile regeneration part of the review process and to run installs in CI with the frozen or locked mode that fails when the lockfile and manifest disagree.

## A decision checklist

Use the following to choose a primary defense. It is written as questions because the right answer depends on the build.

- Is every internal npm package published under an organization-owned scope? If not, the scope defense is not yet available and publishing policy is the first fix.
- Does CI install with the lockfile-enforcing command (`npm ci` rather than `npm install`)? If not, the lockfile provides no guarantee in CI.
- Does every Python build use a single `--index-url` pointing at a proxy with defined precedence? If `--extra-index-url` appears anywhere in CI configuration, treat that as an open finding.
- Does the proxy log which upstream served each internal name, and is there an alert when the answer is the public upstream?
- Can a new engineer reproduce a build from a clean container using only committed configuration files? If not, the configuration that protects resolution is not actually committed.

## The 30-minute audit

Open the repository's `.npmrc` and `package-lock.json`, or `pyproject.toml` and `poetry.lock` for a Python project. Run the audit script above, or for Python grep the lockfile for source entries and compare them against the expected internal repository. Count how many packages you believe are internal but resolve from a public registry. If the count is greater than zero, the next commit should close that gap: add the scope mapping or move the build to a single proxied index, then re-run the audit to confirm the count is zero.
===
