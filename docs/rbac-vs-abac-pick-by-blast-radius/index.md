# RBAC vs ABAC: pick by blast radius

Role-based access control and attribute-based access control are often framed as a maturity ladder: start with RBAC, graduate to ABAC. For most service teams that framing misleads. The two models fail in opposite directions, and the right choice depends less on how many roles exist than on how badly a wrong `allow` hurts.

RBAC encodes permissions as roles. A principal holds roles; a role carries permissions; the policy engine checks membership. The decision is coarse and cheap: a lookup, usually a cache hit. ABAC encodes permissions as attributes and rules. A principal has attributes (department, clearance, tenant, region, device posture); a resource has attributes (owner, classification, environment); the request has environmental attributes (time, network path, origin). The engine evaluates a policy expression over those attributes. The decision is fine-grained and more expensive: attribute resolution, policy evaluation, and a much larger test surface.

The failure this article addresses is the one teams meet months after launch: they chose RBAC for simplicity, then bolted on exceptions until the role graph became an attribute system written in the worst possible notation — role names. Or they chose ABAC for security, then found that no one could explain why a given request was allowed.

## Where the two models diverge

The comparison that matters is not "simple versus complex." It is where the decision logic lives and what happens when it is wrong.

| Dimension | RBAC | ABAC |
|---|---|---|
| Decision input | Role membership | Attributes of principal, resource, environment |
| Typical cost | One lookup, cache-friendly | Multiple attribute fetches, policy evaluation |
| Failure mode | Role explosion; accidental privilege via a broad role | Policy bug silently grants or denies; hard to reproduce |
| Auditability | "User is in role X" is easy to explain | "Why was this allowed?" requires tracing attribute values at decision time |
| Change cost | Adding a role is cheap; removing one is expensive | Changing a policy affects every request that matches it |
| Best fit | Stable job functions, coarse boundaries | Context-dependent access, multi-tenant, regulatory scoping |

RBAC's blast radius is a role. If `billing-admin` accidentally includes `refund:any`, every holder of that role can issue refunds until someone notices. ABAC's blast radius is a policy expression. If a rule says `resource.tenant == principal.tenant` and the attribute resolver returns an empty string for a missing tenant, every request with a missing tenant attribute matches. The second failure is quieter and wider.

That asymmetry supports a specific default: use RBAC for the coarse boundary (which service, which environment, which job function) and reserve ABAC for the narrow cases where context genuinely changes the answer. Do not build one system to do both jobs.

## Prerequisites before writing a single policy

Neither model can be designed without three things in place. Skipping them is the most common reason an access-control project stalls.

**1. A stable principal identifier.** Every request must carry a verifiable identity — a signed token, a mutual-TLS client certificate, or a cloud IAM identity — with a subject claim that does not change when a user changes their email. If services key permissions off usernames or email addresses, renames and aliases will silently break policy. The OAuth 2.0 authorization framework defines the access token as the bearer credential carrying such claims ([RFC 6749](https://www.rfc-editor.org/rfc/rfc6749)), and the JWT profile defines the claim set ([RFC 7519](https://www.rfc-editor.org/rfc/rfc7519)).

**2. A resource model with typed attributes.** For each resource type, know which fields are safe to use in a policy and which are user-controlled. A `tenant_id` that comes from a request body is not an attribute; it is an attacker-controlled string. Only attributes resolved server-side from a trusted store belong in a policy.

**3. A decision point testable in isolation.** Whether the implementation uses a policy library or hand-rolled checks, the authorization decision must be a pure function callable from a unit test with fabricated inputs. If the only way to test a policy is to deploy it, it will not be tested.

A useful inventory before choosing: list every distinct `(verb, resource)` pair the services expose. For each, ask whether the answer depends only on who the caller is (RBAC candidate) or also on properties of the resource or the request context (ABAC candidate). Teams that do this honestly typically find that most checks are role-shaped and the remainder are contextual. That ratio, not a vendor whitepaper, should drive the design.

## Step 1: model the coarse boundary as roles

Start with roles that map to job functions, not to individual permissions. A role called `support-agent` is a job function. A role called `can-read-orders-and-refund-under-50` is a policy in disguise, and it will multiply.

The implementation is deliberately boring. Here is a minimal, runnable RBAC check in Python that can be dropped into a service and tested today:

```python
from dataclasses import dataclass, field
from typing import Dict, Set

@dataclass(frozen=True)
class Principal:
    subject: str
    roles: Set[str] = field(default_factory=set)

# role -> set of "verb:resource" permissions
ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    "support-agent": {"read:order", "read:customer"},
    "billing-admin": {"read:invoice", "write:invoice", "refund:any"},
    "auditor": {"read:order", "read:invoice", "read:audit_log"},
}

def allowed(principal: Principal, action: str, resource: str) -> bool:
    needed = f"{action}:{resource}"
    for role in principal.roles:
        if needed in ROLE_PERMISSIONS.get(role, set()):
            return True
    return False

# --- tests ---
assert allowed(Principal("u1", {"support-agent"}), "read", "order")
assert not allowed(Principal("u1", {"support-agent"}), "refund", "any")
assert allowed(Principal("u2", {"billing-admin"}), "refund", "any")
```

The point is the shape, not the code. The decision is a set membership test with no I/O. Cache the role set per request (it usually arrives in the token) and the check costs almost nothing. That cheapness is RBAC's real advantage and the reason it should carry the majority of checks.

**Gotcha — role explosion.** This is the most commonly reported RBAC failure. It starts when a customer asks for a role that is "like `editor` but can't delete." You add `editor-no-delete`. Then `editor-no-delete-eu`. Within a year there are hundreds of roles whose names encode policy. The tell is role names containing conjunctions (`and`, `except`, `only`) or environment suffixes. When that appears, stop adding roles and move the varying dimension into attributes — the next step.

**Gotcha — the broad base role.** A quieter problem than explosion is a default role such as `employee` or `user` that every principal receives and that accumulates permissions over time. The blast radius is then "everyone." Review base roles on a schedule and keep them to resources with no confidentiality or integrity requirement.

## Step 2: push contextual rules into ABAC, narrowly

ABAC earns its complexity when the decision depends on a property of the resource or the request that is not stable per user. Multi-tenant isolation is the clearest case: the same `support-agent` role should read orders in tenant A but not tenant B, and tenant membership is a property of the request, not of the role.

A common pattern keeps RBAC for the verb and adds one ABAC rule for the scope. Here is a self-contained evaluator that combines both, using only the standard library:

```python
from dataclasses import dataclass
from typing import Any, Dict, Optional

@dataclass(frozen=True)
class RequestContext:
    principal_attrs: Dict[str, Any]
    resource_attrs: Dict[str, Any]
    env_attrs: Dict[str, Any]

def evaluate(ctx: RequestContext, action: str, resource_type: str) -> bool:
    # Coarse gate: some role must grant the verb at all.
    roles = ctx.principal_attrs.get("roles", set())
    needed = f"{action}:{resource_type}"
    if not any(needed in ROLE_PERMISSIONS.get(r, set()) for r in roles):
        return False

    # Contextual gate: tenant isolation. Missing tenant attrs deny, never allow.
    p_tenant = ctx.principal_attrs.get("tenant_id")
    r_tenant = ctx.resource_attrs.get("tenant_id")
    if p_tenant is None or r_tenant is None:
        return False
    if p_tenant != r_tenant:
        return False

    # Contextual gate: environment. Production writes require a known-good path.
    if action == "write" and ctx.env_attrs.get("environment") == "prod":
        if ctx.env_attrs.get("network_zone") not in {"internal", "vpn"}:
            return False

    return True
```

The critical detail is the `is None` check. An ABAC engine that treats a missing attribute as "no constraint" is a security hole, because the attacker's easiest move is to make the attribute disappear. Deny on missing, always.

**Gotcha — attribute spoofing.** If `tenant_id` is read from a request header, a query parameter, or a JSON body, the policy is decorative. Attributes used in policy must be resolved server-side: from the authenticated token's claims, from a lookup against a trusted store keyed by the verified subject, or from the resource record itself. A common failure mode is a service that trusts `X-Tenant-Id` because "the gateway sets it" — until someone reaches the service directly through a misconfigured load balancer.

**Gotcha — attribute freshness.** ABAC reads live state, which is a feature and a hazard. If a user is removed from a tenant in the identity store, the next decision reflects it; that is the advantage over a cached role. But if the attribute store is unavailable, the engine must have a defined behavior. The safe default is fail-closed for high-impact actions and fail-closed with an alert for everything else; fail-open turns an availability incident into an authorization incident.

## Step 3: make the decision explainable

ABAC's reputation problem is that nobody can answer "why was this allowed?" after the fact. Fix this at design time, not during an incident.

Return a decision object, not a boolean, from the authorization function. At minimum, record the rule that matched, the attribute values used, and the engine version. This is cheap to add and expensive to retrofit.

```python
from dataclasses import dataclass, field
from typing import Dict, Optional

@dataclass
class Decision:
    allowed: bool
    reason: str
    matched_rule: Optional[str] = None
    attributes_used: Dict[str, object] = field(default_factory=dict)

def decide(ctx: RequestContext, action: str, resource_type: str) -> Decision:
    attrs = {
        "principal_tenant": ctx.principal_attrs.get("tenant_id"),
        "resource_tenant": ctx.resource_attrs.get("tenant_id"),
    }
    if not evaluate(ctx, action, resource_type):
        return Decision(False, "denied by policy", None, attrs)
    return Decision(True, "allowed", "tenant_isolation", attrs)
```

Log the `Decision` on every denied request and sample it on allows. When a customer reports a 403, the log line shows whether the role gate or the tenant gate fired. Without this, debugging ABAC becomes guesswork, and teams respond by loosening policies — the worst possible outcome.

## Edge cases that break both models

**The service-to-service caller.** A background job or another service often has no human role. Teams commonly give it a broad `service-admin` role, which reintroduces the blast-radius problem at machine scale. Prefer a dedicated principal per service with the minimum permission set, and treat its credentials like any other secret.

**The impersonation and support-access path.** When support staff act as a customer, the principal is ambiguous: whose attributes apply? Decide explicitly. A workable rule is that the effective principal is the customer, with an additional `actor` attribute recording the support agent, and the policy requires the actor to be support staff for the action. Do not model impersonation as "support agent has all customer roles."

**The deleted or disabled principal.** Role membership cached in a token outlives role revocation. If a token is valid for an hour and a role is removed, the user keeps the role for up to an hour. Either keep token lifetimes short or check a revocation list at the decision point for high-impact actions. This is a documented trade-off in every stateless-token system, not a bug in RBAC.

**The empty attribute set.** Covered above, but worth repeating because it is the single most common ABAC vulnerability: a missing attribute must deny. Write a test for it: `assert not evaluate(ctx_without_tenant, "read", "order")`.

**Cross-tenant resource identifiers.** If resource IDs are guessable (sequential integers), an ABAC tenant check is the only defense against enumeration. If they are unguessable UUIDs, the tenant check is still required — do not rely on obscurity. The check is one comparison; keep it.

**The policy change without a test.** A policy expression edited in production is a code change without review. Treat policy files as source: version them, require review, and run the decision-table tests in continuous integration. Policy-as-code tooling exists precisely to make this possible; the Open Policy Agent project documents testing policies against fixture inputs ([Open Policy Agent documentation](https://www.openpolicyagent.org/docs/latest/)).

## Deciding between the two: a checklist

Use this to assign each check to a model. It is deliberately short.

- Does the answer depend only on who the caller is, and is that stable over months? → RBAC.
- Does the answer depend on a property of the resource (owner, tenant, classification)? → ABAC for that dimension, with RBAC still gating the verb.
- Does the answer depend on the request environment (network zone, time, device)? → ABAC, and expect to explain denials to users.
- Will the varying dimension produce more than a handful of role variants? → ABAC.
- Is the attribute resolvable server-side from a trusted store? → If no, fix that first; neither model is safe.
- Can the decision be expressed as a pure function with fabricated inputs? → If no, refactor before choosing.

## Verifying the design before it ships

An access-control system cannot be proven correct by reading it. Three kinds of tests cover most of the risk, and they are cheap to write.

**1. Decision table tests.** For each `(role, action, resource, context)` tuple that matters, assert allow or deny. Derive the table from the inventory built in the prerequisites. A service with 20 `(verb, resource)` pairs and 5 roles yields a table that can be written in an afternoon.

**2. Negative tests for missing attributes.** For every attribute referenced in a policy, write a test where it is absent and assert deny. This catches the empty-string bug that a happy-path test never will.

**3. Property tests for the tenant invariant.** If tenant isolation is a rule, assert that for randomly generated principals and resources, `allowed` implies `principal.tenant == resource.tenant` (or an explicit cross-tenant grant exists). A property test over a few thousand generated cases finds the policy branch that was forgotten.

To measure the cost side rather than guess at it, instrument the decision function with a histogram of wall-clock time and a counter of attribute-store calls per decision, then compare the RBAC-only path against the combined path under production-like load. The relevant numbers are the p99 decision latency and the attribute-store request rate; both are visible in any metrics system without a bespoke benchmark.

A verification checklist that applies to any decision function:

- Every check is a pure function of inputs that can be fabricated in a test.
- Missing attribute implies deny, with a test proving it.
- Every deny path emits a reason string naming the rule.
- Role and attribute changes take effect within a stated, documented window.
- Service-to-service principals have their own minimal roles, not a shared admin role.
- Policy files are versioned, reviewed, and tested in CI.

If any of these is false, fix it before adding features. An access-control system that cannot be tested is a liability regardless of which model it claims to implement.

## Worked example: assigning a refund check

*Illustrative example.* A payments service exposes `refund:payment`. The naive design gives the `billing-admin` role `refund:any`, and every billing administrator can refund any payment in any tenant. The blast radius of a mistaken grant is the entire customer base.

The redesign splits the check into two gates. The role gate keeps `refund:payment` on `billing-admin`, so the verb is still role-shaped and cheap. The context gate adds two attributes: `payment.tenant_id` from the payment record, and `principal.tenant_id` from the token. The decision is allowed only when both are present and equal, or when the principal also holds an explicit `cross_tenant_refund` grant recorded in the trusted store. Refunds above a threshold add a third gate on `payment.amount`, which is a resource attribute and therefore ABAC.

The reasoning is visible in the assignment: verb → RBAC, scope → ABAC, magnitude → ABAC. Each dimension fails independently. A bug in the tenant rule cannot grant a refund verb the role does not hold, and a bug in the role table cannot cross a tenant boundary the context gate enforces. That separation, not the choice of one model over the other, is what limits the blast radius.

## The next 30 minutes: inventory the checks

Open the authorization module of one service — the file where `allowed` or `authorize` is defined — and list every `(verb, resource)` pair it checks, marking each as role-shaped (depends only on who the caller is) or context-shaped (depends on the resource, tenant, or request environment). That list is the RBAC/ABAC boundary. If more than a handful of pairs are context-shaped, there is an ABAC problem hiding inside the role names, and the next step is to extract the varying dimension into a server-resolved attribute with a deny-on-missing test.
