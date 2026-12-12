# Traffic rules and canary

Two ways to take a request out of the normal tier walk, both set in the
config file (or through the Python API, see the end of this page):

- a **traffic rule** replaces the tier tree for the requests it matches
  with a pair of its own;
- the **canary** sends a share of requests to one endpoint first.

Both are checked against the registry at startup and held to the same
class, egress-gate and capability checks as a tier's sides.

## Traffic rules

```yaml
traffic:
  rules:
    - name: refactor                 # optional; unique; recorded on the path
      pattern: "refactor|unit test"  # regex, case-insensitive
      strong: cloud_strong
      weak: local_glm
    - max_output_cap: 256            # unnamed: recorded by its index, 1
      strong: local_glm
      weak: ollama_qwen
```

Rules are tried in order and the first match wins. A rule matches when
every condition it sets holds; a rule with none matches every request.

| Key | Meaning |
|-----|---------|
| `name` | Label on the decision path, audit event and trace. Optional; the rule's index when unset. |
| `pattern` | Regex searched, case-insensitively, in the prompt text (the last message's text parts). |
| `min_output_cap` | The request's output cap must be at least this. A request that sets no cap fails it. |
| `max_output_cap` | The request's output cap must not exceed this. A request that sets no cap passes it. |
| `strong`, `weak` | Registry endpoints. Not tiers and not groups: the rule's pair is routed flat, one router call between the two sides, and a tier there would never be walked. |

The output cap is the caller's limit on the answer's length:
`max_completion_tokens` when the request sets it, else `max_tokens`.
Neither bound reads the length of the prompt. `min_tokens` and
`max_tokens` are not rule keys and refuse to start, naming these two.

A matching rule's pair is routed with the router and threshold the
addressed tier would have used at its root level (else the request's,
else the server defaults). The other side of the pair is the fallback.
Intent middleware is not consulted for a request a rule matched.

## Canary

```yaml
canary:
  enabled: true
  endpoint: local_glm   # a registry endpoint
  weight: 0.05          # share of requests, 0 to 1
```

Each request is sent to the canary first with probability `weight`,
drawn independently per request: the draw is not tied to a caller or a
session. When the canary fails, the request moves on to the endpoint
routing picked, then that pick's fallback, as it would have without the
canary. A canary is never recorded as a fallback. Its answer may be
cached and is traced with `is_canary: true`.

The canary applies to every request, including one a traffic rule
matched. A disabled section (`enabled: false`) is still checked, so a
typo in it stops startup before anyone turns it on.

### Canary and session affinity

With `session_affinity:` on, the canary still fires at its rate for a
request whose session is bound: for that one request it is tried before
the bound endpoint. Its answer never changes the binding, so the next
turn without the canary returns to the endpoint the session was bound
to, and a session whose first answer came from the canary has no
binding yet. Under the `floor` mode, the canary likewise raises no floor.

## Checks

At startup, refused with a message naming the rule (`traffic.rules[<i>]`
and its name) or `canary.endpoint`, and the key:

- an unknown key in `traffic:`, in a rule or in `canary:`;
- a `strong`, `weak` or `endpoint` that is not a registry endpoint, or
  that is a tier or a group;
- a `pattern` that does not compile; a negative `min_output_cap` or
  `max_output_cap`, or `min_output_cap` above `max_output_cap`; two
  rules with one name;
- a `weight` outside 0 to 1; an enabled canary with no `endpoint`.

Under a `policy:`, every endpoint a rule or the canary names must fit
the reach and `jur` of every class, as tier leaves must, or the server
refuses to start listing class, rule (`traffic rule 0 ('refactor')`) or
`canary_model`, leaf and tag. With `strict_registry` the names are held
to the registry as well.

Per request, each side of a matched rule and the canary pass the check
a tier's sides pass (`Controller._can_serve`): the request's class
(reach and `jur`), every egress gate and the capabilities the request
needs. A rule side that fails is not chosen and the other side is
forced (recorded as `capability_forced`, with a `policy:` or `gate:`
reason when that is what failed); when neither side passes the request
is refused, `403` for a class or gate. A canary that fails the check is
skipped and the routed pick serves. No rule and no canary is a way
around the policy.

## What is recorded

| Where | Rule | Canary |
|-------|------|--------|
| Decision path and `x-routellm-path` header (single flat entry for a rule; last entry for the canary) | `pair_from: traffic_rule`, `traffic_rule: <name or index>` | `canary: <endpoint>` |
| Audit event, `routing` | `pair_from`, `traffic_rule` | `canary` |
| Trace (`traces:`) | the path above | the path above, and `routellm.is_canary` when the canary answered |
| Request span (`telemetry:`) | `routellm.pair_from`, `routellm.traffic_rule` | `routellm.canary` |

`canary` names the canary chosen for the request. When it then failed,
the audit `walk` shows it as `failed` and `endpoint` names who answered.

## Python API

```python
from routellm.controller import Controller
from routellm.quality import CanaryConfig, QualityManager
from routellm.traffic import TrafficManager, TrafficRule

controller = Controller(
    routers=["mf"],
    endpoints=registry,
    traffic_manager=TrafficManager(
        rules=[
            TrafficRule(
                name="refactor",
                pattern="refactor",
                strong_model="cloud_strong",
                weak_model="local_glm",
            )
        ]
    ),
    quality_manager=QualityManager(
        canary_config=CanaryConfig(enabled=True, canary_model="local_glm", weight=0.05)
    ),
)
```

What the config file cannot express:

- **Raw model names.** Outside `strict_registry`, `TrafficRule` and
  `CanaryConfig` accept a litellm model string that is no registry
  endpoint. The config takes endpoints only, so every name is checked at
  startup and carries the tags the policy checks read.
- **Canary answer validation.** `QualityManager.validate_canary` accepts
  every answer. Override it in a subclass to reject one: the canary then
  counts as failed for that request and the pick serves. It runs for
  non-streamed answers, on `Controller.acompletion` (the server's path)
  and on the synchronous `Controller.completion` alike; a streamed
  answer is never checked.
- **Load balancers.** `TrafficManager(load_balancers=...)` has no config
  form; weighted endpoint `groups:` cover the same need (see
  [keys-and-groups.md](keys-and-groups.md)).

---

**Next:** [sessions.md](sessions.md) to keep conversations on one endpoint;
[Traces to quality runbook](runbooks/traces-to-quality.md) to score canary answers. ·
[Docs index](README.md)
