# Session-sticky routing

The router scores every request on its own. In a multi-turn
conversation that means turn 3 can go to the strong model and turn 4 to
the weak one: the provider's prompt cache for the conversation is thrown
away at every flip, and answer quality changes from turn to turn. Agent
harnesses, which send many turns of one long context, feel this most.

With `session_affinity:` enabled, a request that names a session is
steered by what the earlier turns of that session were given.

## Naming a session

A request names its session the same way it does for KV-slot pinning:
the `X-RouteLLM-Session` header, else `metadata.session_id` in the body
(a non-empty string of at most 256 characters). A request that names no
session is routed exactly as before.

## Modes

```yaml
session_affinity:
  enabled: true
  mode: endpoint     # endpoint | floor
  ttl_s: 1800        # idle seconds before a binding is dropped
  max_sessions: 10000
```

`endpoint` (default) reuses the endpoint that served the session's
previous turn. At each level of the tier walk, the side that leads to
that endpoint is taken without running the router. When the endpoint is
a member of a candidate pool, it is moved to the front of its side.

`floor` never routes a session below the strongest side it has been
served at a level. Once a level has served its strong side, that side is
taken at that level from then on; below it, and at every level still on
its weak side, the router decides as usual. A session can always move
up.

Unknown keys are refused at startup, as for every other section.

## What stickiness never does

Stickiness only replaces a router's choice between two sides the
request was already going to choose between. Everything else runs as it
does without it:

- **Checks first.** A binding is used only if the bound endpoint passes
  every check a fallback candidate passes for this request: capability
  requirements, the data class's reach and jurisdiction, routing-policy
  deny tags and egress gates. It must also not be cooling after a rate
  limit, nor behind an open circuit breaker. If any check fails, the
  request is routed normally and the session is rebound. A turn that
  suddenly needs vision the bound endpoint lacks goes where any vision
  request would.
- **No wider reach.** The bound endpoint must be on the route this
  request takes. A request that names another tier is routed in that
  tier; a request whose class may not use a tier is refused exactly as
  it would be anyway. A model name with an explicit router and threshold
  (`default:router-mf-0.3`) still validates the router, and sticks only
  within the tier it names.
- **Fallback intact.** If the bound endpoint fails upstream, the normal
  candidate walk continues (pool, then sibling), and the session is
  rebound to whichever endpoint actually answered.
- **Bound on success only.** The binding is written once an endpoint
  has answered. For a stream, that is when its first chunk has arrived,
  the point after which the endpoint can no longer be replaced. The
  canary (`canary:`) still fires at its rate for a bound session and is
  tried before the bound endpoint, but its response does not move the
  binding ([traffic.md](traffic.md)). A response served from the cache
  does not write one.
- **Isolated.** A binding is keyed on the authenticated caller, the
  request's effective data class and the session id, the same isolation
  the response cache uses. One caller cannot read or steer another's
  binding by sending the same session id, and a session's binding under
  one class is invisible under another. With auth off, every caller
  shares the unauthenticated namespace. Only a digest of the key is
  stored, never the session id.
- **Shadows excluded.** Shadow comparison calls neither read nor write
  bindings.

## Turning it off for one request

Send `X-RouteLLM-Session-Affinity: off`. That request neither reads nor
writes its session's binding.

## Observability

The first entry of the decision path (`routellm.path`, the
`x-routellm-path` response header, the routing log line and the audit
event's `routing` summary) records the outcome:

| `sticky` | Meaning |
|----------|---------|
| `miss` | the session had no binding yet; one is written on success |
| `hit` | the binding was applied |
| `rebound` | the binding could not be used, or the bound endpoint failed; `sticky_reason` says why |
| `off` | the request opted out |

`sticky_reason` is `capability:<requirement>`, `policy:<class>:<why>`,
`gate:<name>:<why>`, `cooling`, `breaker`, `route` (the bound endpoint
is not on this request's route) or `fallback` (it failed upstream and
another endpoint answered). A level whose side was taken by the binding
rather than by its router carries `sticky_side` and a `win_rate` of
null.

## Limits

- Bindings are held in memory, in the server process. They are lost on
  restart and are not shared between workers: behind several workers or
  replicas, a session sticks only as far as requests land on the same
  process. A config reload keeps them, except bindings to an endpoint the
  new config removed.
- At most `max_sessions` bindings are kept; past that, the least
  recently used is dropped. A binding unused for `ttl_s` seconds expires.
- The synchronous `Controller.completion` does not take a session and is
  never steered; the server's chat route (and so every dialect adapter on
  it) is.

---

**Next:** [cache.md](cache.md) to answer repeats without a model call;
[prompt-caching.md](prompt-caching.md) for the provider cache that stickiness protects. ·
[Docs index](README.md)
