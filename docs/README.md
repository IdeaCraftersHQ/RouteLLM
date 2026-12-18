# RouteLLM docs

Read top to bottom: each section assumes the one before it. Stop when the gateway does what you
need; come back for the next layer later.

## 1. Run it

| Page | Read when |
|---|---|
| [README quickstart](../README.md) | First contact: install, start the server, send a request |
| [deploy.md](deploy.md) | Running it for real: Docker, Compose, app factory, config reload, exit codes |
| [Business deployment runbook](runbooks/business-deployment.md) | End-to-end LAN + VPN gateway with auth, budgets, audit |

## 2. Point clients at it

| Page | Read when |
|---|---|
| [dialects.md](dialects.md) | A client speaks Anthropic, Responses, Gemini, Ollama, Bedrock or Cohere |
| [embeddings.md](embeddings.md) | Serving `POST /v1/embeddings` or a dialect's embed route |

## 3. Control who gets what

| Page | Read when |
|---|---|
| [access.md](access.md) | Caller identity (static keys, service keys, OIDC), provider credentials, per-group rules |
| [app-keys.md](app-keys.md) | Self-service application keys: request, approval, expiry, OIDC admin API |
| [quotas.md](quotas.md) | Budgets, rate limits, spend reports, what a refused caller sees |
| [redact.md](redact.md) | Personal data or secrets in prompts: detect, block or redact before cloud egress |
| [payments.md](payments.md) | An upstream charges per call over x402: wallet, per-payment caps, total budget |

## 4. Keep it up

| Page | Read when |
|---|---|
| [resilience.md](resilience.md) | Failure classes, retries, first-token cutoff, per-endpoint concurrency |
| [keys-and-groups.md](keys-and-groups.md) | Several credentials behind one endpoint, or weighted sibling endpoints |
| [request-fallbacks.md](request-fallbacks.md) | Callers naming their own fallbacks per request |
| [traffic.md](traffic.md) | Rule-based pairs and canary traffic from the config file |
| [sessions.md](sessions.md) | Multi-turn sessions flip models; keep them on one endpoint |

## 5. Spend less

| Page | Read when |
|---|---|
| [cache.md](cache.md) | Response cache: sizing, eviction, expiry, invalidation, several workers |
| [prompt-caching.md](prompt-caching.md) | Provider prompt caches: markers, auto-inject, cached-token pricing |
| [Traces to quality runbook](runbooks/traces-to-quality.md) | Replace hand-typed `quality:` numbers with measured ones |
| [routing-eval.md](routing-eval.md) | Replay recorded outcomes through a tier config and see whether the routing pays |

## 6. See what it does

| Page | Read when |
|---|---|
| [metrics.md](metrics.md) | Prometheus scrape of requests, routing, breakers, spend |
| [tracing.md](tracing.md) | OpenTelemetry spans per request and upstream attempt |
| [performance.md](performance.md) | What the gateway adds to latency and CPU, and how it was measured |
| [state.md](state.md) | What is per process, what is shared across workers, and the `state:` store |
| [architecture.md](architecture.md) | Every stage a request passes, in order, with what can refuse it and the status |

## 7. Extend it

| Page | Read when |
|---|---|
| [adapters.md](adapters.md) | Writing a new client dialect |
| [DOCBLOCK_STYLE.md](DOCBLOCK_STYLE.md) | Writing docstrings in this codebase |

## Where config lives

Every section above maps to a key in the server config. `config.example.yaml` at the repo root is
an annotated sample of every key; it is never read automatically. `python -m routellm.config
paths` shows which config files are in play, `python -m routellm.config show` the merged result.
