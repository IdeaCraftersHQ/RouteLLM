# Business deployment — LAN + VPN

## Use case

Single LLM gateway on office LAN, reachable over VPN. Multi-dialect HTTP ingress on one port:
OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/embeddings`), Anthropic
(`/v1/messages`), Gemini, Ollama native (`/api/*`), Bedrock Converse/InvokeModel, Cohere v2,
`/v1/compare`, and gated media/OCR routes (`/v1/images/*`, `/v1/audio/*`, `/v1/ocr`).

Targets:

- one host on office LAN, reachable from VPN subnet over TLS-only `:443`
- local loopback runtime (Ollama / vLLM / `colibri`) for weak chat, prompt embeddings, and local
  data-class classification — zero cloud egress for `local` / `block` traffic
- cloud egress (OpenAI, Anthropic) only when data-class policy, egress gates, and caller access
  layers permit
- per-caller identity: employee OIDC JWTs (`auth.oidc`), static SHA-256 keys (`auth.keys_file`),
  and rotatable SQLite service tokens (`auth.service_keys_db`)
- hierarchical access control, group-pool / user budgets, and cross-worker RPM/TPM rate limits
  (`credentials:`, `access:`, `quota.db`)
- per-`(principal, effective_class)` response cache isolation (`cache.db`)
- optional offline PII and secret redaction before cloud egress (`redact:`)
- fail-closed append-only JSONL audit trail with keyed prompt HMAC and cost (`audit.jsonl`)

## Prerequisites

- Linux LAN host, static LAN IP, DNS name resolvable on LAN and VPN (e.g. `gateway.lan`). For
  container or Compose deployment, see [deploy.md](../deploy.md).
- TLS cert and key for `gateway.lan`. Internal CA (e.g. `step-ca`) preferred over self-signed.
- Reverse proxy: Caddy or nginx terminating `:443`, plus host firewall (`ufw` / `nftables`).
- VPN concentrator routing VPN subnet (e.g. `10.8.0.0/24`) to `:443` with split-horizon DNS.
- Python 3.11+ (`requires-python = ">=3.11"`).
- Local model server on loopback (`ollama` at `127.0.0.1:11434`, or OpenAI-compatible vLLM /
  `colibri`): weak chat model pulled, plus a local embedding model if using `mf` (1536-dim
  vectors), `sw_ranking`, or `cache.semantic_enabled: true`.
- Upstream provider keys in `/etc/routellm/secrets.env` (`0600`), never in YAML or client configs.
- Corporate OIDC issuer + JWKS URL/file for employee JWTs, and/or SHA-256 hashes for static keys.
- No `routellm` console binary exists; invoke all CLIs via
  `/opt/routellm/venv/bin/python -m routellm.<module>`.

## Components

| Component | Bind / Path | Purpose |
|---|---|---|
| Reverse proxy | `0.0.0.0:443` | TLS termination, LAN+VPN IP allowlist, SSE pass-through |
| `routellm.openai_server` | `127.0.0.1:6060` | Multi-dialect routing gateway |
| Local model runtime | `127.0.0.1:11434` | Local weak chat, prompt embeddings, decision classifier |
| System config + policy | `/etc/routellm/config.yaml`, `policy.yaml`, `keys.yaml`, `audit.key` | System-layer pinned governance, static SHA-256 keys, audit HMAC key |
| Corporate IdP | `auth.oidc` JWKS | Verifies employee JWT ID tokens and group claims |
| Service keys DB | `/var/lib/routellm/service_keys.db` (`0600`) | SQLite WAL rotatable service tokens (`routellm.admin keys`) |
| Quota & spend DB | `/var/lib/routellm/quota.db` (`0600`) | SQLite WAL budgets, RPM/TPM windows, `spend_ledger` (`routellm.admin report`) |
| Audit log | `/var/log/routellm/audit.jsonl` (`0600`) | Append-only JSONL per-request trail (`prompt_hmac`, `cost_usd`, no content) |
| Response cache | `/var/lib/routellm/cache.db` (`0600`) | SQLite WAL exact + semantic cache scoped by `(principal, effective_class)` |
| Redaction vault (opt.) | `/var/lib/routellm/redact/tokens.db` (`0600`) | Offline PII/secret placeholder store (optional AES-GCM encryption) |

Gateway and local runtime bind to loopback only; only reverse proxy `:443` faces LAN and VPN.

## Network topology

See [topology-v1.mmd](business-deployment/topology-v1.mmd).

LAN and VPN clients reach `https://gateway.lan/` with bearer tokens (`oidc` JWT, static key, or
`rk-svc-*` service key). Reverse proxy forwards to loopback `127.0.0.1:6060`. Gateway enforces
auth, data-class policy, access layers, quotas, and audit, then routes locally to loopback Ollama
or egresses to cloud providers.

## Steps

### 1. Install host runtime and gateway

Create service account and owner-only (`0700`) state/log directories:

```sh
sudo useradd --system --home /opt/routellm --shell /usr/sbin/nologin routellm
sudo install -d -o root -g routellm -m 0750 /etc/routellm
sudo install -d -o routellm -g routellm -m 0700 /var/lib/routellm /var/log/routellm
sudo install -d -o routellm -g routellm -m 0755 /opt/routellm
```

Install Ollama and pull local weak chat model (plus local embedding model if running `mf`,
`sw_ranking`, or semantic cache):

```sh
sudo apt-get install -y python3.11-venv ca-certificates curl openssl
curl -fsSL https://ollama.com/install.sh | sh
sudo systemctl enable --now ollama
ollama pull qwen3:8b
curl -sS http://127.0.0.1:11434/api/tags
```

Install gateway into `/opt/routellm/venv` (Python 3.11+). Copy extras verbatim: `serve` installs
FastAPI/uvicorn/MCP; `ml` installs Torch/Transformers required by `mf`, `bert`, `causal_llm`, and
`sw_ranking` (omit `ml` for threshold-only or `random` routing). Add `redact,redact-encrypt` for
PII redaction, `metrics` for `GET /metrics`, `telemetry` for OTLP/HTTP spans, or `pairing` for
`{select: ...}` tier selectors:

```sh
sudo -u routellm python3.11 -m venv /opt/routellm/venv
sudo -u routellm /opt/routellm/venv/bin/pip install --upgrade pip
sudo -u routellm /opt/routellm/venv/bin/pip install 'routellm[serve,ml]'
```

For containerized deployment (`Dockerfile` with `--build-arg EXTRAS=serve,ml`, mounting
`/etc/routellm/config.yaml:ro`), see [deploy.md](../deploy.md).

### 2. Terminate TLS and restrict ingress

Caddy (`/etc/caddy/Caddyfile`):

```caddy
gateway.lan {
    tls /etc/ssl/gateway.lan.crt /etc/ssl/gateway.lan.key
    @denied not remote_ip 10.0.0.0/24 10.8.0.0/24 127.0.0.1/8
    respond @denied 403
    encode gzip
    reverse_proxy 127.0.0.1:6060
}
```

nginx alternative (`/etc/nginx/conf.d/gateway.conf`):

```nginx
server {
    listen 443 ssl http2;
    server_name gateway.lan;
    ssl_certificate     /etc/ssl/gateway.lan.crt;
    ssl_certificate_key /etc/ssl/gateway.lan.key;

    allow 10.0.0.0/24;   # LAN
    allow 10.8.0.0/24;   # VPN
    deny all;

    location / {
        proxy_pass http://127.0.0.1:6060;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $remote_addr;
        proxy_read_timeout 600s;   # long streams
        proxy_buffering off;       # SSE / eventstream
    }
}
```

Match the allowlist in the host firewall (`ufw` / `nftables`) for `:443`, and keep `:6060` and
`:11434` blocked externally. Configure VPN concentrator to route `10.8.0.0/24` to `:443` and push
split-horizon DNS for `gateway.lan`.

### 3. Write system policy, audit key, and static keys (`/etc/routellm/`)

All config sections below enforce strict schemas (`extra="forbid"`). Copy key names and types
verbatim; unknown keys or wrong types abort startup with exit code `3`.

Generate the audit HMAC key (`0600`, owned by `routellm`):

```sh
sudo sh -c 'umask 077 && openssl rand -hex 32 > /etc/routellm/audit.key'
sudo chown routellm:routellm /etc/routellm/audit.key
```

Write `/etc/routellm/policy.yaml` (use exact schema; classes ordered least to most restrictive):

```yaml
default_class: public
classes:
  public:
    treatment: raw
    reach: [local, vpn, cloud]
    jur: [us, ca]
    tiers: [default, premium]
    cache: exact
  internal:
    treatment: block
    reach: [local]
    jur: [ca]
    tiers: [private]
    cache: none
  sealed:
    treatment: vault
principals:
  engineering: {classes: [public, internal]}
  ops: {classes: [public, internal]}
```

Write `/etc/routellm/keys.yaml` (`0600`, owned by `routellm`, use exact schema). Store SHA-256
digests only (`printf %s "$TOKEN" | shasum -a 256`); clear-text keys fail startup. Every entry
requires `kind: user` or `kind: service`. Omit `allowed_classes` here when `policy:` is loaded so
`policy.yaml` and `access:` remain the single source of class grants:

```yaml
keys:
  - key_sha256: "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    principal: alice
    kind: user
    groups: [engineering]
  - key_sha256: "486ea46224d1bb4fb680f34f7c9ad96a8f24ec88be73ea8e5a6c65260e9cb8a7"
    principal: bob
    kind: user
    groups: [ops]
```

Replace the sample digests with real SHA-256 hashes before production use. For a trusted internal
proxy forwarding multiple apps on one key, add `client_header: X-Route-Client` and `clients:
{web: {groups: [engineering]}}` to emit `<principal>/<client>` principals (`403` if unlisted).

### 4. Write system gateway config (`/etc/routellm/config.yaml`)

`policy:` is honoured **only** from `/etc/routellm/config.yaml` (override path via
`ROUTELLM_SYSTEM_CONFIG`). Loading `policy:` enables `governance` + `strict_registry` and pins
`policy`, `governance`, `strict_registry`, `tag_namespaces`, `egress_gates`, `auth`, `access`,
`credentials`, `decision`, `audit`, `quota`, `transcriber`, `video`, `endpoints.*.tags`, and
`endpoints.*.allow_public_base` to the system layer. Any user, project, env, or `--config` layer
setting them fails startup (`exit 3`).

Write `/etc/routellm/config.yaml` (use exact schema; every endpoint carries reach + `jur:` tags,
and local endpoints set `free: true` so `usd`-only budgets admit them):

```yaml
policy: policy.yaml

credentials:
  openai/prod:
    api_key_env: OPENAI_API_KEY
  anthropic/prod:
    api_key_env: ANTHROPIC_API_KEY

auth:
  keys_file: keys.yaml
  service_keys_db: /var/lib/routellm/service_keys.db
  # Uncomment for employee OIDC JWT verification (eyJ... routes to oidc only):
  # oidc:
  #   issuer: https://idp.example.internal/
  #   audience: routellm-gateway
  #   jwks_url: https://idp.example.internal/.well-known/jwks.json
  #   jwks_ttl_s: 3600
  #   algorithms: [RS256, ES256]
  #   oid_claim: oid
  #   groups_claim: groups
  #   group_ids:
  #     "8c9e-eng-uuid": engineering
  #     "4a1f-ops-uuid": ops
  #   on_groups_overflow: deny
  #   allowed_classes: [public, internal]

access:
  on_missing_usage: estimate
  usage_estimator:
    type: tiktoken
    encoding: o200k_base
  default:
    deny:
      providers: ["*"]
      price_over: {input: 15.0, output: 60.0}
    final: [deny.price_over]
  fallback:
    allow: {providers: [ollama], classes: [public]}
    budget: {usd: 5, requests: 500, period: month}
  groups:
    engineering:
      allow:
        providers: [openai, anthropic, ollama]
        credentials: [openai/prod, anthropic/prod]
        classes: [public, internal]
      budget: {usd: 500, period: month, final: true}
      rate_limit: {rpm: 120, tpm: 200000}
    ops:
      allow:
        providers: [openai, anthropic, ollama]
        credentials: [openai/prod, anthropic/prod]
        classes: [public, internal]
      budget: {usd: 250, period: month, final: true}
      rate_limit: {rpm: 60, tpm: 100000}
  services:
    ci_bot:
      allow:
        providers: [ollama, openai]
        credentials: [openai/prod]
        classes: [public]
      budget: {usd: 100, period: month}
      rate_limit: {rpm: 60, final: true}

quota:
  path: /var/lib/routellm/quota.db

audit:
  sink: file
  path: /var/log/routellm/audit.jsonl
  hmac_key_file: /etc/routellm/audit.key

cache:
  enabled: true
  db_path: /var/lib/routellm/cache.db
  ttl_seconds: 86400
  max_entries: 100000
  max_bytes: 1073741824
  semantic_enabled: false

resilience:
  timeout_ms: 60000
  max_retries: 3
  retry_on_codes: [429, 500, 502, 503, 504]
  initial_backoff_ms: 500
  backoff_factor: 2.0
  retry_jitter: 0.2
  cb_enabled: true
  cb_fail_max: 5
  cb_fail_rate: 0.5
  cb_fail_wait_ms: 5000
  rate_limit_cooldown: true

decision:
  provider: llm
  endpoint: ollama_qwen
  require_tags: [local]
  data_classes:
    public: "general non-sensitive prompts"
    internal: "internal data, PII, or credentials"
  input: {messages: last_user, max_chars: 4000}
  timeout_ms: 2000
  min_confidence: 0.6
  on_error: most_restrictive
  recognizers:
    - name: credentials
      type: secrets
      class: internal
      disable: [generic_assignment]

endpoints:
  cloud_openai:
    model: openai/gpt-4o
    credential: openai/prod
    tags: [cloud, jur:us]
  cloud_anthropic:
    model: anthropic/claude-sonnet-4-5
    credential: anthropic/prod
    tags: [cloud, jur:us]
    price: {input: 3.0, output: 15.0}
  ollama_qwen:
    model: ollama_chat/qwen3:8b
    api_base: http://127.0.0.1:11434
    tags: [local, jur:ca]
    free: true
  embedding:
    model: openai/text-embedding-local-1536
    api_base: http://127.0.0.1:11434/v1
    api_key_env: LOCAL_EMBED_API_KEY
    tags: [local, jur:ca]
    free: true

tiers:
  premium:
    router: mf
    threshold: 0.33
    strong: cloud_anthropic
    weak: cloud_openai
  default:
    router: mf
    threshold: 0.12
    strong: premium
    weak: ollama_qwen
  private:
    router: mf
    threshold: 0.5
    strong: ollama_qwen
    weak: ollama_qwen
```

Notes on `endpoints.embedding` and `auth:`:

- `mf`, `sw_ranking`, and `cache.semantic_enabled: true` embed prompts via `endpoints.embedding`
  (or `embeddings.endpoint`). Startup refuses to run without one; `--allow-remote-embeddings` is
  forbidden under `policy:` / `strict_registry`. `mf` requires 1536-dim vectors; use `ollama/<id>`
  or `openai/<id>` against a local `/v1` server — `ollama_chat/*` is rejected for embeddings.
- With multiple auth sources enabled, JWTs (`eyJ...` with two dots) route exclusively to `oidc`;
  opaque bearer tokens check `keys_file` first, then `service_keys_db`.

Write `/etc/routellm/secrets.env` (`0600`, owned by `routellm`):

```sh
OPENAI_API_KEY=<openai-api-key>
ANTHROPIC_API_KEY=<anthropic-api-key>
LOCAL_EMBED_API_KEY=unused
```

### 5. Inspect config chain and issue service keys

Confirm only the system layer is active and pinning governance:

```sh
sudo -u routellm /opt/routellm/venv/bin/python -m routellm.config paths --no-user-config
sudo -u routellm /opt/routellm/venv/bin/python -m routellm.config show --no-user-config
```

Issue, rotate, list, and revoke SQLite service keys (`rk-svc-...`, printed once on issue/rotate;
only SHA-256 stored in `service_keys.db`):

```sh
sudo -u routellm /opt/routellm/venv/bin/python -m routellm.admin \
  --no-user-config keys issue ci_bot --allowed-class public --expires-in 90d

sudo -u routellm /opt/routellm/venv/bin/python -m routellm.admin \
  --no-user-config keys rotate ci_bot --grace 15m

sudo -u routellm /opt/routellm/venv/bin/python -m routellm.admin \
  --no-user-config keys list --service ci_bot

sudo -u routellm /opt/routellm/venv/bin/python -m routellm.admin \
  --no-user-config keys revoke ci_bot
```

Distribute issued tokens out-of-band (password manager / secrets vault); never commit to scripts.

### 6. Run under systemd and live-reload config

Write `/etc/systemd/system/routellm.service`:

```ini
[Unit]
Description=RouteLLM multi-dialect gateway
After=network-online.target ollama.service
Wants=ollama.service

[Service]
Type=simple
User=routellm
Group=routellm
EnvironmentFile=/etc/routellm/secrets.env
ExecStart=/opt/routellm/venv/bin/python -m routellm.openai_server \
  --no-user-config --routers mf --host 127.0.0.1 --port 6060
ExecReload=/bin/kill -HUP $MAINPID
Restart=on-failure
RestartSec=3
IPAddressAllow=localhost
IPAddressDeny=any

[Install]
WantedBy=multi-user.target
```

Enable and start:

```sh
sudo systemctl daemon-reload
sudo systemctl enable --now routellm
sudo systemctl status routellm
```

Invalid config aborts startup with exit code `3`. To reload `/etc/routellm/config.yaml`,
`policy.yaml`, `keys.yaml`, or `quality_from:` without dropping in-flight streams:

```sh
sudo systemctl reload routellm
```

Live reload keeps existing breakers, cooldowns, session bindings, cache, and quota counters, and
rejects broken configs without replacing the running runtime. Under `--workers N`, signal child
workers (`pkill -HUP -P <parent_pid>`), **not** the uvicorn supervisor parent (which restarts all
workers). Full restart (`systemctl restart routellm`) is required after rotating env-var secrets
or changing `cache:`, `metrics:`, `telemetry:`, or `state:`.

### 7. Optional PII redaction and observability

- **PII / secret redaction to cloud (`redact:`)**: to allow a `treatment: redact` class to reach
  cloud endpoints as `[[CATEGORY_n]]` placeholders restored locally across stream boundaries,
  install `'routellm[redact,redact-encrypt]'` plus offline spaCy wheels (`fr_core_news_lg`,
  `en_core_web_lg`), configure `redact:` (`engine: presidio`, `store: {path:
  /var/lib/routellm/redact/tokens.db, encryption: aes-gcm, key_file: /etc/routellm/redact.key}`),
  and generate the mandatory startup verification report via
  `python -m routellm.redact.harness --config /etc/routellm/config.yaml --out
  /etc/routellm/redact-report.json`. See [redact.md](../redact.md).
- **Prometheus metrics (`metrics:`)**: install `'routellm[metrics]'`, set `metrics: {enabled:
  true}`. Scrapes `GET /metrics` under `Bearer` auth with bounded labels (never principals,
  sessions, or content). See [metrics.md](../metrics.md).
- **OpenTelemetry (`telemetry:`)**: install `'routellm[telemetry]'`, set `telemetry: {enabled:
  true, endpoint: http://127.0.0.1:4318/v1/traces}`. See [tracing.md](../tracing.md).
- **Session-sticky routing (`session_affinity:`)**: pin multi-turn sessions (`X-RouteLLM-Session`
  or `metadata.session_id`) to one endpoint or quality floor. See [sessions.md](../sessions.md).

### 8. Audit trail, spend reports, and cache administration

Inspect append-only audit NDJSON (`phase: complete` for non-stream; `phase: decision` before first
byte + `phase: outcome` at end for streams; `prompt_hmac` + `cost_usd`, zero prompt content):

```sh
sudo tail -n 5 /var/log/routellm/audit.jsonl \
  | jq '{ts,principal,effective_class,endpoint,outcome,cost_usd,cache}'
```

`FileSink` reopens the file on every write so `logrotate` rotates `/var/log/routellm/audit.jsonl`
with no signal (`create 0600 routellm routellm`). Under `policy:`, an unwritable audit sink fails
requests closed with HTTP `503`.

Query spend and budget utilization from `/var/lib/routellm/quota.db`:

```sh
sudo -u routellm /opt/routellm/venv/bin/python -m routellm.admin \
  --no-user-config report --by user
sudo -u routellm /opt/routellm/venv/bin/python -m routellm.admin \
  --no-user-config report --by group --group engineering
sudo -u routellm /opt/routellm/venv/bin/python -m routellm.admin \
  --no-user-config report --by provider
sudo -u routellm /opt/routellm/venv/bin/python -m routellm.admin \
  --no-user-config report --by credential --format json
```

Inspect or invalidate cached entries safely while the server runs:

```sh
sudo -u routellm /opt/routellm/venv/bin/python -m routellm.cache_admin \
  --no-user-config stats
sudo -u routellm /opt/routellm/venv/bin/python -m routellm.cache_admin \
  --no-user-config invalidate --principal alice --class public
```

### 9. Smoke test

Health check (no auth required) and routed chat completion from LAN and VPN:

```sh
curl -sS https://gateway.lan/health

curl -sS -D - https://gateway.lan/v1/chat/completions \
  -H "Authorization: Bearer $TOKEN" \
  -H "X-Data-Class: public" \
  -H "Content-Type: application/json" \
  -d '{"model":"default","messages":[{"role":"user","content":"what is 2+2?"}]}'
```

Inspect `.routellm.path` and `.routellm.cost_usd` in the JSON body, and the `x-routellm-path`
response header (emitted on every served routed HTTP response: JSON, `stream: true` SSE,
`/v1/embeddings`, media/OCR, and native dialects; omitted on refusals).

Verify `internal` class stays local (`private` tier):

```sh
curl -sS https://gateway.lan/v1/chat/completions \
  -H "Authorization: Bearer $TOKEN" \
  -H "X-Data-Class: internal" \
  -H "Content-Type: application/json" \
  -d '{"model":"private","messages":[{"role":"user","content":"summarize note"}]}' \
  | jq '.routellm'
```

OpenAI Python client drop-in:

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://gateway.lan/v1",
    api_key=TOKEN,
    default_headers={"X-Data-Class": "public"},
)
resp = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "hi"}],
)
```

Anthropic Messages dialect (e.g. Claude Code / Anthropic SDK; accepts `x-api-key` or `Bearer`;
see [dialects.md](../dialects.md)):

```sh
ANTHROPIC_BASE_URL=https://gateway.lan \
ANTHROPIC_AUTH_TOKEN="$TOKEN" \
  curl -sS https://gateway.lan/v1/messages \
    -H "x-api-key: $TOKEN" \
    -H "anthropic-version: 2023-06-01" \
    -H "X-Data-Class: public" \
    -H "Content-Type: application/json" \
    -d '{"model":"default","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}'
```

## Local development

Single-laptop setup against remote GPU models over SSH tunnels, exercising endpoint/tier configs
before deploying to a LAN host.

### Tunnels

Forward remote loopback ports onto local loopback so `local`-tagged endpoints reference `127.0.0.1`:

```sh
# Ollama -> 127.0.0.1:11500
ssh -f -N -L 11500:localhost:11434 <user>@<gpu-host>

# Second local OpenAI-compatible server (e.g. vLLM / colibri) -> 127.0.0.1:11800
ssh -f -N -L 11800:localhost:8000 <user>@<gpu-host>

curl -sS http://127.0.0.1:11500/api/tags
curl -sS http://127.0.0.1:11800/v1/models
```

Match the model ID reported under `/v1/models` after the `openai/` prefix on the endpoint config.

### Environment & install

```sh
export OPENAI_API_KEY=<openai-api-key>
export LOCAL_GLM_API_KEY=<local-glm-key>
export TYPESAFE_API_KEY=<typesafe-key>   # optional, for jev router

pip install -e '.[serve,ml,eval]'
pip install -e './extensions/typesafe'   # optional: registers jev router
pip install -e '.[pairing]'              # optional: only if a tier uses select:
```

### Serve & inspect

Copy `config.example.yaml` (never read automatically) to the user layer and inspect the chain:

```sh
mkdir -p ~/.config/routellm
cp config.example.yaml ~/.config/routellm/config.yaml
python -m routellm.config paths
python -m routellm.config show
python -m routellm.openai_server --routers mf
```

If a config defines no `default` tier, pass both `--strong-model` and `--weak-model` to derive an
implicit one; passing neither refuses startup (`exit 3`), and passing only one is an argument
error. When running `mf` without a local `embedding` endpoint in an unpinned dev setup, pass
`--allow-remote-embeddings`.

```sh
curl -sS http://127.0.0.1:6060/v1/models
curl -sS -D - http://127.0.0.1:6060/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"router-default","messages":[{"role":"user","content":"what is 2+2?"}]}'
```

`router-default` and bare `default` route identically.

### Reading `routellm.path` and `x-routellm-path`

Non-streamed JSON responses include `routellm.path` (and `routellm.cost_usd`):

```json
[
  {"tier": "default", "router": "mf", "router_from": "tier",
   "threshold": 0.12, "threshold_from": "tier", "win_rate": 0.04,
   "picked": "ollama_qwen"}
]
```

Entries run outermost tier first (`router_from` / `threshold_from`: `tier`, `parent`, `request`, or
`default`). `picked` names the answering endpoint unless `fallback_from` records a sibling fallback.
Both streamed and non-streamed responses carry the same compact JSON list in the `x-routellm-path`
HTTP response header so SSE chunks keep standard client framing.

### Cache keys

Cache keys hash `cache_namespace(principal, effective_class)`, routed endpoint/model name, full
message history (including images and tool calls), tools, and set sampling parameters. Streamed
responses (`stream: true`) and requests rewritten by transforms (`redact:`) bypass the cache.

## Verification

| Check | Expected |
|---|---|
| `GET /health` from LAN or VPN | `200 {"status":"online"}` (unauthenticated) |
| `GET /health` outside LAN+VPN | Refused (`403` at proxy or firewall drop) |
| `POST /v1/chat/completions` without bearer | `401` (`WWW-Authenticate: Bearer`) |
| Disallowed class, tier, provider, or unpriced endpoint under USD-only budget | `403` |
| RPM/TPM or USD/request/token budget exhausted | `429` (`quota_rate` / `quota_budget` / `quota_group_budget` + `Retry-After`) |
| Identical non-stream prompt twice (same caller + `raw` class, `cache: exact`) | 2nd returns `cache: hit`, `cost_usd: 0.0` |
| Same prompt from caller B or different data class | `cache: miss` (namespace isolated) |
| `X-Data-Class: internal` or secret-bearing prompt | Routed locally (`ollama_qwen`) or refused for cloud tier; zero WAN packets |
| Audit event emitted per request | Row in `/var/log/routellm/audit.jsonl`; `503` if sink unwritable under `policy:` |
| Spend recorded in ledger | `python -m routellm.admin report --by user` shows requests, tokens, `cost_usd` |

Egress verification while sending `internal` or secret-bearing prompts:

```sh
sudo tcpdump -i <wan-iface> host api.openai.com or host api.anthropic.com
```

Expect zero packets.

## Gotchas

- **System-layer governance pinning**: `policy:` is honoured only in `/etc/routellm/config.yaml`
  (`ROUTELLM_SYSTEM_CONFIG`). Any non-system layer setting `policy:` or pinned keys (`auth`,
  `access`, `credentials`, `audit`, `quota`, `decision`, `egress_gates`, `endpoints.*.tags`,
  `endpoints.*.allow_public_base`, `transcriber`, `video`) fails startup (`exit 3`). Keep
  `--no-user-config` on the systemd unit.
- **`local` tag `api_base` host rule**: endpoints tagged `local` must name loopback, RFC 1918,
  link-local, `localhost`, or `.local` / `.internal` / `.localhost` in `api_base` (no DNS lookup).
  `.lan` or bare single-label Docker service names fail startup.
- **Prompt embedding containment**: `mf` (1536-dim), `sw_ranking`, and `cache.semantic_enabled`
  require `endpoints.embedding` (or `embeddings.endpoint`). `ollama_chat/*` is rejected for
  embeddings — use `ollama/<model>` or `openai/<model>` on local `/v1`. `--allow-remote-embeddings`
  is refused when `policy:` or `strict_registry` is active.
- **USD-only budgets vs unpriced local endpoints**: under `access:`, a `usd` budget without
  `requests` refuses unpriced endpoints (`403 access:budget_unpriced`). Mark local models
  `free: true`, supply explicit `price:`, or add `requests:` to the budget.
- **Strict file permissions (`0600` / `0700`, no symlinks)**: `audit.jsonl`, `audit.key`,
  `quota.db`, `service_keys.db`, `cache.db`, and `redact` store must be `0600` regular files inside
  `0700` directories owned by `routellm`; wider modes or symlinks fail startup (`exit 3`) or fail
  closed (`503`).
- **Multi-worker (`--workers N`) state & `SIGHUP`**: `quota.db` and `cache.db` use SQLite WAL on
  local disk (never NFS) and are shared across workers; breakers, 429 cooldowns, `max_concurrency`,
  and `session_affinity` are per-process (`state:` is not yet wired to runtime holders). Under
  `--workers N`, reload with `pkill -HUP -P <parent_pid>`, never the uvicorn supervisor PID; raise
  `--timeout-worker-healthcheck` (default `30`s) if ML routers load slowly.
- **Restart-only changes**: rotating env-var secrets or changing `cache:`, `metrics:`,
  `telemetry:`, or `state:` requires a full process restart (`systemctl restart routellm`).
- **Internal CA cert distribution**: push internal CA root to LAN/VPN laptops, IDE plugins, and CI
  runners; avoid `verify=False` workarounds that expose bearer tokens.
- **Browser clients & streaming**: set explicit `Access-Control-Allow-Origin` on the proxy (never
  `*` with credentialed requests); set `proxy_buffering off` in nginx so SSE streams flush.
- **Loopback bind**: verify `ss -ltnp | grep :6060` shows `127.0.0.1` and keep systemd
  `IPAddressDeny=any`.
- **VPN MTU**: tunnels with MTU <= 1380 can stall streaming TLS frames; size proxy buffers
  conservatively.
- **Retention**: rotate `/var/log/routellm/audit.jsonl` via `logrotate` (reopened per write, no
  signal needed); prune old UTC period rows from `/var/lib/routellm/quota.db` via `sqlite3` as
  needed.

## References

- [Access control, caller identity, and admin CLI](../access.md)
- [Per-principal quotas and spend ledger](../quotas.md)
- [Deploying the server (Docker, Compose, app factory, SIGHUP reload)](../deploy.md)
- [Response cache and cache_admin](../cache.md)
- [PII analysis, secrets scanning, and redaction](../redact.md)
- [Resilience, cooldowns, and fallback walk](../resilience.md)
- [Dialects and client recipes](../dialects.md)
- [Dialect adapter framework](../adapters.md)
- [Endpoint keys and groups](../keys-and-groups.md)
- [Prometheus metrics](../metrics.md)
- [OpenTelemetry tracing](../tracing.md)
- [Session-sticky routing](../sessions.md)
- [Traces to measured quality](traces-to-quality.md)
