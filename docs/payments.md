# Pay-per-call endpoints (x402)

Some upstreams charge per request over [x402](https://www.x402.org/): the first call
answers `402 Payment Required` with a challenge (price, asset, payee, network), the
client signs a payment from its wallet and replays the request with the proof in a
header. routellm can do this for chosen endpoints, so a tier can route to a metered
model the same way it routes to a keyed one.

Off by default. Three things must all be present before anything is signed: the
`--payment-provider x402` flag, a wallet key in the environment, and `pay: true` on
the endpoint allowed to charge.

Contents: [Learn](#learn) · [Do](#do-enable-a-paid-endpoint) · [Fix](#fix) ·
[Reference](#reference) · [Known gaps](#known-gaps)

## Learn

### When to use it

- An upstream sells inference per call over x402 and has no API key plan.
- You want a hard ceiling on what one call, and the whole process, may spend.

Not for: keyed providers billed monthly (use `api_key_env`), or settling invoices.
routellm signs payment authorisations; it does not read settlement back from the
chain.

### Where a 402 is paid

Two places, both bound by the same scope, caps and budget:

- **Transport seam** (the normal path). The paying HTTP client is installed as
  litellm's shared async session (`litellm.aclient_session`), so the 402 is paid
  and the request replayed before litellm sees a response. litellm's exception for
  a 402 keeps only the status code, which is why the cycle lives below it.
- **Controller seam** (fallback). When a 402 still surfaces as an exception, the
  controller checks the routed endpoint's own `pay:` flag, pays once and retries
  once with the proof header. litellm's error for a 402 usually carries no
  response body, and the gateway then refuses to sign (it never invents a price).

Protocol version follows the server: v2 challenges (`PAYMENT-REQUIRED` header) get
a `PAYMENT-SIGNATURE` retry header, v1 challenges (JSON body) get `X-PAYMENT`. One
paid replay per request: a 402 on the replay is returned, not paid again.

### Who may charge: the scope

The shared session sits in front of every upstream the process calls, so the
wallet is scoped to the base URLs of endpoints with `pay: true`.

- Base = the endpoint's `api_base`; without one, the server's `--base-url`.
  Neither set: a warning at startup, nothing authorised for that endpoint.
- Match = same scheme and host (port included, case-insensitive) **and** path
  under the base path on a segment boundary. Trailing slash ignored.
- `https://api.example.com/v1` covers `https://api.example.com/v1/chat/completions`;
  not `https://api.example.com.evil.test/v1`, not `https://api.example.com/admin`,
  not `https://api.example.com/v1beta`.
- An `api_base` with no path authorises the whole origin.
- Outside the scope: the request bypasses the payment cycle entirely and a 402
  comes back unpaid, as if no wallet existed.
- At the controller seam the test is the endpoint's own `pay:` flag. A raw model
  name the registry does not know is never payable.

Endpoint `pay:` takes a real boolean only (`"yes"` is a config error).

### How much: caps and budget

Per-payment cap, two layers, one effective value:

| Layer | Set by | Scope |
|---|---|---|
| Global ceiling | `--max-payment "$0.01"` | every payment in the process |
| Endpoint cap | `max_payment: "$0.005"` on a `pay: true` endpoint | that endpoint's base URL |

- Effective cap = the smaller of the two. An endpoint cap can lower the ceiling,
  never raise it. A tie counts as the global ceiling.
- Only one layer set: that one applies.
- Neither set: the x402 library's own default ceiling stands ($1 per payment in
  the version the tests pin). Never unbounded.
- Two payable endpoints on one base URL: the lowest `max_payment:` applies to that
  base at the transport seam. At the controller seam each endpoint's own cap is
  used.
- Caps are USD money strings (`"$0.01"`). The library converts them against the
  scheme's default asset (USDC). A cap naming an asset (`"0.01 USDC"`) is refused.

Cumulative budget, `--payment-budget "$1.00"`:

- Bounds the sum of payments, which a per-payment cap cannot.
- Each payment is debited its **effective cap**, not the price in the challenge:
  nothing has settled when it is signed, so the cap is the only knowable figure.
  The count is conservative. `$1.00` with a `$0.01` cap allows 100 payments however
  cheap each one is.
- Reserved before signing, refunded when no payment was made (refused by the cap,
  payment cycle raised, or the response is still a 402).
- In memory, one ledger per process, shared by both seams. Not persisted, not per
  endpoint, not time-windowed. A restart restores the full budget. Each worker
  process (`--workers`) holds its own.
- Unset = no cumulative limit. `"$0"` = a real budget of nothing: every payment
  refused.
- A budget needs a cap. With `--payment-budget` set and no cap at either layer,
  there is no figure to debit and every payment is refused.

Order for one request at the transport seam:

1. Scope: outside it, no payment cycle (402 returned unpaid). Stop.
2. Effective cap chosen for this URL (endpoint cap vs ceiling vs library default).
3. Budget: effective cap reserved. Not enough left: refused before the request
   is sent.
4. Request sent. Upstream answers 402: price checked against the effective cap.
   Over it: refused, reservation refunded. Within it: signed, replayed once.

The controller seam runs the same checks: endpoint `pay:` flag, effective cap,
budget reservation, then the cap enforced at signing.

All money values (`--max-payment`, `--payment-budget`, `max_payment:`) are
validated at startup: a value that is not money stops the server or fails the
config load. `max_payment:` without `pay: true` is a config error.

### What the caller sees

A refused payment is a failure of that candidate, not a special status.

- The controller logs the failure and tries the next candidate (sibling,
  fallback). If one answers, the caller gets a normal `200` from it.
- If none answers: `/v1/chat/completions` returns **502** with the generic body
  `{"object": "error", "message": "Upstream request failed (request id <id>)",
  "type": "server_error", "request_id": "<id>"}`. The reason stays in the server
  log under that request id. Other dialects carry the failure in their own error
  shape.
- A 402 from an endpoint that is not payable is never passed through as 402 either:
  same candidate failure, same 502 when nothing else answers.
- Cap and budget refusals pass through the resilience layer like any upstream
  error: they are retried and count toward the circuit breaker. See
  [Known gaps](#known-gaps).

### Comparison and shadow calls never pay

Endpoints with `pay: true` are never comparison targets:

- `comparison:` config (profiles, experiments, sampling) naming one: refused at
  load.
- `X-RouteLLM-Compare` header naming one: silently dropped from the shadow set.
- `POST /v1/compare` naming one: 400, message names the endpoint and `pay: true`.
  `allow_untiered_compare: true` does not lift this.

### What is recorded, and what is not

Recorded:

- Startup, INFO (`--verbose`): `x402 payments enabled for N base URL(s): <bases>`.
- Startup, WARNING: provider on but no endpoint payable; a payable endpoint with no
  base URL; an unusable payable base URL.
- Controller seam, INFO: `Received 402 challenge, attempting to pay...`, or
  `Received 402 from '<endpoint>', which is not authorised to charge this wallet`.
- A refusal or a failed payment: WARNING `Model <endpoint> failed, trying fallback`
  and, when the walk ends, ERROR `Request failed (request id <id>)`. The audit
  record's walk lists the failed candidate with its error type name.

Not recorded:

- No log or audit line for a successful payment at the transport seam: no amount,
  payee, network, proof or transaction.
- The budget remainder is not exposed by any route or log.
- The wallet key is not logged by routellm. The server reads it once at startup
  from the environment; no config key holds it.

## Do: enable a paid endpoint

1. Use a dedicated wallet holding only what you are willing to spend, on a network
   the server signs for (Base, Ethereum or Polygon mainnet; see
   [Known gaps](#known-gaps)).
2. Put its private key in the environment, never in a file the config loads:

   ```bash
   export ROUTELLM_WALLET_KEY='<wallet-private-key-hex>'
   ```

   Another variable name: `--wallet-key-env MY_WALLET_VAR`. The server reads only
   the variable that flag names (default `ROUTELLM_WALLET_KEY`).
3. Mark the endpoint payable and, optionally, cap it:

   ```yaml
   endpoints:
     metered:
       model: openai/some-metered-model
       api_base: https://metered.example.com/v1
       pay: true
       max_payment: "$0.005"
   ```

4. Start the server with the provider, a ceiling and a budget:

   ```bash
   python -m routellm.openai_server --config config.yaml --verbose \
     --payment-provider x402 --max-payment '$0.01' --payment-budget '$2.00'
   ```

   Single-quote money values: `$0` in double quotes is shell expansion.
5. Check the startup log for `x402 payments enabled for 1 base URL(s):
   https://metered.example.com/v1`. No such line: see [Fix](#fix).
6. Route to it like any endpoint (a tier, a selector, a fallback).

### Library use

The gateway can be used without the server: `routellm.payment.x402.X402Adapter`
plus `routellm.payment.transport.install_payment_session(gateway,
payable_bases=[...], limits=PaymentLimits(...), budget=PaymentBudget(...))`. Read
the docstrings in `routellm/payment/` for the exact signatures.

Wallet key in library use: `X402Adapter(private_key=...)`, or, when omitted, the
environment variable **`ROUTELLM_WALLET_PRIVATE_KEY`**. This is a different name
from the server's default (`ROUTELLM_WALLET_KEY`): the server reads its own
variable and passes the key in explicitly, so the library default never applies to
it. Pass `payable_bases`; leaving it `None` installs an unscoped session that pays
any upstream.

## Fix

| Symptom | Cause | Fix |
|---|---|---|
| No `x402 payments enabled` line, 402s never paid | `--payment-provider` unset, or the key variable empty or unset (no log line for either) | set both; check the variable `--wallet-key-env` names |
| WARNING `no endpoint is marked payable` | no `pay: true` in the config | add `pay: true` to the endpoint allowed to charge |
| WARNING `marked payable but has no api_base` | endpoint has no `api_base` and no `--base-url` | set `api_base` |
| INFO `Received 402 from ... not authorised` | 402 from an endpoint without `pay: true`, or its URL outside the scope | add `pay: true`; check `api_base` covers the request path |
| Startup error `payment cap ... names the asset` | cap written as `"0.01 USDC"` | write USD money: `"$0.01"` |
| Config error `sets max_payment but not pay: true` | cap on an unpayable endpoint | add `pay: true` or drop `max_payment` |
| Every paid request fails; `--payment-budget` set, no cap | budget has no figure to debit | set `--max-payment` or `max_payment:` |
| Paid requests fail after some number of calls | budget exhausted (in memory) | raise `--payment-budget` and restart |
| Paid requests fail for one endpoint only | challenge above its effective cap | raise `max_payment:` (or `--max-payment` if it is the lower) |
| `No payment requirements match registered schemes` | challenge on a network the server does not sign for (e.g. a testnet) | see [Known gaps](#known-gaps) |
| `the 402 response carried no x402 payment challenge` | controller seam got a 402 with no body or header | usually the transport seam declined first; check the scope |
| 502; log says only `Connection error.` | transport-seam refusal; reason only in the exception chain | `OPENAI_LOG=debug` logs the cause (OpenAI-compatible upstreams); debug logs carry request bodies |

Refusal texts, as raised (quoted in the exception chain or log):

- Cap: `payment refused: the challenge exceeds the <global|endpoint> per-payment
  limit of <cap>, set by <--max-payment | the endpoint's max_payment:>. Raise that
  limit to allow it. Underlying refusal: ...`
- Budget exhausted: `payment refused: the cumulative payment budget is exhausted.
  <remaining> of the <budget> set by --payment-budget remains, and this payment
  would authorise <cap>. ...`
- Budget without cap: `payment refused: a cumulative budget of <budget> is in
  force, but this payment carries no per-payment limit ...`

## Reference

Condensed from `routellm/payment/`, `routellm/endpoints.py` and
`routellm/openai_server.py`. The code is the source of truth.

### Server flags

| Flag | Default | Meaning |
|---|---|---|
| `--payment-provider` | unset | `x402` is the only choice. Unset: no paying session, litellm's own client untouched |
| `--wallet-key-env` | `ROUTELLM_WALLET_KEY` | name of the environment variable holding the wallet private key |
| `--max-payment` | unset | global per-payment ceiling, USD money. Unset: library default ceiling |
| `--payment-budget` | unset | cumulative total for the process, USD money, in memory. Unset: no total; `"$0"`: nothing |

A paying session is installed only when `--payment-provider x402` is set **and**
the key variable is non-empty.

### Endpoint keys

| Key | Type | Default | Meaning |
|---|---|---|---|
| `pay` | strict bool | `false` | endpoint may charge the wallet; its base URL joins the scope |
| `max_payment` | USD money string | unset | per-payment cap for this endpoint; lowers `--max-payment`, never raises it; requires `pay: true` |

### Networks

The server builds the gateway with the adapter's default networks: `base`,
`ethereum`, `polygon` (CAIP-2 `eip155:8453`, `eip155:1`, `eip155:137`). The scheme
is x402 `exact` on EVM, registered for both protocol versions. No flag changes the
list.

### Environment variables

| Variable | Read by | When |
|---|---|---|
| `ROUTELLM_WALLET_KEY` (or the `--wallet-key-env` name) | server | once at startup |
| `ROUTELLM_WALLET_PRIVATE_KEY` | `X402Adapter` used directly, no `private_key` | at construction |

## Known gaps

- **Testnets not reachable from the server.** The network list is the adapter
  default (mainnets above) and no flag sets it; a Base Sepolia challenge fails with
  `No payment requirements match registered schemes`. Library use can pass
  `networks=["base-sepolia"]`.
- **Two wallet-key variable names.** Server `ROUTELLM_WALLET_KEY`, library default
  `ROUTELLM_WALLET_PRIVATE_KEY`.
- **Budget debits unchallenged calls.** At the transport seam the cap is reserved
  for every request to a payable base and refunded only when the answer is a 402
  or an error. A call the upstream serves without asking for payment still
  consumes one cap's worth of budget.
- **Refusal reason hidden in logs.** A transport-seam refusal reaches routellm as a
  generic `Connection error.` from the OpenAI client; the refusal text is only in
  the exception chain, which the server does not log.
- **Refusals are retried.** Cap and budget refusals carry no non-retryable status
  (a transport-seam refusal arrives as a 500), so the resilience layer retries them
  and counts them toward the circuit breaker. The OpenAI client underneath also
  retries a transport-seam refusal on its own. A cap refusal sends the request
  upstream again (unpaid) on every retry; a budget refusal at the transport seam
  is raised before the request is sent.
- **No payment trail.** Successful payments are not logged or audited, and the
  budget remainder is not exposed.
- **Settlement is not read back.** The budget counts authorisations, not settled
  spend.
