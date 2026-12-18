# PII and secrets: detect, redact, block

Three layers, each usable without the next:

1. **Detect** personal data and credentials in text: the Python API below
   ([Categories](#categories), [Secrets](#secrets)).
2. **Classify** requests by what they carry, so a policy can keep them local or refuse them:
   a `decision:` recognizer of `type: secrets` or `regex` ([Secrets](#secrets); policy classes
   in the [README](../README.md)).
3. **Redact** before cloud egress and restore locally: a policy class with
   `treatment: redact` ([The redact treatment](#the-redact-treatment)), proved by
   [the harness](#the-harness) before startup accepts it.

## Detecting personal data

`routellm.redact` finds personal data in a message and reports where.
It runs in-process and offline.

```python
from routellm.redact import analyze

analyze("Né le 12 mars 1985, NAS 046 454 286", "fr")
# [{"start": 6, "end": 18, "category": "date_of_birth", "score": 0.85},
#  {"start": 24, "end": 35, "category": "sin", "score": 0.95}]
```

`analyze(text, language)` takes `fr` or `en` and returns spans in text
order, non-overlapping: `{start, end, category, score}`, offsets in
characters, end exclusive. Where two recognizers claim the same text the
higher score wins, then the longer span.

## Categories

| Category | Source | Notes |
|----------|--------|-------|
| `person`, `location` | spaCy NER via Presidio | needs `redact` |
| `iban`, `card` | Presidio | card and IBAN are checksum-validated; needs `redact` |
| `phone` | pattern + Presidio | NANP and French formats (`514-555-0123`, `+33 6 12 34 56 78`) scored 0.8, ahead of Presidio's borderline 0.4; ten bare digits only after a cue (`tel`, `cell`) |
| `address` | pattern | civic number + street type + capitalised name, fr/en: `1234 rue Saint-Denis`, `123 Main St. Apt 4`, `45 avenue du Parc, app. 5` |
| `email` | pattern | |
| `sin` | pattern | nine digits, spaced, dashed or bare; Luhn-validated |
| `ramq` | pattern | four letters, eight digits (`DUPJ 8503 1234`); the digits must hold a plausible birth month and day |
| `postal_code` | pattern | `A1A 1A1`; only letters Canada Post issues |
| `amount` | pattern | French (`1 234,56 $`, `12,50 €`) or English (`$1,234.56`, `USD 1,234.56`, `1,234.56 $`) format; a currency is always required |
| `date_of_birth` | pattern | a real date after a birth cue ("né le", "date de naissance", "born", "DOB") |
| `client_id` | config | your regexes |
| `secret` | pattern + config | API keys, tokens, private-key blocks, passwords in URLs; see [Secrets](#secrets) |

A date with no birth cue is not reported, and neither is a bare number
without a currency: the patterns would otherwise flag most of a message.

## Two tiers

- Base install: `routellm.redact.analyze_patterns(text, language)` runs
  the pattern recognizers only. Nothing to install, no person or
  location.
- `routellm[redact]`: `analyze` adds the Presidio categories.

Without the extra, `analyze` raises `RedactUnavailable` naming it. Core
installs never import Presidio or spaCy.

## Install

```sh
pip install "routellm[redact]"
pip install \
  "https://github.com/explosion/spacy-models/releases/download/fr_core_news_lg-3.8.0/fr_core_news_lg-3.8.0-py3-none-any.whl" \
  "https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl"
```

The models are an install step, done once, ahead of time (about 550 MB
and 380 MB). Nothing is downloaded at runtime: a missing model raises
`RedactUnavailable`, and the engine is built with the network paths of
Presidio and spaCy closed (no model download, no public-suffix-list
fetch). The test suite proves it with sockets blocked.

Smaller models work if you name them: `redact.models.fr:
fr_core_news_md`. Recall on names and places drops with size.

## Configuration

```yaml
redact:
  client_id_patterns: ['CLI-\d{6}']
  models: {fr: fr_core_news_lg, en: en_core_web_lg}
```

```python
from routellm.redact import analyze, build_analyzer

analyze(text, "fr", client_id_patterns=[r"CLI-\d{6}"])
build_analyzer({"client_id_patterns": [...]}).analyze(text, "fr")  # Span objects
```

`analyze` builds the engine on first use and reuses it per configuration;
building loads the models, which takes seconds.

## Secrets

`routellm.secret_scan` finds credentials in a prompt. It is pure Python
(standard library only) and needs no extra. Two consumers read the same
matchers:

- the decision step, through a recognizer of `type: secrets`: a match
  raises the request's class, and the policy of that class blocks it,
  redacts it or keeps it on allowed endpoints, as for any recognizer;
- the redact analyzer, as category `secret`: under a `redact` class the
  value goes out as `[[SECRET_n]]` and is restored in the reply.

```yaml
decision:
  recognizers:
    - name: credentials
      type: secrets
      class: private
      disable: [generic_assignment]     # built-ins to turn off, by name
      matchers: &secret_matchers        # your own formats
        - name: acme_token              # a made-up internal format
          pattern: '(?<![A-Za-z0-9_])acme_tok_([A-Za-z0-9]{32})(?![A-Za-z0-9_])'
          group: 1                      # the capture that is the secret (default 0)
          min_entropy: 3.0              # bits per character of it (default 0)
          context: [acme]               # one must occur in the 80 characters before
          case_sensitive: true          # default true
redact:
  secrets:
    disable: [generic_assignment]
    matchers: *secret_matchers
```

### Built-in matchers

| Name | Finds |
|------|-------|
| `private_key` | PEM block, `-----BEGIN ... PRIVATE KEY-----` to its END line (RSA, EC, DSA, OpenSSH, encrypted, PGP); a truncated block over its header lines (`Proc-Type`, `DEK-Info`, `Version`) and to the end of its body |
| `aws_access_key_id` | `AKIA`, `ASIA`, `ABIA`, `ACCA` + 16 |
| `aws_secret_access_key` | 40 base64 characters, entropy at least 4.0, after `aws_secret` or `secret_access_key` |
| `github_token`, `github_fine_grained_token` | `ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_`; `github_pat_` |
| `gitlab_token` | `glpat-`, `gldt-`, `glptt-`, `glrt-`, `gloas-` |
| `slack_token`, `slack_webhook` | `xoxb-` and the other `xox?-`; `hooks.slack.com/services/...` |
| `stripe_key` | `sk_live_`, `sk_test_`, `rk_live_`, `rk_test_` |
| `anthropic_key`, `openai_key`, `openai_legacy_key` | `sk-ant-...`; `sk-proj-`, `sk-svcacct-`, `sk-admin-`; the older `sk-` keys with their fixed marker |
| `google_api_key`, `sendgrid_key`, `npm_token`, `pypi_token` | `AIza`; `SG.`; `npm_`; `pypi-` |
| `jwt` | three base64url parts, header and payload starting `eyJ` |
| `bearer_token` | the value after `Bearer`, 20 characters or more, entropy at least 3.0 |
| `connection_string_password` | the password in `scheme://user:password@host` |
| `generic_assignment` | a value of 20 to 512 characters holding a digit, entropy at least 3.5, assigned (`=`, `:`, `:=`, `=>`) to a name holding `secret`, `password`, `pwd`, `token`, `api_key`, `access_key`, `auth_key`, `private_key` or `credential`; not a file path (a `/` and a file extension at the end) or a bare file name (an extension of letters at the end: `service-account-prod-2024.json`), not `token` as the start of a longer word (`tokenizer_name`, `tokens_per_minute`), not the secret word as a field of an ARN (`...:secret:prod/db-...`), and not an identifier (words of one case, digits at their end, joined by `-`, `_`, `.` or `/`) under a name that goes on past its secret word (`secretName: tls-example-com-2024`, `secret_name = "projects/123/secrets/db/versions/7"`); under a name ending in it (`password:`) the same shape is a passphrase and is found |

A captured value that is a placeholder is never a secret: `<password>`,
`${DB_PASSWORD}`, `{{ token }}`, `****`, `changeme`, `example`. Each
prefixed token must stand alone (no letter, digit, `_` or `-` on either
side), which is also what keeps a scan linear.

Left out, because no pattern tells them from ordinary text at a low
false-positive rate: bare hex or base64 strings with no prefix or name
(they look like hashes, git SHAs, UUIDs and image data), passwords in
prose ("my password is ..."), Azure and other keys that are plain
32-character hex, and SSH or PGP public keys, which are not secret.

### Custom matchers

A custom matcher takes the same path as a built-in: the same class, the
same block or redact treatment, the same reporting. Startup fails, naming
the matcher, on an unknown key, a name that is not lower-case
`[a-z][a-z0-9_]*`, a name that repeats a built-in or another matcher
(turn a built-in off with `disable` instead), a regular expression that
does not compile, a `group` the pattern lacks, a pattern that matches
the empty string, or one that fails the backtracking guard.

**Backtracking guard.** Every pattern, built-in or yours, has bounded
quantifiers only: no `*`, `+` or `{n,}`, no bound above 8192, no
quantified group that holds another quantifier or an alternation, and no
backreference. That rules out the nested and ambiguous repetition behind
catastrophic backtracking; the test suite scans 200 KB adversarial
prompts (repeated prefixes, headers, half-formed tokens) in well under a
second each. Several adjacent overlapping quantifiers still cost
polynomial time; a boundary lookbehind such as `(?<![A-Za-z0-9_])` in
front of your token keeps the scan linear.

**What is reported.** A hit is the matcher's name and the secret's
offsets. The Decision carries `{"recognizer", "pattern", "start",
"end"}`; the value goes into no log line, trace, audit event, metric
label or error message.

**Redaction parity.** When a `secrets` recognizer raises a `redact`
class that may leave the host, `redact.secrets` must run every matcher
the recognizer runs, with the same definition, or startup fails naming
the missing ones: the credential that raised the class would otherwise
go out as written. A YAML anchor keeps the two in step, as above.
`redact.secrets` defaults to every built-in.

### Measured

```sh
python -m routellm.redact.harness --config routellm/tests/fixtures/redact/harness.yaml --out report.json
```

On the shipped corpus (`secret.jsonl`: 56 prompts, fr and en, at least
one per built-in, an encrypted key block whole and cut off, and 23
assignments beside the negatives below: random values under `secret_name`
or `secret_id`, `api_key` and `token` short and long, quoted and bare,
passphrases under `password`; 57 secrets. `secret_negatives.jsonl`: 86
realistic negatives such as UUIDs, git SHAs, hashes, base64 image data,
long identifiers, code naming `api_key` with no value, placeholders,
tokenizer names, file paths and bare file names under names such as
`secret_file`, and values that name or describe a secret: Kubernetes
`secretName`, Terraform references, secret-manager paths and ARNs,
`token_type`, `password_policy`, `api_key_header`), with every built-in on:

| Category | Secrets | Recall | Precision | False-positive rate |
|----------|---------|--------|-----------|---------------------|
| `secret` | 57 | 1.00 | 0.98 | 0.005 (1 of 221 documents without a secret) |

The one false positive is a Helm `existingSecret: postgresql-credentials-2024`:
an identifier under a name that ends in its secret word, the shape of
`password: maple-orbit-cedar-delta-42`, which is a secret.

That measures the scanner on each document's text. The decision step
reads the same documents as chat messages, through its message window
and a `secrets` recognizer; measured there with the model left out
(`test_the_decision_path_finds_every_corpus_secret_and_flags_one_known_negative`
in `routellm/tests/test_decision_secrets.py`), all 56 documents holding
a secret are raised to the recognizer's class (recall 1.00, precision
0.98) and one of the 221 others is, the same `existingSecret` line. On
your own labelled prompts:

```sh
python -m routellm.decision.eval --config config.yaml --data labelled.jsonl --recognizers-only
```

How each exclusion of `generic_assignment` earns its place, measured on
the whole corpus (documents; candidates as filters on the rule's hits):

| Rule | Precision | False-positive rate | Recall |
|------|-----------|---------------------|--------|
| without the file-path and `token`-word exclusions, older corpus | 0.81 | 0.048 (8 of 167) | 1.00 |
| with them, before the three below | 0.69 | 0.113 (25 of 221) | 1.00 |
| + bare file name, alone | 0.84 | 0.050 (11) | 1.00 |
| + identifier under any name, alone | 0.95 | 0.014 (3) | 0.95 |
| + identifier under a name going on past its secret word, alone | 0.93 | 0.018 (4) | 1.00 |
| + ARN field, alone | 0.70 | 0.109 (24) | 1.00 |
| + name suffix `_file`, `_path` | 0.81 | 0.059 (13) | 1.00 |
| + name suffixes `_file`, `_path`, `_type`, `_header`, `_policy`, `_algorithm`, `_version`, `_ref`, `_arn`, `_env` | 0.88 | 0.036 (8) | 1.00 |
| + the same and `_id`, `_name` | 0.95 | 0.014 (3) | 0.96 |
| + file name, identifier under any name, ARN field | 1.00 | 0.000 (0) | 0.95 |
| + file name, identifier under a going-on name, ARN field (shipped) | 0.98 | 0.005 (1) | 1.00 |

An identifier under any name drops the three passphrases; the `_id` and
`_name` suffixes drop a random `secret_id` and a random value under
`secret_name`. Both cost recall and are not used. The
positives are built when the corpus loads, from a prefix and a body
drawn from a generator seeded by the line id (`{{secret:<kind>}}` in a
`template` line, see `routellm/redact/harness_secrets.py`): no committed
file holds a credential-shaped string.

## Reversible placeholders

`Redactor` swaps spans for `[[CATEGORY_n]]` and puts the values back on
the way return. Pure Python: it takes spans from `analyze` (needs the
extra) or from any `analyze(text, language)` you pass in.

```python
from routellm.redact import RedactContext, Redactor, TokenStore

redactor = Redactor(TokenStore("/var/lib/routellm/tokens.db"))
ctx = RedactContext(principal="team-a", request_id="r1", language="fr")
text, mapping_id = redactor.redact("Écrire à Marie Gagnon", ctx)
# "Écrire à [[PERSON_1]]"
redactor.restore(model_reply, mapping_id, ctx)
```

- Placeholder: `[[` + category upper-cased + `_` + number + `]]`. Same
  value, same placeholder within the scope; matching is exact, so
  `Jean` and `jean` are two values and each restores as written.
- Scope: one request by default. Numbers are never reused for a
  principal, so two requests cannot be linked through their placeholders.
  `Redactor(..., stable_across_requests=True)` (Python API only; the server's
  `redact:` section refuses the key) scopes to the conversation
  (`RedactContext.conversation_id` required): the same value keeps its
  placeholder for as long as the mapping lives.
- Text already shaped like a placeholder (`[[PERSON_1]]`, `[[ person_1 ]]`)
  is reserved: never assigned, never restored. If a mapping that already
  exists would collide with it, `redact` raises `RedactError`.
- `restore` is one pass. It forgives case and spaces inside the brackets.
  Anything else a model might do (`[[PERSON_1`, `PERSON_1]]`, a changed
  number) is left as written, never guessed. A mapping that is unknown,
  expired or belongs to another principal, request or conversation raises
  `MappingError` / `MappingExpired`; no text is returned.
- `split_incomplete(chunk)` -> `(safe, pending)`: hold `pending` (a
  trailing `[[PERS`) until the next stream chunk.

### Token store

`TokenStore(path, key=None, ttl_s=86400)`: SQLite on the gateway host,
read by nothing but `restore`. Never logged, traced, cached, audited or
sent upstream.

- Directory 0700, database and key file 0600 (a looser existing file is
  tightened).
- Values are found by `HMAC-SHA256(gateway key, scope || value)`; the
  key is `<path>.key`, generated on first use, or passed in.
- The values themselves are stored in the clear by default, as the
  response cache stores prompts: the file mode is the protection. For
  more, turn on AES-GCM (see [Protecting stored values](#protecting-stored-values))
  or put the directory on an encrypted volume.
- A mapping and each token expire `ttl_s` after creation / last use;
  expired rows are purged on the next write.

### Memory backend

`redact.store.backend: memory` (Python: `TokenStore(None)`) keeps the same
SQLite store in process memory. No database file, no key file: nothing is
at rest, so nothing to place, back up or wipe.

- Why it is enough: the server scopes a mapping to one request and reads
  its values once, before the call goes out. Nothing reads the store
  afterwards; a restart costs only the requests in flight.
- After a restart a restore finds no mapping and raises `MappingError`:
  the request is refused, never answered with placeholders or guesses.
- The gateway key is random per process, so lookup keys do not survive a
  restart either.
- `store.path` is refused with it. `ttl_s` and `encryption` still apply
  (the encrypted column keeps ciphertext in a memory dump of the row, not of the key).
- `stable_across_requests` (conversation scope, Python API) needs a
  store that outlives the process: use the file backend for it.
- Memory is bounded by `ttl_s`: rows are purged on the next write.

### Protecting stored values

The store's value column goes through a `ValueCipher`
(`routellm.redact.cipher`): `protect(value, context)` /
`reveal(stored, context)`.

| `redact.store.encryption` | Value column | Needs |
|---------------------------|--------------|-------|
| `none` (default) | plaintext; database and key files 0600, directory 0700 | nothing |
| `aes-gcm` | AES-256-GCM, fresh 96-bit nonce per value, bound to its scope and placeholder | `pip install "routellm[redact-encrypt]"` and a 32-byte key |

```yaml
redact:
  store:
    encryption: aes-gcm
    key_file: /etc/routellm/redact.key   # mode 0600; or key_env: ROUTELLM_REDACT_KEY
```

The key is base64 or hex of 32 random bytes (`openssl rand -base64 32`).
Startup stops if `aes-gcm` is chosen and the extra, the key, its 0600
mode or its length is wrong. A tampered row, a row moved to another
placeholder, a wrong key and a row written under the other setting all
fail as an unreadable mapping (the request is refused); ciphertext is
never returned as a value. Rows live for `ttl_s` (a day by default), so
changing the setting only costs the mappings in flight.

The lookup column (an HMAC under the gateway key) is not the value and
does not change. `cryptography` 50.0.2 is the pinned dependency
(Apache-2.0 OR BSD-3-Clause, released 2026-09-30).

## The redact treatment

A policy class with `treatment: redact` may reach cloud leaves
(`reach: [local, cloud]`) because this transform runs first. It is built
from a `redact:` section of the server config and runs ahead of any
`transforms:` entry.

```yaml
policy: policy.yaml            # classes.pii: {treatment: redact, reach: [local, cloud], ...}
redact:
  engine: presidio             # presidio (default) | patterns (no NER: no person, no location)
  languages: [fr, en]          # every text is analysed under each, spans merged
  client_id_patterns: ['CLI-\d{6}']
  non_text: refuse             # refuse (default) | pass
  store:
    backend: file              # file (default) | memory
    path: state/tokens.db      # file backend; default $XDG_STATE_HOME/routellm/redact/tokens.db
    ttl_s: 86400
    encryption: none
  harness_report: redact-report.json   # required for redact + cloud; relative to this file
```

**Which calls.** For a request whose effective class has treatment
`redact`, every call to a leaf that is not exactly `local` (cloud, vpn,
a leaf with no reach label) goes out redacted: system, user, assistant
and tool messages, the text parts of multimodal content, and tool-call
and legacy function-call arguments. Arguments are JSON, so the strings
inside are redacted (a dump escapes `é`, which would hide it) and the
document is re-serialised. This holds for the primary, the sibling
fallback, pool members, shadow and compare targets. A `local` leaf gets
the request raw: redaction is for egress.

**Restore.** The reply is restored locally, before it reaches the client:
message content, reasoning, tool-call arguments (values are JSON-escaped
into the arguments, so they stay valid), streamed or not. A placeholder
split across chunks is held until it completes; a held tail that never
completes is released as written. A placeholder the model invented or
mangled is left as written. The mapping is read once, before the call; a
reply is restored from memory.

**Refusal, never raw.** A redactor, analyzer or store error, a span
outside the text, an unreadable mapping, or a part that is not text
(an image, audio, a file; `non_text: pass` sends those as they are)
ends the request with a 500 `transform_failed` before any provider is
called. No fallback leaf is tried. A restore error does the same. A
policy that lets a redact class leave the host with no `redact:` section
stops the server at startup; a request that reaches a non-local leaf
without a redactor is refused at the call.

**Auxiliary and non-chat calls.** The transform rewrites the main chat call
only. Every other call that carries request content (hosted and embedding
routers, the semantic cache's embedding, the intent detector, the comparison
judge, the decision classifier) is local-only for a redact class: its
endpoint must have only the `local` reach label, else it is skipped
(`redact:<class>:aux_not_local`) and, for the decision classifier,
startup fails. The non-chat routes (`/v1/embeddings` and the dialect embed
routes, `/v1/images/generations`, `/v1/images/edits`,
`/v1/audio/transcriptions`, `/v1/audio/speech`, `/v1/ocr`) follow the same
rule and refuse a non-local endpoint with `403`
(`redact:<class>:aux_not_local`); image edits, transcription and OCR also
refuse a `block` class off the host (`block:<class>:aux_not_local`). A redact
class takes no part in the semantic cache.

**At rest.**

- Cache: a request in a redact class is never looked up or stored.
- Traces: a non-`raw` class keeps digests only, whatever `capture_content`.
- Logs: this package logs no text; litellm's DEBUG records, which print
  messages, are dropped while a redact transform is configured.
- Mapping ids appear in no cache key, trace or log line.
- The values live in the token store and nowhere else, protected as above.

### Request fields beyond `messages`

Every field of a call is in one list. A field in none is refused, so a
field added upstream never leaves the host unseen; an unset one (`null`,
`[]`, `{}`) carries nothing and passes.

| Field | Treatment |
|-------|-----------|
| `messages[].content`, text parts, tool-call and `function_call` arguments | redacted, restored in the reply |
| `messages[].name`, `refusal`, `reasoning_content` | redacted |
| `messages[].tool_calls[].id`, `tool_call_id`, function names | kept; refused if the redactor would change one (an identifier cannot be swapped) |
| `user`, `metadata` (values) | redacted (`metadata` is not forwarded over HTTP: the server reads the class from it, then drops it) |
| `tools`, `functions`: descriptions, parameter `description`/`title`, `enum`, `default`, `examples`, `const` | redacted |
| `tools`, `functions`: names, property names, `required`, `type`, `format`, `$ref`, `pattern` | kept; refused if the redactor would change one |
| `response_format` `json_schema`: `description` and the schema, as for tools | redacted |
| `prediction` (prefill) | redacted |
| `tool_choice`, `function_call` | kept (a keyword, or a function name checked as above) |
| `stream_options` | kept (`include_usage` only) |
| `model`, `stream`, `temperature`, `top_p`, `n`, `max_tokens`, `max_completion_tokens`, `seed`, `stop`, `top_k`, `presence_penalty`, `frequency_penalty`, `logit_bias`, `logprobs`, `top_logprobs`, `parallel_tool_calls`, `reasoning_effort`, `extra_headers`, `timeout`, `cache_slot`, `x_colibri_ignore_leading_stop` | allowed as sent |
| `audio`, `web_search_options`, a tool that is not a function, a `response_format` that is not text, `json_object` or `json_schema` | refused |
| any other field | refused |

Redacted definitions and prefills are inputs: nothing in them comes back
in a reply, so only message text and tool-call arguments are restored. A
refusal is `500 transform_failed` with no provider call. A local leaf
gets every field as sent. Over HTTP, a body field the server does not
declare is dropped before routing (see `ChatCompletionRequest`), so it
never goes upstream for any class; a library call that passes one is
refused for a redact class. A message `name` is redacted like text, and a
provider that restricts its charset may then reject it.

### Transcriber

`transcriber:` runs before a request's class is known, so its audio
cannot be redacted. When any class has treatment `redact` or `block`,
every transcriber that can run (the global one and each tier's) must be
tagged `local`, else startup fails naming the transcriber and the
classes (`PolicyError`). A transcriber in `mode: passthrough` is
unaffected. Per request, a redact or block class declared with a
transcriber that is not local is refused (403, `transcriber:<class>:not_local`)
before any audio is sent.

### Video preprocessor

`video:` is the same case: the video goes to the preprocessing service
before the class is known. With any `redact` or `block` class, every
active preprocessor (global and per tier) must be tagged `local`, else
startup fails (`PolicyError`); `mode: refuse` or `passthrough` is
unaffected. Per request, a redact or block class with a non-local
preprocessor is refused (403, `video:<class>:not_local`) before upload.
The returned transcript and on-screen text are redacted like any user
text. Frames are images and cannot be: under the default
`non_text: refuse` a video that yields frames is refused for a `redact`
class; `non_text: pass` forwards them.

**Gate.** A policy that lets a `redact` class reach the cloud loads only
when `redact.harness_report` names a passing report stamped for the
config in effect (see [The harness](#the-harness)). A policy whose redact
classes are local-only needs none.

**Limits.** Recall is the analyzers': measure it (the harness below gates
the treatment).

## The harness

```sh
python -m routellm.redact.harness --config server.yaml --out redact-report.json
```

Reads the `redact:` section of `--config`, measures it and writes a JSON
report. Exit 0 when everything passes, 1 on a failed threshold or check,
2 when it could not run. `--corpus DIR` replaces the shipped fixtures.

**Recall.** The analyzers the section builds run over the labelled corpus
(`routellm/tests/fixtures/redact/*.jsonl`: synthetic fr and en text; each
line `{id, lang, text, spans: [{start, end, category, text}]}`, or
`{id, lang, template}` whose `{{secret:<kind>}}` slots are filled with
generated credentials; one file per category plus `negatives.jsonl`:
dates that are not birth dates, invoice numbers, versions, Luhn-invalid
SINs, and `secret_negatives.jsonl`). A predicted span is right
when it has the labelled category and overlaps it by at least half. Each
row also reports `fp_rate`, the share of documents with no span of the
category where it was reported anyway. The
`THRESHOLDS` table in `routellm/redact/harness.py` gives each category a
minimum recall and precision per engine; under either, the report fails.
A category with fixtures and no row is reported, not gated, so a new
recognizer is measured as soon as it has fixtures and gated once it has a
row. `client_id` is scored against the corpus's `ACME-NNNNN` ids: use
`client_id_patterns` that match them, or pass a `--corpus` with your own
synthetic ids.

**Leak.** One run of the real server (policy, auth, audit, cache,
traces with `capture_content`, the section's redact transform) against a
recording provider that echoes the last message. Conversations carrying
the canary values (`canaries.jsonl`) travel as system, multimodal part,
tool-call arguments, tool result and user text, streamed and not. The
outbound requests, logs (in-process records, stdout, stderr), traces,
cache, audit events and, with `store.encryption: aes-gcm`, the token store
must hold no canary, as written or with separators removed. (A plaintext
token store holds values by design and is not scanned.) A control request
through a `raw` class must show its text in the provider request, the
traces and the cache: a scan that cannot see it is blind and fails. The
client must read its original text back.

**Re-identification.** No outbound request holds a date and a postal code
together (matched by shape, independent of the recognizers), name or no
name. Two identical requests from one principal carry disjoint
placeholders (the default per-request scope), so they cannot be linked.

**Digest and gate.** The report carries `digest`, `sha256` over the
engine, languages, client-id patterns, secret matchers, spaCy models and their installed
versions plus presidio and spaCy versions (presidio engine), the routellm
version and a hash of the recognizer sources. Store, `non_text` and
`harness_report` are not in it. At startup, if a policy lets a redact
class reach the cloud, `redact.harness_report` must name a report that
exists, has this digest, and in which every category row and the three
checks (`leak`, `reidentification`, `linkability`) passed. Otherwise the
server refuses to start, naming the reason; any change to the recognizer
config calls for a new run.

CI runs the pattern-engine harness (`redact-harness` job, config in
`routellm/tests/fixtures/redact/harness.yaml`). The presidio engine needs
the extra and models; its test is marked `redact`, skips without them,
and runs in the `redact` job, which installs both and fails if they are
missing.

## Licences

| Component | Version | Licence |
|-----------|---------|---------|
| cryptography (`redact-encrypt`) | 50.0.2 | Apache-2.0 OR BSD-3-Clause |
| presidio-analyzer | 2.2.365 | MIT |
| spacy | 3.8.16 | MIT |
| en_core_web_lg | 3.8.0 | MIT |
| fr_core_news_lg | 3.8.0 | LGPL-LR (data licence of its Sequoia treebank) |

The French model is not part of this package, is not bundled in its
wheel or sdist, and is installed by you; its licence governs that model
file, not this code. If its terms do not suit your distribution, point
`redact.models.fr` at another French model.

## Limits

- `routellm.redact.detect_language(text)` returns `(lang, confidence)`
  from stop-words, elisions, contractions and diacritics (no model).
  `languages_for(text, languages)` picks the detected language only when
  confidence is at least 0.7, else all configured ones; short text,
  names, numbers and mixed text stay on all languages. The transform
  still analyses under every configured language until it is wired to it.
- Addresses need a civic number, a street type and a capitalised name;
  a name in all lower-case (`12 rue de la paix`) is missed, and a
  number-led capitalised phrase ending in a street word (`2024 Capital
  Drive`) is flagged. Addresses beyond that rely on the NER location tag.
- Ten bare digits are a phone number only after a cue word.

---

**Next:** [prompt-caching.md](prompt-caching.md#redaction) for redaction and provider
caches; [Business deployment runbook](runbooks/business-deployment.md) for a full setup. ·
[Docs index](README.md)
