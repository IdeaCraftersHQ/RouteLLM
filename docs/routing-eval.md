# Routing evaluator

`python -m routellm.evals.routing report` replays a set of recorded outcomes through a routing
config and says what the routing earns: its score and cost next to the best single endpoint, a
random mix of two endpoints that costs the same, and an oracle that picks the best endpoint for
every prompt. It is for an operator who runs a gateway with a tier config and wants to know
whether the routing pays.

## What it answers

- Given prompts that every endpoint answered, with a score and a cost for each answer, what would
  this config have chosen, and what would that choice have scored and cost?
- Does that beat spending the same money on a fixed split between two endpoints?
- How far is it from the best choice per prompt, and where is it overpaying?

`report` does not call a model, fetch anything or score a reply: the scores are in the outcome set.
A set without router scores gets them from [`score-routers`](#scoring-routers), the one step that
may call out. The
figures are in-sample, on the recorded prompts only. They say nothing about prompts that are not
in the set. See [Limits](#limits).

The command replays the shipped routing decision (`Controller.route_prompt`) with every router
answering from the score recorded for the prompt, so the walk, the thresholds and the tier tree
are the server's own.

## The outcome set

A UTF-8 JSONL file. Line 1 is a meta record, every other line is one prompt. Blank lines are
skipped, and keys the reader does not know are ignored. Build the file yourself from your own scoring of recorded
answers, or import one ([Importing an outcome set](#importing-an-outcome-set)).

Meta record (line 1):

| Field | Required | Meaning |
|---|---|---|
| `kind` | yes | `"meta"` |
| `schema` | yes | Integer `1`; any other value is refused |
| `source` | no | Free text naming where the set came from; printed in the report |
| `cost_unit` | no | Default `usd_per_request`. Not checked; costs are always read as dollars per request |
| `score_range` | no | `[low, high]`, default `[0, 1]`; every cell score must lie inside it, and `low < high` |
| `answer_len_unit` | no | Default `none`. Not checked; names the unit of `answer_len` |
| `created` | no | Free text timestamp |

Prompt record (every other line):

| Field | Required | Meaning |
|---|---|---|
| `kind` | yes | `"prompt"` |
| `prompt_id` | yes | Non-empty string, unique in the file. The join key |
| `prompt` or `messages` | no | The text as one user message, or a chat `messages` list; not both. Needed only when the config has `traffic:` rules, which match on the text |
| `group` | no | String. Puts the prompt in a [group](#groups) of the report |
| `scores` | for routers | Router name to the number that router gave this prompt (its win rate for the strong side). Any finite number |
| `cells` | yes | Endpoint name to `{"score", "cost_usd", "answer_len"}`, or `null` |

Cell fields: `score` is a number inside `score_range` (higher is better); `cost_usd` is dollars for
that one request, 0 or more; a free endpoint carries `0`, never `null`; `answer_len` is 0 or more
and optional, used only for the answer-length correlation.

A cell is missing when it is absent, `null`, or has a `score` or `cost_usd` that is `null` or
absent. A missing cell means the endpoint has no usable outcome for that prompt. Missing cells are
legal, and a prompt that has one for an endpoint the figures need is left out of them
([Limits](#limits)).

The loader stops with one `error:` line that names the line number when it meets: a duplicate
`prompt_id`, an unknown `schema`, a first line that is not the meta record, a record that is not a
JSON object, a number that is not finite (`NaN`, `Infinity`) or not a number (booleans included), a
score outside `score_range`, a negative cost or answer length, both `prompt` and `messages`, a
`messages` entry without a string `role`, a file with no prompt, and an empty file.

Endpoints are named as in the config's `endpoints:`. Endpoints in the file that the config does not
reach stay in the file and are listed as ignored in the report.

## Importing an outcome set

`import` writes an outcome set from recorded data. It prints what it kept and left out on stderr
and exits 2 with one `error:` line on a bad input.

### From traces

```sh
python -m routellm.evals.routing import traces --traces DIR [--scores FILE] --out outcomes.jsonl
```

`DIR` holds the trace files of a compare replay or a shadow comparison, one JSON file per call.
The calls of one comparison share an id; it becomes the `prompt_id`, and each call is one cell.

| Field | From the trace |
|---|---|
| endpoint | `routellm.endpoint` |
| `score` | `reward.score`, else `routellm.comparison.score`, else the `--scores` row for the trace id |
| `cost_usd` | `routellm.comparison.metrics.cost_usd`; for the primary of a shadow comparison, `routellm.cost_usd` |
| `answer_len` | `frontier.usage.completion_tokens`; characters (`frontier.output_len`) if any cell has no token count, so one unit per file |
| `messages` | `input.prompt`, only when the traces captured content (`traces.capture_content`) |
| `scores` | `routellm.path[*].win_rate`, keyed by router name |
| `group` | `routellm.area` |

What to expect:

- A score exists only if a judge ran (`compare replay --judge ...`). Without one every cell has a
  `null` score and counts as missing. The primary of a shadow comparison is never judged, so it has
  a cost and no score until you rescore the traces with `python -m routellm.quality_scores score`
  (it needs captured content) and pass the file as `--scores`. Rows without a score are skipped;
  a judge score in the trace wins over the file.
- Compare replay traces have an empty `path`, so they carry no router `scores`; a config with a
  router needs the shadow traces or scores you add yourself.
- A judge score is a rubric or model reward, not correctness. Read the report's figures as score,
  not accuracy.
- Left out: traces with no comparison, a comparison error (timeout, upstream error, unsupported),
  or a cache hit. A canary answer is kept under the endpoint that served it. Two traces for one
  endpoint on one comparison make that cell missing.

### From a benchmark release

```sh
python -m routellm.evals.routing import bench --path RELEASE [--models a,b] [--datasets x,y] \
    --out outcomes.jsonl
```

`RELEASE` is a local LLMRouterBench-style results release: the `.tar.gz` (read in place, not
extracted) or an extracted directory. The command never downloads anything; get the release
yourself and keep it out of your repository. Each file is one (dataset, split, model); a dataset
may have no split directory.

- Prompt id: `<dataset>/<split>/<first 16 hex of sha256(origin_query)>`; `-` when a file has no
  split. A query that repeats inside a file gets `#2`, `#3`, ... on its later copies. `index` is
  never used.
- Endpoint id is the file's `model_name`, not its directory name. A router run in the release is
  one more column. `--models` and `--datasets` select by those names. Rename an endpoint to your
  config's name by editing the config, since the importer does not map names.
- `score` and `cost_usd` come from the record, `answer_len` from `completion_tokens` (tokens),
  `group` is the dataset, the one user message is the record's `prompt`. `ground_truth` and
  `raw_output` are not copied. A `null` score or cost is a missing cell.
- Files are joined on the prompt id alone. A file that is a subset of the others, or has other
  queries, is kept: the prompts it lacks have no cell for that model (counted as absent cells),
  and prompts only it has are prompts with fewer endpoints. With several files for one model,
  dataset and split, the latest timestamp in the file name wins.
- The release has no router scores. To replay a config with a router, add the router's `scores` to
  the file.
- The report counts prompts and cells per model and dataset, missing cells (null score or
  cost), absent cells, repeated queries, and prompts that are complete for every model. Coverage between models is uneven, so select `--models` and
  `--datasets` that overlap.

**Licence of the data.** The release is licensed MIT only to the extent of its contributors' own
rights. The benchmarks inside it (their prompts and answers) keep their own licences, and so do
model outputs under their providers' terms. The written outcome set contains the prompt text of the
benchmark rows. Check those licences before you share or publish the file or any figure drawn from
it, and do not commit the release.

## Running a report

```sh
python -m routellm.evals.routing report --config config.yaml --outcomes outcomes.jsonl
```

`--outcomes` is the only required flag. The config is resolved as the server resolves it: the
discovered layers (system, user, project, `ROUTELLM_CONFIG`) with `--config` merged last, so the
replayed config is what a server would run here. `ROUTELLM_NO_USER_CONFIG=1` leaves the user layer
out. Resolved values are hashed, never printed. See
[Configuration](../README.md#configuration).

What is replayed:

| Flag | Default | Meaning |
|---|---|---|
| `--config FILE` | none | Config file, merged over the discovered layers |
| `--outcomes FILE` | required | The outcome set |
| `--tier NAME` | `default` | Entry tier of the walk |
| `--pool config\|all` | `config` | Endpoints in the comparison: the ones the entry tier reaches, or every endpoint with a cell in the file. Use `all` when a `traffic:` rule sends a prompt outside the tier tree; without it that run stops with `decision for 'p1' names 'small', outside the pool` |
| `--sweep T1,T2,...` | none | Also replay with every tier's threshold set to each value (each in [0, 1]) and list the points |
| `--seed N` | `0` | Seed for the draws that expand a weighted endpoint group |
| `--groups FILE` | none | Group per prompt, one `prompt_id<TAB>group` line each; replaces the set's `group` labels for the prompts it names ([Groups](#groups)) |

How the figures are scored:

| Flag | Default | Meaning |
|---|---|---|
| `--pass-threshold X` | `0.5` | A score below this is a failed reply. Counts all-fail prompts and sets difficulty for the first correlation. Set it on the scale of your `score_range` |
| `--tolerance X` | `0` | Overpay: an endpoint is acceptable on a prompt when it scores within X of the best |
| `--acc-tol X` | `0` | Cost saved: a point reaches the best single endpoint's score when it is within X of it |
| `--mix-pair A,B` | search | Force the two endpoints of the mix baseline (either order) instead of searching for the best pair |
| `--ability measured\|config\|FILE` | `measured` | Ability of the chosen endpoint in the first correlation: its mean score on the set, the `quality:` of each pool endpoint in the config, or a YAML file mapping endpoint names to numbers |

Output and strictness:

| Flag | Default | Meaning |
|---|---|---|
| `--format text\|json` | `text` | Report layout on stdout |
| `--out FILE` | none | Also write the JSON report to FILE (parent directories are created), whatever `--format` is |
| `--per-prompt` | off | List every scored prompt with its choice, path, score and cost |
| `--stamp` | off | Add a `generated_at` timestamp to the report |
| `--strict` | off | Exit 2 if any prompt is excluded from the figures |
| `--allow-partial` | off | Exclude prompts that reach a router with no recorded score, instead of refusing |
| `--ignore-unreplayed` | off | Replay a config that enables a middleware which calls a model, leaving it out |
| `--gate beats-mix` | none | Exit 1 when the routing is credibly worse than the cost-matched mix ([Exit codes](#exit-codes)) |

## A worked example

A config with three endpoints and two tiers. `default` asks router `mf` and sends a prompt it
scores 0.5 or more to `big`, the rest to tier `lower`; `lower` asks router `sw_ranking` and picks
`mid` or `small`.

```yaml
endpoints:
  big:   {model: gpt-4o}
  mid:   {model: gpt-4o-mini}
  small: {model: "ollama_chat/qwen3:8b"}

tiers:
  default: {router: mf, threshold: 0.5, strong: big, weak: lower}
  lower:   {router: sw_ranking, threshold: 0.5, strong: mid, weak: small}
```

The outcome set, eight prompts, each answered by the three endpoints, with both routers' scores
recorded. `p8` has no `mid` cell:

```json
{"kind":"meta","schema":1,"source":"hand-built","cost_unit":"usd_per_request","score_range":[0,1],"answer_len_unit":"tokens"}
{"kind":"prompt","prompt_id":"p1","prompt":"question p1","group":"g1","scores":{"mf":0.2,"sw_ranking":0.3},"cells":{"big":{"score":1,"cost_usd":0.1,"answer_len":20},"mid":{"score":1,"cost_usd":0.02,"answer_len":20},"small":{"score":1,"cost_usd":0.004,"answer_len":20}}}
{"kind":"prompt","prompt_id":"p2","prompt":"question p2","group":"g1","scores":{"mf":0.3,"sw_ranking":0.7},"cells":{"big":{"score":1,"cost_usd":0.1,"answer_len":60},"mid":{"score":1,"cost_usd":0.02,"answer_len":60},"small":{"score":0,"cost_usd":0.004,"answer_len":60}}}
{"kind":"prompt","prompt_id":"p3","prompt":"question p3","group":"g1","scores":{"mf":0.8,"sw_ranking":0.1},"cells":{"big":{"score":1,"cost_usd":0.1,"answer_len":200},"mid":{"score":0,"cost_usd":0.02,"answer_len":200},"small":{"score":0,"cost_usd":0.004,"answer_len":200}}}
{"kind":"prompt","prompt_id":"p4","prompt":"question p4","group":"g2","scores":{"mf":0.9,"sw_ranking":0.2},"cells":{"big":{"score":1,"cost_usd":0.1,"answer_len":30},"mid":{"score":1,"cost_usd":0.02,"answer_len":30},"small":{"score":1,"cost_usd":0.004,"answer_len":30}}}
{"kind":"prompt","prompt_id":"p5","prompt":"question p5","group":"g2","scores":{"mf":0.4,"sw_ranking":0.6},"cells":{"big":{"score":0,"cost_usd":0.1,"answer_len":100},"mid":{"score":0,"cost_usd":0.02,"answer_len":100},"small":{"score":0,"cost_usd":0.004,"answer_len":100}}}
{"kind":"prompt","prompt_id":"p6","prompt":"question p6","group":"g2","scores":{"mf":0.1,"sw_ranking":0.2},"cells":{"big":{"score":1,"cost_usd":0.1,"answer_len":40},"mid":{"score":0,"cost_usd":0.02,"answer_len":40},"small":{"score":1,"cost_usd":0.004,"answer_len":40}}}
{"kind":"prompt","prompt_id":"p7","prompt":"question p7","group":"g2","scores":{"mf":0.6,"sw_ranking":0.4},"cells":{"big":{"score":0,"cost_usd":0.1,"answer_len":150},"mid":{"score":1,"cost_usd":0.02,"answer_len":150},"small":{"score":1,"cost_usd":0.004,"answer_len":150}}}
{"kind":"prompt","prompt_id":"p8","prompt":"question p8","group":"g2","scores":{"mf":0.4,"sw_ranking":0.9},"cells":{"big":{"score":1,"cost_usd":0.1,"answer_len":90},"small":{"score":0,"cost_usd":0.004,"answer_len":90}}}
```

```sh
python -m routellm.evals.routing report --config config.yaml --outcomes outcomes.jsonl
```

```
routing report  config=config.yaml  tier=default  outcomes=outcomes.jsonl (source=hand-built)
rows: 8  scored: 7  excluded: 1 (choice has no cell: 1)  ignored endpoints: -
determinism: seed=0 scores=recorded:mf,sw_ranking  frozen: sidecar=-  not replayed: -
endpoint   score   $/req     total$
big        0.7143  0.100000  0.700000
mid        0.5714  0.020000  0.140000
small      0.5714  0.004000  0.028000
routing    0.7143  0.049714  0.348000
best single:        big  0.7143 @ $0.100000/req
cost-matched mix:   big/small w=0.4762  score 0.6395  Delta +0.0748 [-0.1929, +0.3426]
                    mix needs $0.100000 for score 0.7143; routing saves $0.050286/req
oracle:             0.8571 @ $0.020000/req   gap 0.1429 score, +$0.029714/req
cost saved at best-single score: $0.050286/req (50.29%)  [point: shipped]
overpay 0.2857  opportunity 0.8571  cond 0.3333  overpaid $0.016000/req  quality errors 0.1429
gamma(difficulty, chosen ability) -0.1111   gamma(answer length, chosen cost) +0.6250
all-fail prompts: 1
picks: big 3 (0.4286)  mid 2 (0.2857)  small 2 (0.2857)
tier default  n 7  strong(big) 0.4286  routing 0.7143 @ $0.049714/req  best single big 0.7143 @ $0.100000/req  oracle 0.8571 @ $0.020000/req  overpay 0.2857
tier lower  n 4  strong(mid) 0.5000  routing 0.7500 @ $0.012000/req  best single small 0.5000 @ $0.004000/req  oracle 0.7500 @ $0.008000/req  overpay 0.2500
ability: measured
caveat: in-sample on the scored set; the mix pair and weight are fitted on it
```

How to read it, line by line:

- **Header (3 lines).** Config, entry tier, outcome file and its `source`. Then `rows` (prompts in
  the file), `scored` (prompts in the figures), `excluded` with the reason, and the endpoints in
  the file that the config does not reach. The third line is the determinism record in short: seed,
  where each router's scores came from, the frozen files, and what was not replayed. Here `p8` is
  excluded: the config sends it to `mid`, which has no cell for it.
- **Endpoint table.** Each pool endpoint's mean score, mean cost per request and total cost over
  the scored prompts, then the same for the routing. Every row uses the same 7 prompts.
- **best single.** The endpoint with the highest mean score; ties go to the lower cost, then the
  name. It is chosen after seeing the outcomes, so it is a flattering baseline.
- **cost-matched mix.** A random split of requests between two endpoints, set so that it
  costs the routing's cost per request. Here 47.62% to `big` and the rest to `small`. `score` is
  the mix's expected score; `Delta` is the routing's score minus it, and the brackets are a 95%
  interval from the paired per-prompt differences (a normal approximation). An interval that
  holds 0, as here, means these 7 prompts do not separate the routing from the mix. The second
  line is the cost a mix of that pair would need to reach the routing's score, and the difference:
  `routing saves` when the routing is cheaper, `routing costs ... more` when not. It reads `mix
  cannot reach score X on this pair` when the routing's score lies outside the pair's scores. With
  no pair that brackets the routing's cost the line is `n/a (unmatched: ...)` with the reason
  (`one endpoint`, `equal costs`, `routing cheaper than every endpoint`, `routing dearer than every
  endpoint`).
- **oracle.** Per prompt the highest-scoring pool endpoint, ties to the cheaper. `gap` is the
  oracle's score minus the routing's, then the routing's cost per request minus the oracle's
  (`+` means the routing costs more).
- **cost saved at best-single score.** The cheapest point (the config as shipped, plus each
  `--sweep` point) whose score reaches the best single endpoint's, as dollars per request and as a
  share of the best single's cost. `[point: shipped]` names the config as is. `not reached` when no
  point gets there. A negative figure means the routing costs more than the best single at that
  score.
- **overpay line.** An endpoint is acceptable on a prompt when it scores within `--tolerance` of
  the best there. `opportunity` is the share of prompts where the acceptable endpoints differ in
  cost; `overpay` the share where the routing picked an acceptable endpoint that is dearer than the
  cheapest acceptable one; `cond` is overpay over opportunity; `overpaid` the mean extra cost per
  request; `quality errors` the share where it picked an unacceptable endpoint.
- **gamma lines.** Two Goodman-Kruskal rank correlations, from -1 to +1, with tied pairs ignored
  (`n/a` when no pair is untied). The first, difficulty against the chosen endpoint's ability, is
  positive when harder prompts (more pool endpoints under `--pass-threshold`) go to stronger
  endpoints. The second, answer length against the chosen endpoint's cost, is negative when long
  answers go to cheap endpoints; it needs `answer_len` on every pool cell, and shows `n/a` when
  there is none. With 7 prompts neither is more than a hint.
- **all-fail prompts.** Prompts where every pool endpoint scores under `--pass-threshold`: no
  routing could have helped on them.
- **picks.** How many scored prompts went to each endpoint, and the share.
- **tier lines.** One per tier that scored prompts passed through: how many (`n`), the share sent
  to its strong side, the routing's score and cost on those prompts, and the best single endpoint,
  the oracle and the overpay rate over the endpoints under that tier.
- **Last lines.** `NOT REPLAYED: ...` lines, if any ([below](#what-the-replay-covers)); the
  source of the ability used by the first correlation; and a reminder that the figures are
  in-sample.

`--sweep` replays the config with every tier's threshold set to each value and lists the points
beside the shipped one. With `--sweep 0.2,0.5,0.8` the lines after `cost saved` become:

```
cost saved at best-single score: $0.068571/req (68.57%)  [point: threshold=0.8]
  t=0.2  0.5714 @ $0.088571/req  dominated
  t=0.5  0.7143 @ $0.049714/req  dominated
  t=0.8  0.7143 @ $0.031429/req  frontier
```

A point is `frontier` when no other point scores at least as much for at most the cost, with one
of the two strictly better. `--per-prompt` adds one line per scored prompt after the tier lines:

```
per prompt:
  p1  small  default->lower > lower->small  1.0000  $0.004000
  p2  mid  default->lower > lower->mid  1.0000  $0.020000
  p3  big  default->big  1.0000  $0.100000
  p4  big  default->big  1.0000  $0.100000
  p5  mid  default->lower > lower->mid  0.0000  $0.020000
  p6  small  default->lower > lower->small  1.0000  $0.004000
  p7  big  default->big  0.0000  $0.100000
```

## JSON output

`--format json` prints the report as one document; `--out` writes the same text to a file. Keys are
sorted, floats keep their full precision, a figure that does not exist is `null`, never NaN.

Top-level keys: `schema` (1), `config` (`path`, `sha256` of the resolved config, `sources`),
`entry_tier`, `outcomes` (`path`, `sha256`, `source`), `determinism`, `coverage`, `endpoints`,
`routing`, `best_single`, `mix`, `oracle`, `cost_saved` (an object, or the string `"not_reached"`),
`overpay`, `gamma`, `sweep`, `tiers`, `picks`, `groups` (only when the prompts carry groups) and,
only on request, `per_prompt` and `generated_at`. An excerpt of `--format json` for the example above:

```json
{
  "best_single": {
    "cost_per_req": 0.1,
    "cost_total": 0.7000000000000001,
    "id": "big",
    "score": 0.7142857142857143
  },
  "coverage": {
    "excluded": {
      "choice_no_cell": 1,
      "choice_not_in_outcomes": 0,
      "incomplete_pool": 0,
      "no_router_score": 0
    },
    "ignored_endpoints": [],
    "n": 8,
    "scored": 7
  },
  "determinism": {
    "allow_partial": false,
    "catalog_snapshot": null,
    "config_sha256": "03aa57ed5beefeb98b13c740afe40134727c591aeb17b803fbf7c70cfd789a51",
    "not_replayed": [],
    "outcomes_sha256": "a3e36fe3d5280ab533c84fdc6d1c057ee0ac5e05c44b4e53c72626768a495338",
    "quality_sidecar": null,
    "score_source": {
      "mf": {
        "of": 8,
        "prompts": 8,
        "source": "outcome set scores"
      },
      "sw_ranking": {
        "of": 8,
        "prompts": 8,
        "source": "outcome set scores"
      }
    },
    "seed": 0,
    "threshold_override": null,
    "tier": "default"
  },
  "entry_tier": "default",
  "mix": {
    "ci": [
      -0.1929406222602859,
      0.3426004862058641
    ],
    "delta": 0.0748299319727891,
    "mix_saving": 0.05028571428571429,
    "pair": [
      "big",
      "small"
    ],
    "score": 0.6394557823129252,
    "sd": 0.3614629120364712,
    "unmatched": null,
    "w": 0.4761904761904763
  },
  "oracle": {
    "acc_gap": 0.1428571428571428,
    "cost_gap": 0.029714285714285717,
    "cost_per_req": 0.02,
    "cost_total": 0.14,
    "rel_gap": 0.16666666666666663,
    "score": 0.8571428571428571
  },
  "schema": 1
}
```

The report is deterministic: the same config, outcome bytes, seed and frozen files give the same
bytes, and a run printed with `--format json` and one written with `--out` are identical. The one
field that varies is `generated_at`, present only with `--stamp`. The `determinism` record holds
what the run read: the hash of the resolved config and of the outcome file, the seed, the entry
tier, `threshold_override` (null in a shipped run), `allow_partial`, the models.dev snapshot's path
and fetch time if one was read (`catalog_snapshot`), the quality sidecar's path and hash if the
config has `quality_from:` (`quality_sidecar`), how many prompts carried a recorded score for each
router (`score_source`), and the `not_replayed` list.

## Scoring routers

`report` only reads the `scores` column. `score-routers` fills it: it builds the routers the
config's tier tree reaches, through the same `Controller` a server builds, and writes each
prompt's strong win rate (`Controller.batch_calculate_win_rate`) under the router's name. Use it
for a set that has no router scores, or after a config change whose thresholds or tiers reach a
router the set has no scores for.

```sh
python -m routellm.evals.routing score-routers --config config.yaml \
  --outcomes outcomes.jsonl --out scored.jsonl
python -m routellm.evals.routing report --config config.yaml --outcomes scored.jsonl
```

It never calls an answer model. It is the only subcommand that may reach anything else, and it
says so on stderr before it builds a router:

```
score-routers: scoring up to 8 prompt(s) with router(s) mf, sw_ranking. This step may call the embedding endpoint 'embedding' (one call per prompt, for sw_ranking); whatever the routers download when they load (checkpoints, datasets). It never calls an answer model.
```

| Flag | Default | Meaning |
|---|---|---|
| `--config FILE` | none | Config file, merged over the discovered layers, as for `report` |
| `--outcomes FILE` | required | The set to score |
| `--out FILE` | required | Where to write the scored set. May be the input path; the input is not touched otherwise |
| `--tier NAME` | `default` | Entry tier; the routers are the ones its tree reaches |
| `--router NAME` | all | Score only this router (repeatable) |
| `--overwrite` | off | Rescore a prompt that already has a score for the router. Without it, recorded scores are kept and only missing ones are computed |
| `--workers N` | controller default | Scoring threads; `1` is serial. Routers that cannot score in parallel are run serially whatever this says |

A prompt needs text (`prompt` or `messages`) to be scored. One without it is left as it is and
counted (`no text`); `report` then excludes it as `no router score`. With nothing left to score
the command prints no notice and calls nothing. A router that raises stops the run with one
`error:` line naming the router, and nothing is written. A score that is not a finite number is
refused.

What each router needs, from the code:

| Router | Needs |
|---|---|
| `random` | Nothing. It scores each prompt with a fresh uniform draw, so a rescoring gives different numbers; its scores are not evidence about the routing |
| `bert` | The `ml` extra (torch, transformers) and `bert.checkpoint_path`: a local directory, or a Hugging Face id that is downloaded on first load. No call after the load |
| `causal_llm` | The `ml` extra, `causal_llm.checkpoint_path` and its base model (a Hugging Face download; large) |
| `mf` | The `ml` extra and `mf.checkpoint_path`, and an embedding endpoint: each prompt is embedded through it |
| `sw_ranking` | The `datasets` package, the Hugging Face battle and embedding datasets (downloaded on load), and an embedding endpoint: each prompt is embedded through it |
| A hosted router (`requires_upstream`) | `<router>.upstream: <registry endpoint>`; each prompt is sent to that endpoint's `api_base`, with its key. No router of this kind ships in the repo; an extension registers one |

The embedding endpoint is the one named `embedding` under `endpoints:`, or the one named by
`embeddings.endpoint:`. As in a server, the run stops before scoring when an embedding router is
reached and there is none. The routers' own settings come from the config as a server reads them
(`bert: {checkpoint_path: ...}`).

## Groups

When the prompts carry a `group` label, or `--groups FILE` gives one, the report adds a block after
the tiers. Where the groups come from is outside the tool: build them however you like. A prompt
with no label forms the group `(none)`. Without any label the block and the `groups` key are absent
and the rest of the report is unchanged.

```
group g1  n 3  routing 1.0000 @ $0.041333/req  best single big 1.0000 @ $0.100000/req  oracle 1.0000 @ $0.041333/req
group g2  n 4  routing 0.5000 @ $0.056000/req  best single small 0.7500 @ $0.004000/req  oracle 0.7500 @ $0.004000/req
group best single (in-sample):  0.8571 @ $0.045143/req  Delta +0.1429 [-0.1371, +0.4229] vs big  saves $0.054857/req
group best single (cross-fit):  0.7143 @ $0.022286/req  Delta +0.0000 [-0.4277, +0.4277] vs big  saves $0.077714/req
group cross-fit vs mix:  big/small w=0.1905  Delta +0.1156 [-0.1252, +0.3565]
verdict: per-group quality pays: the cross-fitted line ties best single on score at lower dollars
```

Each `group` line is that group's part of the scored set: prompts, the routing, the group's best
single endpoint and the oracle. The two `group best single` lines pool one endpoint per group:

- **in-sample**: each group's best single endpoint, chosen and scored on the same prompts. It is
  optimistic: with many small groups it finds a winner by chance.
- **cross-fit**: two folds by position in the scored set (index modulo 2, so it follows the file
  order and needs no seed). Each prompt is scored with the endpoint its group's best single is on
  the other fold. A group with no prompt on the other fold uses that fold's overall best single.

`Delta` is the pooled score minus the global best single's, paired per prompt, with the same
interval as the mix; `saves` is the difference in dollars per request. `group cross-fit vs mix` is
the cross-fit line against the cost-matched mix of two endpoints at the line's own cost, built as
in the main report (same pair rule, same paired interval).

The verdict says per-group quality pays in two cases only: the cross-fit line beats the global
best single and the cost-matched mix, each with an interval lower bound above 0; or it ties the
global best single on score (equal mean) at lower dollars. The tie case has no mix test, since it
claims no score gain. Beating the best single but not the mix is reported as not paying. A gain
in-sample with none cross-fitted is noise. In JSON the block is `groups`: `rows`, `best_single`,
`group_best_single` (with `picks`), `cross_fitted` (with `fold_picks`, one map per fold, and
`mix`, shaped as the top-level `mix`), `folds` and `verdict` (`pays`; `beats_mix`, null when the
mix has no interval; and `reason`: `beats_best_single_and_mix`, `beats_best_single_not_mix`,
`ties_at_lower_cost` or `no_gain`).

## What the replay covers

| | |
|---|---|
| Replayed | The tier walk of the config: routers, thresholds, inheritance, nested tiers, `traffic:` rules (they need prompt text in the file), capability checks that read the request, and weighted group expansion |
| Recorded | Router scores. Each router answers with the score in the prompt's `scores`, compared with the threshold by the shipped code |
| Frozen | The `quality_from:` sidecar, read as a file and hashed; the models.dev snapshot on disk, read as it is and never fetched, whatever its age |
| Seeded | The draws that expand weighted groups, from `--seed` |
| Not replayed | `intents`, `decision`, `policy`, `policy_routing`, `egress_gates`, `access`, `transforms`, `redact`, `resilience`, and, when enabled, `cache`, `comparison`, `session_affinity`, `canary`, `quota`, and endpoints with `pay` |

An enabled section the replay does not carry is printed as `NOT REPLAYED: <name>` under the
tier lines, and in the `not_replayed` list of the JSON. The prompt went through the walk without
that step, so the report describes the tiers alone. Example, for the same endpoints with `cache:
{enabled: true}` and a one-tier config, its third header line and closing lines:

```
determinism: seed=0 scores=recorded:mf  frozen: sidecar=-  not replayed: cache
NOT REPLAYED: cache
ability: measured
caveat: in-sample on the scored set; the mix pair and weight are fitted on it
```

`intents` calls a model before the walk, so the run is refused unless you pass
`--ignore-unreplayed`:

```
error: the config enables intents, which calls a model before the walk and is not replayed; pass the ignore flag to replay without it
```

Every router the walk reaches needs a recorded score in the outcome set, so the scores must be
computed beforehand and stored in `scores` (see [Scoring routers](#scoring-routers)). When a router has none on any prompt the run stops:

```
error: no recorded score for router(s): sw_ranking (level lower). Record scores for them or allow partial replay
```

A router that has a score on some prompts but not all is not refused: a prompt that reaches it
without one is excluded (`no router score` in the header) and the figures use the rest, with or
without `--allow-partial`. The flag changes the outcome only for a router that has no score on any
prompt: it then excludes the prompts that reach it instead of refusing the run. Check `excluded` in
the header, or pass `--strict` to exit 2 when anything was left out.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Report produced |
| 1 | Only with `--gate beats-mix`: the upper bound of the interval on the routing's score minus the mix's lies below 0 |
| 2 | Usage, config or outcome problem; a router with no recorded score; no scored prompt; a prompt excluded under `--strict`; `--gate` with no interval to test |

Errors are one line on stderr, `error: ...`. Examples of exit 2:

```
$ python -m routellm.evals.routing report --config config.yaml --outcomes dup.jsonl
error: line 10: duplicate prompt_id 'p1' (first on line 2)
$ python -m routellm.evals.routing report --config config.yaml --outcomes range.jsonl
error: line 2: cell 'big' score 1.5 is above 1.0
$ python -m routellm.evals.routing report --config config.yaml --outcomes outcomes.jsonl --tier nope
error: unknown entry tier 'nope'. Configured tiers: default, lower
$ python -m routellm.evals.routing report --config config.yaml --outcomes partial.jsonl --allow-partial --strict
error: --strict: 2 prompt(s) excluded (no_router_score: 1, choice_no_cell: 1)
$ python -m routellm.evals.routing report --config config.yaml --outcomes outcomes.jsonl --sweep 2
error: --sweep thresholds must lie in [0, 1], got '2'
```

`--gate beats-mix` is for CI: it passes unless the data says the routing is worse than a random
mix at the same cost. The interval is wide on a small set, so a gate on a handful of prompts
rarely fails. A set of 20 prompts, two endpoints and a router whose scores are backwards (high for prompts
both endpoints answer, low for those only the strong one does; `g1` to `g10` score 1 on `big`
and `small`, `g11` to `g20` score 1 on `big` and 0 on `small`, costs 0.1 and 0.01), run with `--gate beats-mix`:

```
routing report  config=gate.yaml  tier=default  outcomes=gate.jsonl (source=hand-built)
rows: 20  scored: 20  excluded: 0  ignored endpoints: -
determinism: seed=0 scores=recorded:mf  frozen: sidecar=-  not replayed: -
endpoint   score   $/req     total$
big        1.0000  0.100000  2.000000
small      0.5000  0.010000  0.200000
routing    0.5000  0.055000  1.100000
best single:        big  1.0000 @ $0.100000/req
cost-matched mix:   big/small w=0.5000  score 0.7500  Delta -0.2500 [-0.3624, -0.1376]
                    mix needs $0.010000 for score 0.5000; routing costs $0.045000/req more
oracle:             1.0000 @ $0.055000/req   gap 0.5000 score, +$0.000000/req
cost saved at best-single score: not reached
overpay 0.5000  opportunity 0.5000  cond 1.0000  overpaid $0.045000/req  quality errors 0.5000
gamma(difficulty, chosen ability) -1.0000   gamma(answer length, chosen cost) n/a
all-fail prompts: 0
picks: big 10 (0.5000)  small 10 (0.5000)
tier default  n 20  strong(big) 0.5000  routing 0.5000 @ $0.055000/req  best single big 1.0000 @ $0.100000/req  oracle 1.0000 @ $0.055000/req  overpay 0.5000
ability: measured
caveat: in-sample on the scored set; the mix pair and weight are fitted on it
error: --gate beats-mix: the interval's upper bound is -0.1376, below 0
```

## Limits

- **Complete cases only.** A prompt is scored only when the chosen endpoint and every pool endpoint
  have a complete cell. One missing cell drops the prompt from every figure, including the other
  endpoints' rows. The header counts what was dropped and why (`no router score`, `choice not in
  outcomes`, `choice has no cell`, `incomplete pool`). If the missing cells are not random, the
  scored set is biased; use `--strict` to refuse such a set.
- **Hindsight baselines.** The best single endpoint, the mix pair and its weight, and the oracle
  are all picked with the outcomes in view. The routing's thresholds may have been tuned on the
  same prompts. Read every figure as in-sample; it is not a forecast.
- **Groups are small.** A group of a few prompts gives a noisy best single, and the cross-fit
  line then trails the in-sample one; read the verdict, not the in-sample line.
- **Small samples.** The mix interval assumes a normal approximation to the mean of the paired
  differences, and the correlations are rank counts. Both are shaky below a few dozen prompts.
- **Scores are yours.** The report is only as good as the scores in the file, and the router scores
  in `scores` must be the ones those routers give on the same prompt text.

