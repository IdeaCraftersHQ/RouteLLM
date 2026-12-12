# US-0109: Routing evaluator inputs and group figures

**Status:** shipped
**Persona:** operator running a routed server
**Slug:** RLM-ROUTING-EVAL-INPUTS

## User goal

As an operator, I want to build an outcome set from my own traces or from
a benchmark release I already have, fill in router scores the set lacks,
and see per-group figures, so I can run the routing evaluator on real
prompts and tell whether choosing an endpoint per group of prompts pays
before I build it into the server.

## Context

`report` (US-0108) reads an outcome set but nothing wrote one, and it
refuses a set without a score for each router the config reaches.

- `import traces` reads compare-replay and shadow trace directories,
  with an optional scores file for the cells no judge scored.
- `import bench` reads a benchmark release from a local path (tarball or
  directory). Nothing is downloaded; prompts, scores, costs and token
  counts are copied, never ground truth or raw model output. Third-party
  benchmark content keeps its own licences.
- `score-routers` builds the config's routers as a server does and writes
  each prompt's win rate per router. It is the only step that may reach an
  embedding endpoint or a router upstream, and it says so before it does.
  It never calls an answer model.
- The report adds a group block when prompts carry a group label (or
  `--groups FILE` gives one): per-group rows, and one endpoint per group
  pooled in-sample and 2-fold cross-fitted, against the global best single
  and the cost-matched mix.

Page: [docs/routing-eval.md](../routing-eval.md).

## Acceptance criteria

1. `import traces DIR` writes an outcome set that `report` accepts:
   judged cells carry the judge score, unjudged cells and the primary carry
   none, costs come from the comparison metrics and prompt text appears
   only when content was captured.
2. A scores file fills missing scores; a judge score in the trace wins.
   Cached answers and traces without a comparison are left out; two traces
   for one endpoint on one comparison make that cell missing.
3. `import bench PATH` gives the same file from a tarball or its extracted
   directory, joins cells on dataset, split, query hash and occurrence,
   keeps subset and reordered files (the prompts they lack are absent
   cells), treats a null score as missing and reports coverage.
4. `score-routers` makes a set with no router scores replayable for a
   config. It prints its notice before any router is built, keeps recorded
   scores unless `--overwrite`, leaves prompts without text unscored and
   counted, and writes nothing when a router fails or returns a
   non-finite score.
5. With prompts labelled, the report prints a group block whose figures
   match the hand-derived values; without labels, the output is unchanged.
6. The group verdict says per-group quality pays only when the
   cross-fitted line beats both the global best single and the
   cost-matched mix with an interval above 0, or ties the best single on
   score at lower dollars.
7. A malformed input (trace directory, release, groups file) exits 2 with
   one `error:` line.

## E2E Tests

- `routellm/tests/test_routing_import.py::test_judged_compare_replay`
- `routellm/tests/test_routing_import.py::test_primary_has_cost_but_no_score_and_shadow_carries_the_router_score`
- `routellm/tests/test_routing_import.py::test_a_scores_file_fills_the_missing_scores_and_judge_scores_win`
- `routellm/tests/test_routing_import.py::test_two_traces_for_one_endpoint_make_the_cell_missing`
- `routellm/tests/test_routing_import.py::test_imported_shadow_traces_go_through_the_report`
- `routellm/tests/test_routing_import.py::test_the_release_in_the_real_layout`
- `routellm/tests/test_routing_import.py::test_a_directory_gives_the_same_file_as_the_tarball`
- `routellm/tests/test_routing_import.py::test_a_subset_or_reordered_file_joins_by_query_and_leaves_absent_cells`
- `routellm/tests/test_routing_import.py::test_imported_bench_goes_through_the_report`
- `routellm/tests/test_routing_import.py::test_import_errors_are_one_line_exit_2`
- `routellm/tests/test_routing_scores.py::test_scoring_makes_the_set_replayable_for_the_config`
- `routellm/tests/test_routing_scores.py::test_the_notice_comes_before_any_router_is_built`
- `routellm/tests/test_routing_scores.py::test_recorded_scores_are_kept_unless_overwrite`
- `routellm/tests/test_routing_scores.py::test_a_failing_router_names_itself_and_writes_nothing`
- `routellm/tests/test_routing_scores.py::test_cli_scores_then_report_replays`
- `routellm/tests/test_routing_scores.py::test_a_real_bert_router_scores_offline` (needs the `ml` extra)
- `routellm/tests/test_routing_groups.py::test_cross_fitted_group_best_single`
- `routellm/tests/test_routing_groups.py::test_verdict_pays_by_tie_on_score_at_lower_dollars`
- `routellm/tests/test_routing_groups.py::test_beating_best_single_without_beating_the_mix_does_not_pay`
- `routellm/tests/test_routing_groups.py::test_a_set_without_groups_prints_no_group_block`
- `routellm/tests/test_routing_groups.py::test_a_bad_groups_file_is_exit_2_with_one_error_line`
- `routellm/tests/test_routing_groups.py::test_the_text_block`

## Non-goals

- Downloading a benchmark release or committing any of its content.
- Building the groups (clustering): labels come from outside.
- Choosing an endpoint per group at request time; this only measures
  whether doing so would pay.
