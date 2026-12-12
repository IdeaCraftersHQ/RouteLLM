# US-0108: Routing evaluator

**Status:** shipped
**Persona:** operator running a routed server
**Slug:** RLM-ROUTING-EVAL

## User goal

As an operator, I want to replay a set of recorded outcomes (what each
endpoint scored and cost on the same prompts) through a routing config and
see what the routing earns against the best single endpoint, a
cost-matched random mix and a per-prompt oracle, so I can tell whether
my tiers pay before I change a threshold or an endpoint.

## Context

Thresholds and tier trees are set by hand. The figures that say whether
they pay need the same prompts answered by every endpoint, and a
decision for each prompt that is the one the server would make.

`python -m routellm.evals.routing report` builds that decision from the
shipped code: a controller over the config, with each router answering
with the score recorded for the prompt, and `Controller.route_prompt`
choosing per prompt. No model is called and nothing is fetched. The
figures are in-sample on the prompts that have a complete row for the
whole pool.

Page: [docs/routing-eval.md](../routing-eval.md).

## Acceptance criteria

1. `report --config C --outcomes O` prints a text report and exits 0.
2. `--format json` prints one JSON document with sorted keys, no NaN and
   floats by `repr`; two runs on the same inputs give identical bytes.
3. `--out FILE` writes the same JSON; `--stamp` adds a timestamp and
   nothing else does.
4. The figures match the hand-derived table for a two-level tier tree
   and for a flat pair; a flat config prints one tier line.
5. `--sweep` replays uniform thresholds and flags each point as on the
   frontier or dominated.
6. `--pool all` adds the endpoints the config does not reach;
   `--mix-pair`, `--tolerance`, `--acc-tol`, `--pass-threshold` and
   `--ability` (measured, config or a file) reach the figures.
7. Resolved config values are never printed, and a config error does not
   echo the value it rejected.
8. A router with no recorded score is refused and named; `--allow-partial`
   excludes the affected prompts and counts them; `--strict` exits 2 when
   any prompt is excluded.
9. A missing or invalid config, a missing or malformed outcome file
   (the error names the line), an unknown tier, a bad sweep, a bad mix
   pair, an unreadable ability file and an empty scored set each exit 2
   with one `error:` line on stderr.
10. `--gate beats-mix` exits 1 when the upper bound of the interval on
    the routing's score minus the mix's lies below 0, and exits 2 when
    there is no interval to test.

## E2E Tests

- `routellm/tests/test_routing_cli.py::test_a_report_exits_0`
- `routellm/tests/test_routing_cli.py::test_json_for_config_a_is_the_hand_derived_table`
- `routellm/tests/test_routing_cli.py::test_json_for_config_b_is_the_hand_derived_table`
- `routellm/tests/test_routing_cli.py::test_a_flat_config_prints_one_tier`
- `routellm/tests/test_routing_cli.py::test_the_text_report_for_config_a_is_the_snapshot`
- `routellm/tests/test_routing_cli.py::test_the_text_report_names_what_was_not_replayed`
- `routellm/tests/test_routing_cli.py::test_the_sweep_row_and_its_frontier_flags`
- `routellm/tests/test_routing_cli.py::test_two_runs_give_byte_identical_json`
- `routellm/tests/test_routing_cli.py::test_json_is_sorted_with_no_nan_and_floats_by_repr`
- `routellm/tests/test_routing_cli.py::test_out_writes_the_same_json_to_a_file`
- `routellm/tests/test_routing_cli.py::test_stamp_adds_a_timestamp_and_nothing_else_does`
- `routellm/tests/test_routing_cli.py::test_resolved_config_values_are_never_printed`
- `routellm/tests/test_routing_cli.py::test_a_config_error_does_not_echo_the_value_it_rejected`
- `routellm/tests/test_routing_cli.py::test_pool_all_adds_the_ignored_endpoint`
- `routellm/tests/test_routing_cli.py::test_a_forced_mix_pair`
- `routellm/tests/test_routing_cli.py::test_tolerance_and_pass_threshold_reach_the_figures`
- `routellm/tests/test_routing_cli.py::test_ability_from_a_file`
- `routellm/tests/test_routing_cli.py::test_ability_from_the_configured_quality`
- `routellm/tests/test_routing_cli.py::test_an_unscorable_router_exits_2_and_names_it`
- `routellm/tests/test_routing_cli.py::test_allow_partial_reports_the_unscorable_prompts_as_counted`
- `routellm/tests/test_routing_cli.py::test_strict_exits_2_when_any_prompt_is_excluded`
- `routellm/tests/test_routing_cli.py::test_a_malformed_outcome_set_exits_2_naming_the_line`
- `routellm/tests/test_routing_cli.py::test_an_unknown_entry_tier_exits_2`
- `routellm/tests/test_routing_cli.py::test_an_empty_scored_set_exits_2`
- `routellm/tests/test_routing_cli.py::test_the_gate_passes_on_both_fixture_configs`
- `routellm/tests/test_routing_cli.py::test_the_gate_exits_1_when_the_interval_lies_below_zero`
- `routellm/tests/test_routing_cli.py::test_the_gate_cannot_pass_without_a_mix_interval`

## Non-goals

- Calling a model, or scoring replies: the outcome set carries the
  scores.
- Replaying middleware, access, cache, quota or payment steps (the
  report lists the ones the config enables as NOT REPLAYED).
- Figures on traffic outside the recorded set.
