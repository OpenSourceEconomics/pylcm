---
title: Certification and preflight
---

# Certification and preflight

An edit to a file under `src/` can turn the candidate certificate red. This page says
what the certificate checks, what its file seals mean, and what to do when either fails.

It also disambiguates one word. "Preflight" names three unrelated things in this
repository, and only the first is a runtime concept:

- **simulation preflight** — the action grids and gated-edge cohorts a simulation
  resolves before it runs; `tests/simulation/test_preflight_contract.py` and its
  ordering, state-reuse and buffer siblings belong here;
- **benchmark preflight** — `benchmarks/preflight.py`, reached through the pixi task
  `asv-preflight`;
- there is **no CI preflight stage**. The thing that behaves like one is the pre-commit
  hook `candidate-certificate-seals`.

## What the candidate certificate claims

`tests/candidate_certificate/direct_flow.py` proves route-local candidate-array flow
from `Q_and_F` to the full reducers, along five named corridors: the collective solve,
its streamed variant, the collective simulate, and the taste-shock solve and simulate.
Every regime has members, and a regime with one member has exactly one. So every route
carries a trailing member axis. The module docstring of `direct_flow.py` is the
authoritative statement of the claim and of its boundary.

The boundary matters as much as the claim. The certificate says nothing about the
*economics*: user DAGs, constraints, transitions, continuation values and interpolation
are an explicit semantic boundary and are not re-proved. What it proves is that the
arrays a route builds are the arrays that route reduces, with no intervening
candidate-changing expression, in the bodies listed under "What is certified" below.

## What is certified

The certificate checks three things, and only these.

**The bodies the analysis reads, statement by statement.**
`verify_direct_candidate_flow` fetches each of these bodies by name and compares it with
an exact AST shape or a reviewed declaration. By family:

| Family                           | Source                                                                                                                                                                              | What the check reads                                                                                                                                             |
| -------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Solve and simulate corridors     | `regime_building/max_Q_over_a.py`                                                                                                                                                   | the hard-max, streamed and taste-shock routes from the Q/F origin to the full reducer, their kernel classes and builder wiring, the Gumbel draw, the product map |
| Reducers                         | `regime_building/argmax.py`, `collective.py`, `logsum.py`                                                                                                                           | the paired maxima, collective scalarization and readout, the EV1 decider, the logsum and softmax                                                                 |
| Native program graph and callers | `solution/grid_search.py`, `execution/core_program.py`, `regime_building/processing.py`                                                                                             | the program declaration, the shared builder, materialization and resolution, dense reducers and publication                                                      |
| Streaming and output layout      | `solution/action_streaming.py`, `execution/output_layout.py`, `execution/value_transfer.py`, `solution/backward_induction.py`, `solution/feasibility.py`                            | C-order block evaluation, planned lowering and identity return, source-core input adapters, V/D publication, the feasibility summary's value                     |
| State-action space               | `grids/base.py`, `state_action_space` engine and simulation adapters, `simulation/simulate.py`                                                                                      | full, order-preserving action publication and replacement                                                                                                        |
| Current-IID adapter              | `current_iid.py` and its callers                                                                                                                                                    | forwarding, guard position, signatures and status                                                                                                                |
| Decoupled bounds                 | `regime_building/max_Q_over_a.py` (decoupled reductions)                                                                                                                            | one evaluated bound record across the dense reductions                                                                                                           |
| Overload declarations            | `upper_envelope/segment_envelope.py`, `egm/nbegm_query.py`, `egm/nbegm_step.py`, `upper_envelope/query.py`, `constraints/dynamic_bound.py`, `solution/egm.py`, `egm/dcegm_query.py` | the ordered typing stubs beside each runtime body                                                                                                                |

A new statement inside one of these bodies is not assumed harmless: it fails the check
until it enters the reviewed shape. That strictness is the value of the check and the
reason an innocent refactor of one of these bodies turns the certificate red.

**The file seal: code in a certified file changed.** Every certified source is sealed in
two places, the generated inventory `tests/candidate_certificate/sources.json` and the
`_SOURCE_SEALS` map in `direct_flow.py`; `check_seals.py --fix` rewrites both. The seal
is the SHA-256 of the file's code: a canonical dump of the parsed module with every
module, class and function docstring removed (`generate_sources.sha256_code`). Comments,
docstrings, formatting and marker comments (`# noqa`, keyword-only markers) leave it
unchanged; the lint hooks read the markers on each commit. Any code edit anywhere in the
file changes it. A changed seal means "code in this file changed, look at the diff". It
is not a proof of anything, and `check_seals.py --fix` renews it. The inventory itself
is derived from the certificate's AST: `generate_sources.py` collects the
repository-relative path literal of every `_parse` obligation in
`tests/test_grid_search_candidate_certificate.py`.

The inventory lists each certified source once, under `sources`. Each profile in
`derived_policy.profiles` (`fast`, `certified`) references that list —
`"inventory": "sources"` — and carries one explicit override slot, `exclude_sources`,
naming inventory paths the profile drops. The slot is the only hand-maintained part of
the file: regeneration keeps it, and the verifier refuses an exclusion that names a path
absent from the inventory or names one twice. `schema_version` is `"2"`;
`generate_sources.py` refuses an inventory in another schema.

**Reviewable declarations.** Exact field tuples of the transport dataclasses, verbatim
enum bodies, module-level binding counts and import lists. No tool rewrites them; adding
a field to `CoreExecutionRequirements` means adding the field line to its tuple in the
same commit.

**Everything else is covered by tests.** A function no check above reads, in a certified
file or outside one, is protected by the tests of the values it returns and by the
shared `immutability` hook over `src/_lcm` and `src/lcm`
(`.ai-instructions/hooks/immutability.py`), which refuses attribute writes after
construction, `nonlocal` rebinding and mutable containers at a boundary. The certificate
does not descend into a callee, so a callee of a checked body is checked only if it is
itself in the table.

### Anchors are named by search string, not by line number

`direct_flow.py` is several thousand lines long. Every anchor is found by searching for
the literal string — the `class_name="..."` argument, the field line, the enum body. Any
procedure, note or review comment that identifies an anchor by line number is already
stale. Cite the string.

## The pre-commit gate

`.pre-commit-config.yaml` runs `candidate-certificate-seals` on any change under `src/`,
to `tests/candidate_certificate/`, or to the certificate module itself. It takes a few
seconds, and it exists because a stale seal fails the certificate tests on every CI
platform and nowhere earlier.

pre-commit.ci skips it, as it skips every hook that needs Pixi. The `hooks` job in
`.github/workflows/ty.yml` runs it instead, on every pull request, together with the
other skipped hooks that make sense on a runner;
`tests/ci/test_ci_workloads_manifest.py` fails if a skipped hook runs in no Actions job
without a stated reason. A clone that never installed the hooks hears about a stale seal
from that job.

## After a code edit in a certified source

Run these from the repository root. Clear the certificate's `__pycache__` between steps:
each tool loads `direct_flow.py` from the tree under repair, and a stale bytecode cache
makes a repaired file look unrepaired.

```console
rm -rf tests/candidate_certificate/__pycache__
pixi run python tests/candidate_certificate/check_seals.py --fix
rm -rf tests/candidate_certificate/__pycache__
pixi run python tests/candidate_certificate/check_seals.py
```

`check_seals.py` distinguishes two outcomes by its return status.

- **1** — a seal changed: code in the named file changed. Read the diff of that file;
  `--fix` renews both seal files.
- **2** — the verifier reports an error that is not a seal: a statement or declaration
  check failed. A reseal cannot repair it. Either the edit changes what the check
  proves, or the check's reviewed shape or declaration needs a reviewed edit in
  `direct_flow.py` in the same commit. Never widen a check to make a changed route
  green; if a failure is not explicable in one sentence, it is a regression until shown
  otherwise.

**The regime finder's authority pins are byte pins.** `check_seals.py` also checks the
digests the regime finder pins in `src/_lcm_regime_finder/current_api_contract.py`
beside each native class it trusts: the SHA-256 of the class's source text and of its
whole file, with line endings normalised. At run time `inspect_authority` computes the
same two digests from `inspect.getsource` and the file bytes and trusts the class only
when both match, so these pins follow the bytes: a comment or docstring edit anywhere in
such a file makes the hook fail until `check_seals.py --fix` renews the file digest. A
change to the class source itself is refused for a hand review of its native contract.

Every table these tools read out of a source by AST (the regime finder's `_AUTHORITIES`,
`_SOURCE_SEALS`, a family's constants and helpers, the certificate's generated matrices)
is read from its one binding. A second binding in any form, an annotated, augmented,
conditional or nested one, an import, a `def`, or a `global` write inside a function is
refused with an error naming the form, as is an empty or missing table. `--fix` replaces
a stale authority file digest only where the table reads it; a digest that also stands
elsewhere in the file (for `src/_lcm/output_roles.py`, in `_NATIVE_CALL_SOURCES`) is
refused for a hand repin.

## Fault-injection cases and the self-test

`verify.py --self-test` runs every population of `direct_flow._MUTATION_POPULATIONS`:
deliberate defects written into a copy of the certified sources, each with the code seal
of its file renewed, so that only a statement or declaration check can reject it. A case
passes when the clean tree verifies, the changed tree does not, no error is a seal
error, and the error the case is named for is among the errors; another check firing is
not enough. Each case declares that error: the overload families derive it from the case
name, and every other case lists it in `direct_flow._CASE_DIAGNOSTICS`. A case only a
seal would reject is not kept: it says nothing about the analysis. Populations carry no
pinned count or name digest; a deleted case is a reviewed deletion in `direct_flow.py`.
`tests/test_direct_flow_mutation_runner.py` shows on one case each that the runner
rejects a defect a check reads and turns red on an edit no check reads.

`tests/candidate_certificate/controls/` holds five standalone controls (`mt5`–`mt9`)
covering the source set binding, multi-feasible simulate, policy anchor binding, rank
neighbourhood and direct-flow route.

## Where certificates run in CI

`.github/workflows/cpu.yml` gives the certificate work three homes.

- **`tests-source-contract`** runs
  `tests/test_simulation_candidate_program_certificate.py` and
  `tests/test_direct_flow_mutation_runner.py` on one fp64 Linux lane only. They are
  source-only campaigns: they parse and hash, they run no model, and so they carry no
  platform signal worth paying for four times. For the same reason the campaign runs on
  a pull request only when it changes a certified source, anything under
  `tests/candidate_certificate/`, a test file the lane runs, `pixi.lock`, `cpu.yml` or
  the gate `tests/ci/certificate_campaign_gate.py`; the gate reads the certified sources
  from `sources.json`, so a newly sealed file is covered without a workflow edit. On
  other pull requests the job succeeds without installing anything. Pushes to `main`, a
  weekly schedule (which starts this job alone) and manual runs always run it.
- **`tests-certified`** runs the slow certified numerical batteries, including
  `tests/solution/test_nbegm_multi_discrete_agreement.py`.
- Every general lane keeps `tests/test_source_certificate_portability.py`, whose four
  controls are what makes "the exhaustive population runs on one lane" safe: they prove
  on each platform that the certificate's file reading and hashing are
  checkout-independent, so a one-lane exhaustive run generalizes.

`tests/ci/test_ci_workloads_manifest.py` asserts that the two source-only modules are
selected by the source-contract lane and by nothing else.

## The CI workload manifest

`tests/ci/ci-workloads.json` records every pytest invocation `cpu.yml` makes — lane, OS,
precision, worker count, isolation kind, selection expression, JUnit filename — together
with the test files each invocation selects. `tests/ci/ci_workloads.py` reads it back;
nothing reads it to decide what to run at CI time, so it is a *contract*, checked
against the workflow rather than driving it.

Facts worth knowing before you touch it:

- **`frozen_head`** names the commit the per-file weights were measured at, not the
  commit the manifest was last edited at. It moves when the weights are re-measured and
  at no other time; registering a new test file leaves it alone.
- **Weights are per leg.** `leg_weights` holds one OS/precision combination each
  (`fp64-linux`, `fp64-macos`, `fp64-windows`, `fp32-linux`, `fp64-solution`,
  `fp32-solution`). The cross-leg totals in `file_weights` sum four general legs, so
  dividing them by the leg count would over-provision the cheap platform and
  under-provision the expensive one.
- **A file with no measurement is never weighted zero.** It is listed in
  `unweighted_files`, which is a visible gap rather than a free pass. For placement
  only, the sharder treats it as costing the leg's median measured weight, so files
  added since the last measurement spread over the shards instead of all landing in the
  lightest one. That stand-in lasts one CI run; see
  [Shard weights come from CI](#shard-weights-come-from-ci).
- **Shards are derived, not hand-assigned.** `tests/ci/shard_test_files.py` partitions
  the recorded `general_shard_universe` by decreasing per-leg weight into the currently
  lightest bin — a longest-processing-time partition whose result depends only on its
  inputs. Under `--dist loadfile` a whole file is one indivisible atom, so the largest
  file is a lower bound on its bin no matter how many bins there are.
- **Guardrail budgets** (`tests/ci/test_ci_workloads_guardrails.py`): 30 minutes of
  payload and 40 minutes total per job, and 30 seconds for an ordinary `notslow` test.
  These are operating budgets, enforced only against files that have an observed weight.

### Registering a new test file

Adding a file under `tests/` without recording it here fails
`test_every_test_file_is_in_the_manifest_or_explicitly_excluded` in CI and nowhere
earlier — the file is selected by no invocation, so it runs on no lane and still looks
green.

```console
pixi run -e tests-cpu python -m tests.ci.generate_ci_workloads
pixi run -e tests-cpu python -m tests.ci.generate_ci_workloads --check
```

The first call registers every unaccounted test file in `general_shard_universe` and
`unweighted_files` and re-derives the `files` list of every general shard. The second
exits non-zero whenever the committed manifest differs from regeneration, or lists a
file under a `cpu.yml` step that does not pass it to pytest, which is how you check a
manifest you did not just write. Both leave `frozen_head`, the observed weights, the
exclusion list, the shard counts and every non-general lane untouched.

A new `cpu.yml` invocation is a different change and stays a reviewed hand edit, checked
by `tests/ci/test_cpu_workflow_contract.py`.

### Shard weights come from CI

Per-leg weights are measured by CI and by nothing else. Two pieces of
`tests/ci/workload_weights.py` keep them current:

- **The `workload-weights` CI job** fails while any file a general or solution leg
  shards over has no measured weight on that leg, and names the files. The shards still
  run, at median placement, so the same run measures them.
- **The `ci-workload-weights` pre-commit hook** fills in only the weights the gate names
  as missing, and leaves every existing weight as it is. Each missing file takes its
  JUnit testcase seconds from the latest completed CPU run of the branch's open pull
  request that measured it. A run's leg counts when it has a report for every shard of
  the layout that run ran under, whatever the current shard count. A file the run's
  manifest gave to the leg that recorded no testcase there is measured at 0 seconds; a
  file the run did not contain stays missing. Each filled weight names its run under the
  leg's `filled_from`, and the hook re-derives the shards and stages
  `tests/ci/ci-workloads.json`. With nothing missing it calls neither `gh` nor the
  network. Reports it does download are cached per run under `.cache/ci-junit/`.
- **Re-measuring a whole leg** is a deliberate manual step, below.

Measured weights are kept as they are, so they do not follow changes in a file's cost on
their own. Whenever the worst CPU job gets close to the 2400-second job budget,
re-measure every leg by hand from one completed CPU run that has all of its shard
reports. The source-only certificate campaign is exempt from that budget. For run
39943209105 and the `fp64-solution` leg:

```console
JUNIT_DIR=$(mktemp -d)
gh run download 39943209105 -p 'junit-cpu-fp64-solution-*' -D "$JUNIT_DIR"
pixi run -e tests-cpu python -m tests.ci.generate_ci_workloads \
  --refresh-leg fp64-solution \
  --junit "$JUNIT_DIR/junit-cpu-fp64-solution-*/*.xml" \
  --junit-source "run 39943209105 attempt 1 (head e497b0f9c); artifacts junit-cpu-fp64-solution-*, one per shard; per file the summed JUnit testcase seconds of that run"
```

Repeat it for each leg with that leg's artifacts (`junit-cpu-fp64-Linux-general-*`,
`junit-cpu-fp64-macOS-general-*`, `junit-cpu-fp64-Windows-general-*`,
`junit-cpu-fp32-general-*`, `junit-cpu-fp32-solution-*`). The re-measurement drops a
file that recorded no testcase on the leg; the hook on the commit that stages it puts
that file back at 0 seconds, provided the run is among the pull request's latest
completed runs.

A new test file therefore fails the gate once, on its first CI run, and the next commit
picks up its weight. That is intended. With no open pull request, no completed run, or
`gh` unavailable or offline, the hook leaves the file unchanged, prints why, and never
blocks the commit. To refresh by hand, run
`pixi run -e tests-cpu python -m tests.ci.workload_weights refresh`.

## Pinned test files, and how to move one

Several test files are pinned **by path and by classname** outside the file itself.
Moving or renaming one silently breaks things that stay green:

| Pin site                                                            | What it pins                                                                                                                                                                             |
| ------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cpu.yml`, `--deselect=` lines in the `tests` and `tests-fp32` jobs | Three timing-witness node IDs in `tests/simulation/test_compile_requests.py` and `tests/simulation/test_preflight_contract.py`, kept off the general lanes so they never run under xdist |
| `cpu.yml`, the `tests-timing` job                                   | The same three node IDs, selected positively                                                                                                                                             |
| `cpu.yml`, the `tests-source-contract` job                          | `tests/test_simulation_candidate_program_certificate.py` and `tests/test_direct_flow_mutation_runner.py` by path                                                                         |
| `cpu.yml`, the `tests-certified` job                                | `tests/solution/test_nbegm_multi_discrete_agreement.py` by path                                                                                                                          |
| `cpu.yml`, the topology jobs                                        | Every four-device and eight-device witness, each invocation naming one file by path                                                                                                      |
| `tests/ci/check_simulation_timing_report.py` (`EXPECTED_CASES`)     | Two module *classnames* × three functions × two witnesses = six expected rows                                                                                                            |
| `tests/ci/test_simulation_timing_report.py`                         | The same classnames, in fixtures and in mutation cases                                                                                                                                   |
| `tests/ci/test_timing_population.py`                                | The same two sibling modules                                                                                                                                                             |
| `tests/ci/ci-workloads.json`                                        | The file paths, the deselected node IDs, `file_weights`, and `per_test_ceiling_backlog`                                                                                                  |
| `tests/candidate_certificate/generate_sources.py`                   | `tests/test_grid_search_candidate_certificate.py`, the certificate the inventory is derived from                                                                                         |
| `tests/candidate_certificate/check_seals.py`, `verify.py`           | `tests/candidate_certificate/direct_flow.py`                                                                                                                                             |
| `.pre-commit-config.yaml`                                           | The `candidate-certificate-seals` `files:` regex, and the `name-tests-test` exclusion regex naming `^tests/ci/`, `^tests/candidate_certificate/` and `^tests/conformance_solver/`        |

To move a pinned test file:

1. Update the `cpu.yml` deselections and the `tests-timing` node ID list.
1. Update the classnames in `tests/ci/check_simulation_timing_report.py`,
   `tests/ci/test_simulation_timing_report.py` and `tests/ci/test_timing_population.py`.
1. Regenerate `tests/ci/ci-workloads.json` and hand-edit any node ID that names the old
   path.
1. Check the `.pre-commit-config.yaml` regexes.
1. Run the whole of `tests/ci/` — several contract tests pin workflow properties, so
   running a single file proves nothing.

A deselection that no longer matches anything does not fail. It silently stops
deselecting, and the timing witness then runs under xdist on the general lanes, where
its measurement is meaningless.

## The timing-witness lane

`tests-timing` runs the three timing witnesses in a lane of their own, serially, on
Linux fp64, Linux fp32 and Windows fp64. macOS is deliberately absent: its hosted
runners never satisfy the steadiness precondition, and since a declined row counts as a
failure the lane could only ever be red. Each witness compares a host-time ratio between
`off` output with `runtime_checks=False` and `progress` output with
`runtime_checks=True`. This measures the checked progress path overhead and carries that
meaning only when the machine served both legs comparably.

When it did not, the row **declines to measure**: it skips with a reason prefixed
`TIMING_UNSTABLE_HOST` (`tests/ci/simulation_timings.py`), and
`check_simulation_timing_report.py` reads that as a measurement not taken. Outside this
lane, a witness that runs as an xdist worker and finds no steady host emits the same
message as a warning and passes without reading the bar; a steady host above the bar
fails everywhere. Any *other* skip is refused exactly as a failure is, because it means
the bar did not run and nothing said why. The steadiness ceiling is a relative
interquartile range of 0.15 on the control leg.

The checker also verifies the complete six-row population, not just the verdicts: a lane
that produced four rows and no failures has not passed.

## Test policy and markers

`pixi run test` is the policy launcher (`tests/ci/policy_launcher.py`); see
[Continuous integration](continuous_integration.md) for the policy tiers, the hardware
profiles, and the four markers a test uses to declare its contract.

## Coverage

Every lane that runs under coverage uploads a `coverage-*` artifact. A single `coverage`
job downloads all of them, runs `tests/ci/check_coverage_manifest.py` against the
manifest's `coverage_contributors` list — 16 lanes — and uploads one combined report
under the `cpu-python` flag.

The checker is the gate, not Codecov: `codecov.yml` sets `after_n_builds: 1`, so Codecov
publishes as soon as the single upload arrives. What guarantees completeness is that the
combine step refuses to proceed unless every recorded lane delivered a non-empty report,
and refuses an *unexpected* artifact too — an extra lane means somebody added coverage
without anyone deciding whether it belongs in the published number.

Adding or removing a coverage-producing lane therefore means editing
`coverage_contributors` in the manifest in the same change.
