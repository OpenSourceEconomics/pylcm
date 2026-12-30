## Development Notes

### JAX Integration

- All numerical computations use JAX arrays
- GPU support available via jax[cuda12] / jax[cuda13] (Linux). macOS runs on CPU: there
  is no `metal` pixi environment, so Apple-Silicon GPU acceleration is not installable
  from this project
- Functions are JIT-compiled during Model initialization for performance
- `frozendict` is a JAX pytree; JAX flattens it in sorted key order, like a `dict`
- A mapping carries names and no order. Wherever positions are needed (a stacked
  axis, a splatted call, a tuple handed to a compiled program), take them from an
  explicit tuple of names the owning object holds, with `values_in_order` and
  `key_by_names` from `_lcm.utils.containers`. The `mapping-order` hook
  (`tests/ci/mapping_order.py`) reports a mapping view feeding a splat, `tuple`,
  `list`, an array constructor or `enumerate` under `src/`; a deliberate one
  carries `# noqa: MORxxx - <reason>`. The same check covers direct iteration
  and comprehensions over mappings and their views throughout the source tree.
  In `src/_lcm` and `src/lcm` it also reports a `for` loop over a mapping that
  appends or yields, and a mapping unpacked into a tuple or list display
  (`(*names, *m)`): walk a declared tuple of names (`regime_names_by_id`, a
  `state_names` field, ascending periods) and index the mapping, or, where only
  a message or the first error depends on the order, walk `sorted(m)` or
  `in_message_order(m)`. A loop over a mapping that raises or returns an element
  is reported in the files the hook's `--pick-files` lists; add a file there
  once it is clean. `Model` keeps its regimes in the order of the regime ids,
  but engine code still takes positions from the ids, not from that mapping.
- A set has no order at all, and the iteration order of a set of names changes
  with the interpreter's hash seed, so it differs between two processes. Never
  turn a set into a `tuple` or `list`, a joined or formatted string, or the
  order of a loop that appends, yields, raises or returns; take the order from
  a declared tuple of names
  (`tuple(name for name in declared if name in a_set)`), from a signature
  (`inspect.signature(func).parameters`), or sort at an I/O boundary such as an
  error message. A single element is taken by unpacking (`(only,) = a_set`),
  not by `next(iter(a_set))`. The same hook reports these as `MOR006`; it knows
  a set from its annotation, its construction, and the attributes and functions
  every declaration under `src` types as a set. A set that only fills a
  mapping (a dict comprehension, or a loop that assigns by key) is not reported,
  because readers take values from a mapping by name; do not compute traced
  values in such a comprehension inside a traced function, where the set order
  would become the order of the operations. Wherever a user can see the mapping
  (a result, the graph, the fixed parameters), fill it in a declared order all
  the same. The files the hook still skips are listed at the hook in
  `.pre-commit-config.yaml`.
- Inside the engine (`src/_lcm`) an annotation names the concrete
  `frozendict[K, V]`; `Mapping` and `MutableMapping` stay in the public package
  `src/lcm`. The `engine-mapping-annotations` hook
  (`tests/ci/engine_mapping_annotations.py`) rejects abstract mapping annotations
  including casts and type aliases. Use the ABC for runtime checks and base
  classes only. No `# noqa` suppresses the check. Its one exemption is the runtime
  definition of `CheckedFrozenDict` in `src/_lcm/typing.py`, recognised by where it
  stands (the `else:` branch of its `if TYPE_CHECKING:`, with its imports bound once),
  not by its text: a copy anywhere else is counted.

### Immutability

- Internal data structures use `frozendict` instead of `dict` for immutability
- Public annotations (`src/lcm`) use `Mapping` for read-only dict-like interfaces;
  engine annotations name `frozendict` (see the check above)
- User-provided dicts in `Regime` are automatically wrapped in `frozendict`

#### Accepted exceptions to "no state changes after construction"

Inside `src/_lcm` and `src/lcm` no object changes after construction: a value changes
by being returned anew. `Model` is the object a user holds and the engine reads; it is
complete when its constructor returns. A value computed from an object's own fields is
computed in its constructor, never in a `functools.cached_property`. The shared
`immutability` hook (`.ai-instructions/hooks/immutability.py`) reports changes to an
object after construction (`IMM007` to `IMM009`). A private method that only
constructors of its class call counts as construction. The hook does not see `cached_property` or
`ContextVar.set`, which stay a matter for review. Each accepted change carries a
`# noqa: IMMxxx - <reason>` on its line that names the exception. `SharedCache` in
`src/lcm/_solver_api/shared_cache.py` replaces a frozen snapshot of its entries under a
lock. A `SharedCache` whose entries must not outlive an owner keys
them by a `weakref.ref` to the owner and drops the entries whose reference has died at
each entry point; a dead reference equals only itself, so a new owner at a reused
address never reads them (`src/_lcm/simulation/chunk_profile_cache.py`).

- **`PendingSolveWork`** (`src/_lcm/execution/pending_work.py`). Reason: within one
  kernel call a core must wait for device work that earlier cores of the same call
  started. The kernel decides the order of its cores and the loop does not run in
  between, so only an object shared by the engine's core wrappers can carry that
  without changing the solver contract. Safe because, each pinned by a test in
  `tests/execution/test_pending_solve_work.py`:
  - the solve loop makes one per budgeted solve and never reuses it; an unbudgeted
    solve makes none;
  - only the loop and `PlannedCore` hold it, under the private field `_pending_work`;
    no public name reaches it from any argument a solver kernel receives;
  - it refuses a call from any thread but the one that created it;
  - the solve closes it in a `finally`, so a kernel error leaves no record behind.

  The policy-query kernel makes its own owner for one kernel call and closes it in a
  `finally`. Python hides nothing: a solver author who reads private attributes, or
  walks `gc.get_referents`, still reaches the owner.
- **`CanonicalGenerationCache._live`** (`src/_lcm/solution/generation.py`). A
  `weakref.WeakValueDictionary` that keeps custody of an evicted generation exactly as
  long as a result still holds it, so memory accounting (`roots()`) still sees its
  buffers. Safe because one `Model` owns the cache, every read and write happens under
  the cache's `RLock`, `roots()` hands out a tuple snapshot rather than the mapping, and
  an entry disappears with the last strong reference to its generation. A test pins that
  `roots()` includes a published generation's buffers; the lock and the weak release are
  not pinned by a test.
- **`_REPLICAS`** (`src/_lcm/simulation/memory.py`). A module-level dict of replicas of
  single-device operands on the agent mesh, keyed by source buffer. Reason: on GPU every
  copy of a buffer to other devices leaves a usage event on the source that is freed
  only with the source (jax-ml/jax#42433), so copying a long-lived operand on every
  call grows host memory without bound. Safe because a weakref callback drops an entry
  with its source, a hit is served only while the source is still the same object and
  the replica is not deleted, and the cache never keeps the source alive. Tests in
  `tests/simulation/test_eager_operation_placement.py` pin that repeated operations
  read the same replica and that the replica does not keep its operand alive. It has no
  lock; that it is only used from one thread is not pinned by a test. It goes when the
  JAX issue is fixed or the model places its long-lived operands once.

### Type System

- Extensive use of typing with custom types: user-facing aliases in `src/lcm/typing.py`,
  engine-side aliases and protocols in `src/_lcm/typing.py`
- Type checking with ty (`prek run ty --all-files`)
- Use `# ty: ignore[error-code]` for type suppression, never `# type: ignore`
- JAX typing integration via jaxtyping

#### Validated configuration records

Two runtime checkers have separate jobs:

- **beartype** checks the annotations of every function and method in `lcm` and
  `_lcm` through the package claw, and maps violations on selected user-facing
  constructors (`Model`, `Regime`, grids, `DCEGM`) to project exceptions. Its default
  strategy checks one sampled entry of each container per call, so it is not an
  exhaustive container check. The two claws differ in one respect: `lcm` keeps the
  PEP 484 numeric tower, so a public `float` parameter admits an `int`, while `_lcm`
  turns it off, so an internal `float` parameter refuses an `int`. Normalize at the
  public boundary (a Pydantic `CONFIG_FLOAT` field, or an explicit `float(...)` where
  a public function hands a value inward) and annotate internal code with the one
  type it actually receives.
- **Pydantic** owns the constructors of plain-data configuration records: the envelope
  configurations (`SegmentEnvelope`, `ExactEnvelope`, `FUESEnvelope`, `RFCEnvelope`),
  `AdaptiveOuterMesh`, `UniformObservedFixedCost`, `WidthSearchPolicy` and
  `ExecutionConfig`. They are Pydantic dataclasses in strict mode, defined in place, so
  their names, modules, fields and fingerprints are those of ordinary frozen
  dataclasses. `DCEGM` keeps its
  own constructor and validates its two scalar settings through module-level
  `TypeAdapter`s, because role binding subclasses it dynamically.

The shared pieces live in `_lcm/input_validation.py`:

- `CONFIG_FLOAT` admits a builtin `int` or `float` and stores a Python `float`;
  booleans, strings, NumPy scalars, `Decimal`, `Fraction` and other `__float__`
  objects are refused. `EXACT_INT` admits a builtin `int` only. `FINITE` refuses NaN
  and infinities; leave it off where infinity is a meaningful bound.
- `STRICT_CONFIG` validates defaults like supplied values and refuses unknown fields.
- `translate_validation_errors(error_type)` sits outermost on the record. A call with
  positional, missing or unexpected arguments raises `TypeError`; invalid field data
  raises `error_type` naming the class, each failing path and the requirement, chained
  to the `ValidationError`. Regime-level records use `RegimeInitializationError`,
  execution records `ValueError`.

Every entry of a mapping or tuple field is validated. A record then copies its mappings
into read-only `frozendict`s in `__post_init__`, so the caller's later mutation
cannot reach it, and checks relations between fields there by raising `ValueError`.
A grid, policy or other configured object is held with `InstanceOf[...]`: it keeps its
identity and is never rebuilt from a dictionary.

Keep these out of Pydantic:

- Process-law values. They follow the `CONFIG_FLOAT` rule — an `int` or `float` is
  stored as a Python `float`, a Boolean is refused — but in the process classes' own
  `__post_init__`, since the processes are frozen dataclasses rather than Pydantic
  records.
- Grid constructors, `Model`, `Regime` and runtime parameter processing, which
  normalize into canonical JAX storage or depend on the whole model.
- Anything traced, vmapped or differentiated.

Relations that need the model — whether a named axis, state or regime exists, device
visibility, feasible budgets — stay in model construction and execution planning.

#### Domain string aliases

The following PEP 695 aliases (`type X = str`) live in `src/lcm/typing.py` (re-exported
from `src/_lcm/typing.py`, so `from _lcm.typing import RegimeName` keeps working) and
exist purely to make signatures self-documenting. They are runtime-equivalent to `str`;
ty erases them, so misuse never crashes — it just hides intent. Prefer the alias over
bare `str` whenever a string slot has a fixed semantic role.

| Alias                    | Use for                                                                                                                                                 |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `RegimeName`             | Names of regimes — keys of `regimes`, `internal_regimes`, `regime_names_to_ids`, `state_action_spaces`, `period_to_regime_to_V_arr`, `regime_to_V_arr`. |
| `StateName`              | Names of states — entries of `state_names`, keys of `regime.states`, `states_per_regime` values.                                                        |
| `ActionName`             | Names of actions — entries of `action_names`, keys of `regime.actions`.                                                                                 |
| `StateOrActionName`      | Mixed flat keys covering both states and actions — `flat_grids`, `all_grids[regime]` values, `state_and_discrete_action_names`.                         |
| `ProcessName`            | Subset of `StateName` for stochastic processes — keys of `_ContinuousStochasticProcess`-typed mappings, process-transition helpers.                     |
| `FunctionName`           | User-supplied function names — `"utility"`, helpers; keys of `Regime.functions`, `derived_categoricals`.                                                |
| `TransitionFunctionName` | Names of transition callables — `next_<state>`, `weight_next_<state>`; keys of `state_transitions` and per-target dicts.                                |
| `ParameterName`          | One parameter of a user function on its own — `risk_aversion`; a function signature's parameter, not the flat params key.                          |
| `ReferenceName`          | Any name a user function's argument can reference — a state, action, function, parameter or margin role; argument names of DAG functions.        |
| `QualifiedName`          | (`_lcm.typing`) A `__`-joined path through the params or function namespace — `utility__risk_aversion`; keys of flat params.                      |

When a string slot covers more than one of the categories above, prefer a union (e.g.
`dict[RegimeName | TransitionFunctionName, ...]`) over bare `str`. Plain `str` is the
right type only when the keys really are heterogeneous and don't map onto any of the
aliases — DataFrame column labels, free-form param-template leaf strings, and similar.
Use `NewType` only when an opaque ID is required; the project has not needed that so
far.

The `lcm-annotations` hook reports a bare `str` on a regime, state, action, function,
qualified or parameter name (`LCM001`) and generics without type arguments; the
`precise-annotations` hook reports `object`, `Any` and aliases outside `type`
statements; see
[style.md](style.md), "Precise Annotations".

### Code Standards

- Ruff for linting and formatting (configured in pyproject.toml)
- Google-style docstrings
- All functions require type annotations
- Pre-commit hooks ensure code quality
- Never use `from __future__ import annotations` — this project requires Python 3.15+

### Keyword-Only Arguments

**A function takes its arguments keyword-only as soon as there are two.** This binds
everywhere — engine internals and model functions alike. Readability is not something
only the public surface earns, and a call reading `f(a, b)` says nothing about which
value is which.

```text
# Good
def compute_regret(*, published: FloatND, reference: FloatND) -> FloatND: ...


# Bad — the call site cannot say which is which
def compute_regret(published: FloatND, reference: FloatND) -> FloatND: ...
```

There are exactly three exemptions:

1. **A callback whose caller is a library that passes positionally** — `lax.scan` bodies
   `(carry, x)`, `custom_jvp` rules `(primals, tangents)`, pytree
   `unflatten(aux, children)`. Not a judgement call: Python raises otherwise. `dags` is
   *not* in this class — it binds by parameter name and accepts keyword-only functions,
   so a model function complies like anything else. Put a marker immediately above the
   callback (above its decorators, if any), naming the positional library caller:

   ```python
   # keyword-only-exempt: library-callback=jax.lax.scan
   def scan_body(carry: Carry, item: Item) -> tuple[Carry, Output]: ...
   ```

1. **A module that implements an arithmetic and nothing else** — operator surrogates
   keep the spelling their operation is known by (`two_sum(a, b)`,
   `dd_add(left, right)`). State it once in the module docstring; such a module may
   contain *only* operators, so the exemption stays auditable rather than sprinkled per
   function. The declaration is `Keyword-only exemption: arithmetic-only module.`

1. **A public loader with one natural primary resource argument** — keep that resource
   positional while making every option keyword-only. A public loader is a module-level
   function of a public module of `src/lcm` that reads the resource its one positional
   argument names and returns what it holds; the reviewed list is
   `PRIMARY_ARGUMENT_LOADERS` in `tests/ci/keyword_only_convention.py` (today
   `lcm.persistence.load_snapshot`). Mark the function with the exact primary parameter
   so the exception remains auditable; a marker on anything else (an internal
   validator, a test double, a public function that loads nothing) is `KWO005`:

   ```text
   # keyword-only-exempt: primary-argument=path
   def load_snapshot(path: Path, *, exclude: Sequence[str] = ()) -> Snapshot: ...
   ```

### Module Layout

Write "deep" modules: important public function(s) at the top, private helpers below.
Readers should see the API first without scrolling past implementation details.

Never add decorative section-separator comments like:

```python
# ---------------------------------------------------------------------------
# Section name
# ---------------------------------------------------------------------------
```

Code structure should be self-evident from function names and ordering.

### Naming and Docstring Conventions

- **Noun vs verb for phase vocabulary — "the name tells you what you get."** Use the
  noun (`solution`, `simulation`) when the name yields a *thing* — an artifact or bundle
  of phase artifacts: `regime.solution`, `SolutionPhase`, `SimulationResult`,
  `PhasedRegimeSpec.solution`. Use the verb (`solve`, `simulate`) when the name denotes
  the *act* or selects a variant to be used when acting: `model.solve()`,
  `Phased(solve=f, simulate=g)`, `phase: Literal["solve", "simulate"]`, and all
  attributive compounds in identifiers and prose (`solve_transitions`, "the solve-phase
  consumer", "the solve grid"). Litmus: you get a bag → noun; you get behavior or name
  the act → verb.
- **No unnecessary parameter aliases.** When a function has a single (or very few) call
  site(s), the parameter name should match the variable name being passed. Don't shorten
  parameter names just for brevity — e.g., use
  `regime_transition_probs=regime_transition_probs` not `probs=regime_transition_probs`.
- **Docstrings must match type annotations.** Use the type name from the annotation:
  - `Mapping[...]` → "Mapping of ..." in docstrings
  - `frozendict[...]` → "Immutable mapping of ..." in docstrings
  - `tuple[...]` → "Tuple of ..." in docstrings
  - `list[...]` → "List of ..." in docstrings
  - Never write "Dict" when the annotation is `Mapping` or `frozendict`
- **Consistent naming across a file.** When multiple functions in the same file use the
  same concept (e.g., `arg_names`), use the same parameter name everywhere — don't
  introduce synonyms like `parameters`.
- **Helper function names follow `{verb}_{qualifier}_noun` patterns.** E.g.,
  `get_irreg_coordinate`, `find_irreg_coordinate`, `get_linspace_coordinate` — not
  `get_coordinate_irreg`.
- **Pick the single narrowest jaxtyping alias — never scalar/array `@overload` pairs,
  never `ScalarX | XND` unions.** ty erases jaxtyping shape annotations: `ScalarFloat`,
  `Float1D`, and `FloatND` all reveal as `Array`, so scalar/array `@overload` pairs and
  `ScalarFloat | FloatND`-style unions add zero static precision — they are pure noise.
  At runtime, beartype treats a 0-d float array as satisfying both `ScalarFloat` and
  `FloatND`, so `ScalarFloat ⊆ FloatND` and the union is redundant. Annotate each slot
  with the one alias that matches its genuine rank: `ScalarFloat`/`ScalarInt` for
  fixed-0-d, `Float1D`/`Int1D` for fixed-1-d, `FloatND`/`IntND` for genuinely rank-
  polymorphic. Never use a bare `Array` annotation — always reach for the narrowest
  `lcm.typing` alias.
- **`func` for callable abbreviations** — use `func`, `func_name`, `func_params` (never
  `fn`). Full word `function(s)` in dataclass field names and public method names.
- **Singular `state_names` / `action_names`** — not `states_names` / `actions_names`.
- **`arg_names`** — not `argument_names`.
- **Imperative mood for docstring summary lines.** Write "Return the value" not "Returns
  the value". The summary line uses bare imperative: "Create", "Get", "Compute",
  "Convert", etc.
- **Inline field docstrings (PEP 257) for dataclass attributes.** Place a `"""..."""` on
  the line after each field instead of listing fields in an `Attributes:` section in the
  class docstring.
- **MyST syntax in docstrings, not reStructuredText.** Use `` `code` `` (single
  backticks) for inline code, `$...$` for inline math, ```` ```{math} ```` fences for
  display math, and `[text](url)` for links. Never use rST-style ``` `` code `` ```,
  `:math:`, `:func:`, or `` `link <url>`_ ``.

### Plotting

- Always use **plotly** for visualizations, never matplotlib. Use `plotly.graph_objects`
  and `plotly.subplots.make_subplots`.

### Notebooks

Explanation notebooks live in `docs/explanations/*.ipynb`. After editing one, verify:

- Each cell's `source` is a JSON array of lines (one array element per line), never a
  single multi-line string — a one-string `source` produces an unreadable diff.
- Outputs and execution counts are stripped. `nbstripout` is a pre-commit hook, not a
  pixi task, so strip a file with `prek run nbstripout --files <file>`.
- Markdown and code use literal UTF-8 characters (`—`, `→`, `μ`), never `\u`-style
  escape sequences.

### Key Dependencies

- **jax**: Numerical computation
- **jaxtyping**: Array type annotations
- **pandas**: DataFrame output
- **dags**: Function composition and nested namespace flattening
- **plotly**: Plotting and visualization
