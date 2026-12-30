---
title: Upper envelopes
---

# Upper envelopes

`DCEGM` produces competing value branches and needs an upper-envelope configuration.
Pass a typed configuration through `DCEGM(envelope=...)`:

```python
from lcm.solvers import DCEGM, LTMEnvelope

solver = DCEGM(savings_grid=..., envelope=LTMEnvelope())
```

| Configuration               | Contract                                                                                        | Main controls                     |
| --------------------------- | ----------------------------------------------------------------------------------------------- | --------------------------------- |
| `SegmentEnvelope` (default) | Maximum of the lines between candidates, compared in the working precision                      | `max_runs`                        |
| `ExactEnvelope`             | The same construction with exact comparisons, using pylcm's packaged native exact-affine kernel | `max_runs`                        |
| `FUESEnvelope`              | Fast upper-envelope scan approximation                                                          | `jump_thresh`, `n_points_to_scan` |
| `RFCEnvelope`               | Roof-cutting approximation                                                                      | `jump_thresh`, `search_radius`    |
| `LTMEnvelope`               | Query-side line/segment evaluation                                                              | none                              |

These five typed objects are the supported strategies. `EnvelopeConfig` is their union;
string selectors are invalid.

pylcm no longer ships an MSS (HARK-style multi-segment scan) envelope: a timing study
found it dominated by the envelope that `ExactEnvelope` builds.

(api-segment-envelope)=

## Segment envelope, the default

`SegmentEnvelope` joins neighbouring candidates by straight lines and takes the highest
line at every resource level. It also finds a choice that is best only between two
candidates. Where one choice takes over from another, the row holds both policies.

The lines are compared by their values in the working precision (32 or 64 bit). If two
lines are equal up to rounding, either can be taken. The value at that point then
changes by rounding only, but the policy can be the other candidate's. The policy sets
the slope used to interpolate values between grid points, so these can change within the
interpolation error of the grid. At an exact tie at the left end of a cell, the line
that is higher at the right end is taken, and the first candidate if that is a tie too.

A row becomes NaN, and the solve reports it, if a line has no finite value or if more
than `max_runs` runs of candidates cover one cell. `SegmentEnvelope` needs no compiled
kernel.

`ExactEnvelope` builds the same envelope but compares the lines exactly. Select it if
you need the exact owner of a tie, or if candidate values are near the limits of the
number format: `SegmentEnvelope` gives a NaN row if the difference between two candidate
values overflows, and can lose numbers below the smallest normal number (about 1e-38 in
32 bit). `ExactEnvelope` is slower on the CPU.

(api-exact-envelope-availability)=

## Exact envelope availability

The certified exact-affine read is **not differentiable**: it is a native call with no
derivative rule, so `jax.jvp` and `jax.grad` through it raise. Models reach it only with
`ExactEnvelope` or with `NBEGM(envelope_arithmetic="certified")`.

The ownership decision of `ExactEnvelope` relies on the exact-affine native payload
installed as part of pylcm. pylcm neither downloads nor discovers an unrelated shared
library at runtime.

A binary wheel contains the payload built for that wheel's platform and toolchain. A
source or editable install runs pylcm's build hook locally: it builds the CPU library
with the available C++ compiler and also builds the CUDA library when `nvcc` is
available. A CPU payload does not provide a CUDA capability, and a payload built for a
different platform, ABI, toolchain, or JAX backend is not interchangeable.

If the selected backend has no compatible loadable payload, model construction raises
rather than falling back to `SegmentEnvelope`. Reinstall pylcm in the target environment
after supplying the required compiler; source-install details and the explicit no-kernel
installation option are in
[Installation](../getting_started/installation.md#the-compiled-kernel-and-installing-without-a-c-compiler).

## Execution of `SegmentEnvelope` and `ExactEnvelope`

`max_runs` bounds supported envelope topology. The execution plan sizes the independent
node-cell loop of both envelopes through `ENVELOPE_CELL_AXIS` (`"envelope_cell"`,
exported by `lcm.solvers`). For example,
`Model(..., execution_config=ExecutionConfig(axis_widths={"envelope_cell": 3}))`
resolves three adjacent-candidate cells together. These are cells of the endogenous
resource grid, distinct from the regime's output-state `cell` axis. Width changes the
working set while preserving candidate ownership and published quantities.

FUES uses a fixed scan unroll factor of one. This compiler choice is recorded in
compilation identity and is not a field on `FUESEnvelope`. A model using only FUES has
no `envelope_cell` loop and rejects that axis name.

(api-approximate-envelope-backends)=

## Approximate backends

FUES, RFC, and LTM make different topology and execution trade-offs. FUES is
scan-shaped; LTM evaluates candidate segments at query points and is usually more
accelerator-friendly. Thresholds such as `jump_thresh` are algorithmic approximation
parameters, not generic tolerances.

Switch backends only with model-specific validation:

- compare values and discrete ownership;
- inspect crossings and borrowing corners;
- repeat at both numerical precisions;
- measure cold compile, warm execution, and peak memory;
- record the typed configuration with benchmark results.

The method background is in
[Discrete choice and upper envelopes](../explanations/iskhakov_et_al_2017.ipynb) and
[Scaling, memory, and hardware](../methods/performance_scaling.md).
