"""Precautionary savings model builder for the stand-alone harnesses.

The model is too small to benchmark (a warm solve takes 0.1 s), so the module
declares no ASV benchmark. `grid_search_pair` and `perf_loop` build their
workloads with `_make_model`.
"""

from . import _gpu_mem


def _make_model(
    *,
    wealth_grid_type="lin",
    wealth_n_points=10,
    consumption_n_points=10,
    factored=False,
):
    """Build the model and its params; `factored` solves with `FactoredGridSearch`."""
    from lcm_examples import precautionary_savings

    # Historical revisions the paired harness builds have only `get_model`.
    create_model = getattr(precautionary_savings, "create_model", None)
    options = {
        **_gpu_mem.default_budget_execution_kwargs(),
        **_gpu_mem.contracted_grid_search_kwargs(create_model),
        **(_gpu_mem.factored_solver_kwargs(create_model) if factored else {}),
    }
    build = (
        create_model
        if create_model is not None and options
        else precautionary_savings.get_model
    )
    model = build(
        n_periods=5,
        shock_type="rouwenhorst",
        wealth_grid_type=wealth_grid_type,
        wealth_n_points=wealth_n_points,
        consumption_n_points=consumption_n_points,
        **options,
    )
    params = precautionary_savings.get_params(
        shock_type="rouwenhorst",
        sigma=0.2,
        rho=0.9,
    )
    return model, params
