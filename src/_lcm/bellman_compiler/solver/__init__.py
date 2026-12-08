"""The compiler as pylcm drives it.

- `factored_grid_search`: the public solver;
- `adapter`: its fit to pylcm's solver contract, the period kernels;
- `model_context`: what it reads of a regime at build, and what it refuses;
- `program`: one period group's program, lowered and admitted at its first trace;
- `replay`: simulation with the plan the solve recorded;
- `admission`: choosing the plan that fits the memory budget;
- `composition`: composition actions across regimes.
"""
