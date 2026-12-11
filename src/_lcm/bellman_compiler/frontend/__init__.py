"""The front end: lower a pylcm regime to the factor graph.

- `context`: what the front end reads of a model (`ModelContext`, `TargetContext`);
- `support`: which regimes it lowers (`unsupported` names the first construct the IR
  cannot represent);
- `binding`: a regime's functions bound to the model's parameters and DAG;
- `functions`: the factors' functions, callables of the grid variables;
- `lower`: the lowering itself, regime to `BellmanIR`.
"""
