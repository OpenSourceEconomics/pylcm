"""Solve Mahler-Yum with pylcm's GridSearch once and cache the value functions."""

import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

CACHE = Path(__file__).parent / ".cache"


def gridsearch_values(model, params, name: str) -> tuple[dict, float]:
    path = CACHE / f"{name}.npz"
    if path.exists():
        data = np.load(path)
        values: dict = {}
        for key in data.files:
            if key == "seconds":
                continue
            p, r = key.split("|")
            values.setdefault(int(p), {})[r] = data[key]
        return values, float(data["seconds"])
    t0 = time.perf_counter()
    res = model.solve(params=params, log_level="off")
    seconds = time.perf_counter() - t0
    values = {
        p: {r: np.asarray(v) for r, v in res.values[p].items()} for p in res.values
    }
    CACHE.mkdir(exist_ok=True)
    np.savez(
        path,
        seconds=seconds,
        **{f"{p}|{r}": v for p, vs in values.items() for r, v in vs.items()},
    )
    return values, seconds
