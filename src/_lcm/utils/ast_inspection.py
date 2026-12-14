"""AST helpers for inspecting array-subscript patterns in user functions."""

import ast
import inspect
import textwrap

from lcm.typing import ParameterName, ReferenceName, UserFunction


def time_index_names(
    *, func: UserFunction, array_param_name: ParameterName
) -> frozenset[str]:
    """Find visible age/period reads even in computed or multiple subscripts."""
    func = getattr(func, "__lcm_source__", func)
    sources = getattr(inspect.unwrap(func), "__lcm_sources__", None)
    if sources is not None:
        return frozenset().union(
            *(
                time_index_names(func=source, array_param_name=array_param_name)
                for source in sources
            )
        )
    source = _source_of(func)
    if source is None:
        return frozenset()
    return frozenset(
        node.id
        for subscript in _collect_subscripts(
            tree=ast.parse(source), param_name=array_param_name
        )
        for node in ast.walk(subscript)
        if isinstance(node, ast.Name) and node.id in {"age", "period"}
    )


def _get_func_indexing_params(
    *,
    func: UserFunction,
    array_param_name: ParameterName,
) -> tuple[str, ...]:
    """Return indexing parameter names by inspecting array subscripts.

    Inspect `array_param_name`'s subscripts in the function source for
    `param[x, y, ...]` patterns where all index elements are bare names
    that are also function parameters.

    A callable object whose own source cannot be read — a specification
    class with a `__call__`, such as a built-in Koopmans aggregator — is
    inspected through that `__call__`, where its body lives.

    A law lowered from an age schedule carries the laws it wraps, also when
    it is itself wrapped (a `StochasticTransition`); those laws are inspected
    instead, and each law reading the array must index it alike.

    A wrapper that names the function it stands in for (`__lcm_source__`) is
    inspected through that function. An index the wrapper publishes under
    another name, the code `<name>_code` published as `<name>`, is returned
    under the published name.

    Args:
        func: The function to inspect.
        array_param_name: The array parameter whose subscripts to inspect.

    Returns:
        Tuple of indexing parameter names, empty if no array subscripts are
        found (scalar function).

    Raises:
        TypeError: If the function source cannot be inspected (e.g., lambda).
        ValueError: If computed indices are used instead of bare names.

    """
    source = getattr(func, "__lcm_source__", None)
    if source is not None:
        published = inspect.signature(func).parameters
        return tuple(
            name if name in published else name.removesuffix("_code")
            for name in _get_func_indexing_params(
                func=source, array_param_name=array_param_name
            )
        )
    sources = getattr(inspect.unwrap(func), "__lcm_sources__", None)
    if sources is not None:
        return _indexing_params_of_sources(
            sources=sources, array_param_name=array_param_name
        )

    func_name = _display_name(func)

    if func_name == "<lambda>":
        msg = "Cannot inspect lambda functions. Define a named function instead."
        raise TypeError(msg)

    source = _source_of(func)
    if source is None:
        msg = (
            f"Cannot inspect source of '{func_name}'. "
            f"Define a named function instead of a lambda."
        )
        raise TypeError(msg)

    tree = ast.parse(source)
    sig = inspect.signature(func)
    param_names = frozenset(sig.parameters)

    subscripts = _collect_subscripts(tree=tree, param_name=array_param_name)
    if not subscripts:
        return ()

    if len(subscripts) > 1:
        msg = (
            f"Function '{func_name}' has multiple `{array_param_name}[...]` "
            f"subscripts. Use exactly one subscript so the indexing order "
            f"can be determined unambiguously."
        )
        raise ValueError(msg)

    names = _extract_bare_names(subscripts[0])

    if names is not None and all(n in param_names for n in names):
        return names

    if names is not None:
        non_params = [n for n in names if n not in param_names]
        msg = (
            f"Function '{func_name}' indexes `{array_param_name}` with names "
            f"{non_params} that are not function parameters. All subscript "
            f"indices must be function parameters (not aliased variables)."
        )
        raise ValueError(msg)

    if _slice_references_params(slice_node=subscripts[0], param_names=param_names):
        msg = (
            f"Function '{func_name}' uses computed indices in "
            f"`{array_param_name}[...]`. Use bare parameter names as indices. "
            f"If you need a computed index, extract it into a separate "
            f"function in the regime (e.g., "
            f"`adjusted_period(period): return period - 1`) "
            f"and use the function output as the index."
        )
        raise ValueError(msg)

    return ()


def value_indexed_arrays(
    *, func: UserFunction, names: frozenset[str]
) -> tuple[tuple[str, str], ...]:
    """Return each `(array, name)` where `func` indexes an argument by one of `names`.

    Only a subscript of one of `func`'s own arguments counts, and only a bare
    name inside its index. A function whose source cannot be read reports none.
    """
    if not names:
        return ()
    source = _source_of(func)
    if source is None:
        return ()
    arguments = set(inspect.signature(func).parameters)
    return tuple(
        sorted(
            {
                (node.value.id, index.id)
                for node in ast.walk(ast.parse(source))
                if isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id in arguments
                for index in ast.walk(node.slice)
                if isinstance(index, ast.Name) and index.id in names
            }
        )
    )


def _source_of(func: UserFunction) -> str | None:
    """Return the source that describes `func`'s call, or `None` if unavailable.

    A callable that `inspect.getsource` cannot read is retried through its
    class's `__call__`, which is where a specification object keeps its body
    and is also what `inspect.signature` reports, so the names extracted from
    the source line up with the signature either way. The retry runs only
    after the direct read fails, so a callable that wraps a function — and
    exposes that function's source — keeps being read as itself.
    """
    for candidate in (func, type(func).__call__):
        try:
            return textwrap.dedent(inspect.getsource(candidate))
        except OSError, TypeError:
            continue
    return None


def _display_name(func: UserFunction) -> str:
    """Return the name to use for `func` in error messages.

    A callable object has no `__name__`; naming its class is what lets the
    reader find the declaration.
    """
    name = getattr(func, "__name__", None)
    if name is not None:
        return name
    return type(func).__name__


def _slice_references_params(
    *,
    slice_node: ast.expr,
    param_names: frozenset[ReferenceName],
) -> bool:
    """Check if any `ast.Name` in the slice is a function parameter.

    Args:
        slice_node: AST node for the subscript slice.
        param_names: Function parameter names.

    Returns:
        `True` if any bare name in the slice matches a parameter.

    """
    return any(
        isinstance(node, ast.Name) and node.id in param_names
        for node in ast.walk(slice_node)
    )


def _collect_subscripts(
    *,
    tree: ast.Module,
    param_name: ParameterName,
) -> tuple[ast.expr, ...]:
    """Find all `param_name[...]` subscript slice nodes in an AST.

    Args:
        tree: Parsed AST module.
        param_name: Name of the parameter to search for subscripts.

    Returns:
        Tuple of AST slice nodes from matching subscripts.

    """
    return tuple(
        node.slice
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == param_name
    )


def _extract_bare_names(slice_node: ast.expr) -> tuple[str, ...] | None:
    """Extract bare variable names from a subscript slice.

    Return `None` if any index element is not a bare `ast.Name` (e.g. a
    `BinOp` or `Call`).
    """
    if isinstance(slice_node, ast.Name):
        return (slice_node.id,)

    if isinstance(slice_node, ast.Tuple):
        names: list[str] = []
        for elt in slice_node.elts:
            if not isinstance(elt, ast.Name):
                return None
            names.append(elt.id)
        return tuple(names)

    return None


def _indexing_params_of_sources(
    *, sources: tuple[UserFunction, ...], array_param_name: ParameterName
) -> tuple[str, ...]:
    """Return the indexing shared by every wrapped law that reads the array."""
    found = {
        _get_func_indexing_params(func=source, array_param_name=array_param_name)
        for source in sources
        if array_param_name in inspect.signature(source).parameters
    }
    found.discard(())
    if len(found) > 1:
        msg = (
            f"The laws of one age schedule index `{array_param_name}` "
            f"differently: {sorted(found)}."
        )
        raise ValueError(msg)
    return found.pop() if found else ()
