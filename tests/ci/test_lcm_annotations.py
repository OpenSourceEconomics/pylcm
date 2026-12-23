import json
import types
from pathlib import Path

import pytest

from tests.ci import lcm_annotations
from tests.ci.engine_mapping_annotations import count_source
from tests.ci.lcm_annotations import (
    CHECKED_FROZENDICT_ALIAS,
    AnnotationViolation,
    find_annotation_violations,
    main,
)

(_NAMESPACE_TYPE,) = (
    name for name, cls in vars(types).items() if cls is type(vars(type))
)

SPELLINGS = (
    pytest.param("list", ("LCM002",), id="bare-generic"),
    pytest.param("int", (), id="precise"),
)

CONSTRUCTS = (
    pytest.param(
        "from typing import ParamSpec as Parameters\n"
        "P = Parameters('P', default=[{T}])\n",
        2,
        "type-param",
        id="legacy-paramspec-default",
    ),
    pytest.param(
        "import typing as tp\n"
        "Ts = tp.TypeVarTuple('Ts', default=tp.Unpack[tuple[{T}]])\n",
        2,
        "type-param",
        id="legacy-typevartuple-default",
    ),
    pytest.param(
        "f.__annotations__: dict[str, str] = {'return': '{T}'}\n",
        1,
        "generated",
        id="annotated-annotation-dict",
    ),
    pytest.param(
        "f.__annotations__['return']: str = '{T}'\n",
        1,
        "generated",
        id="annotated-annotation-entry",
    ),
    pytest.param(
        "f.__annotations__ = {'return': {T}}\n", 1, "generated", id="annotation-dict"
    ),
    pytest.param("f.replace(return_annotation={T})\n", 1, "generated", id="signature"),
    pytest.param(
        "f.__annotations__ = {**{'x': {T}}}\n",
        1,
        "generated",
        id="annotation-dict-unpacked",
    ),
    pytest.param(
        "f.__annotations__ = dict(x={T})\n", 1, "generated", id="annotation-dict-call"
    ),
    pytest.param(
        "f.__annotations__.update(x={T})\n", 1, "generated", id="annotation-update"
    ),
    pytest.param(
        "f.__annotations__.update({'x': {T}})\n",
        1,
        "generated",
        id="annotation-update-dict",
    ),
    pytest.param(
        "setattr(f, '__annotations__', {'return': {T}})\n",
        1,
        "generated",
        id="annotation-setattr",
    ),
    pytest.param(
        "object.__setattr__(f, '__annotations__', dict(x={T}))\n",
        1,
        "generated",
        id="annotation-object-setattr",
    ),
    pytest.param(
        "def f(*, value: {T}) -> None: ...\n", 1, "param", id="keyword-parameter"
    ),
    pytest.param(
        "def f(value: {T}, /) -> None: ...\n",
        1,
        "param",
        id="positional-only-parameter",
    ),
    pytest.param("def f(*values: {T}) -> None: ...\n", 1, "vararg", id="star-args"),
    pytest.param(
        "def f(**options: {T}) -> None: ...\n", 1, "kwarg", id="star-star-kwargs"
    ),
    pytest.param("def f() -> {T}: ...\n", 1, "return", id="return"),
    pytest.param("async def f() -> {T}: ...\n", 1, "return", id="async-return"),
    pytest.param("value: {T} = 1\n", 1, "variable", id="module-variable"),
    pytest.param(
        "def f() -> None:\n    value: {T} = 1\n", 2, "variable", id="local-variable"
    ),
    pytest.param(
        "from dataclasses import dataclass\n\n@dataclass\nclass C:\n    value: {T}\n",
        5,
        "attribute",
        id="dataclass-field",
    ),
    pytest.param("class C:\n    value: {T}\n", 2, "attribute", id="class-attribute"),
    pytest.param(
        "class C:\n    def __init__(self) -> None:\n        self.value: {T} = 1\n",
        3,
        "attribute",
        id="instance-attribute",
    ),
    pytest.param("type Alias = {T}\n", 1, "type-alias", id="type-statement"),
    pytest.param(
        "from typing import NewType\n\nAlias = NewType('Alias', {T})\n",
        3,
        "type-alias",
        id="newtype-call",
    ),
    pytest.param(
        "from typing import TypeVar\n\nT = TypeVar('T', bound={T})\n",
        3,
        "type-param",
        id="typevar-bound",
    ),
    pytest.param(
        "def f[S: {T}](*, value: S) -> S: ...\n", 1, "type-param", id="pep695-bound"
    ),
    pytest.param("class C[S = {T}]:\n    pass\n", 1, "type-param", id="pep695-default"),
    pytest.param(
        "from collections.abc import Mapping\n\nclass C(Mapping[str, {T}]): ...\n",
        3,
        "base",
        id="class-base",
    ),
    pytest.param(
        "from typing import cast\n\nvalue = cast({T}, 1)\n", 3, "cast", id="cast-target"
    ),
    pytest.param(
        "from typing import cast\n\nvalue = cast('dict[str, {T}]', {})\n",
        3,
        "cast",
        id="string-cast-target",
    ),
    pytest.param(
        "def f(*, value: 'dict[str, {T}]') -> None: ...\n",
        1,
        "param",
        id="string-annotation",
    ),
    pytest.param(
        "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    value: {T}\n",
        4,
        "variable",
        id="type-checking-block",
    ),
    pytest.param(
        "def f(*, value: dict[str, list[{T}]]) -> None: ...\n",
        1,
        "param",
        id="nested-container",
    ),
    pytest.param(
        "def f(*, value: int | {T} | None) -> None: ...\n", 1, "param", id="union-arm"
    ),
    pytest.param(
        "from collections.abc import Callable\n\n"
        "def f(*, func: Callable[..., {T}]) -> None: ...\n",
        3,
        "param",
        id="callable-return",
    ),
    pytest.param(
        "from collections.abc import Callable\n\n"
        "def f(*, func: Callable[[{T}], int]) -> None: ...\n",
        3,
        "param",
        id="callable-argument",
    ),
    pytest.param(
        "from typing import Annotated\n\n"
        "def f(*, value: Annotated[{T}, 'unit']) -> None: ...\n",
        3,
        "param",
        id="annotated-type",
    ),
    pytest.param(
        "from jaxtyping import Float\n\ntype Value = Float[{T}, 'n']\n",
        3,
        "type-alias",
        id="jaxtyping-array-type",
    ),
    pytest.param("def f(*, value: type[{T}]) -> None: ...\n", 1, "param", id="type-of"),
    pytest.param(
        "def f(\n    *,\n    value: dict[\n"
        "        str,\n        {T},\n    ],\n) -> None: ...\n",
        5,
        "param",
        id="multi-line-annotation",
    ),
)


IGNORED_POSITIONS = (
    pytest.param(
        "from typing import ParamSpec, TypeVarTuple, Unpack, "
        "Annotated as Marked, Literal as Tag\n"
        "P = ParamSpec('P', default=[Tag['object', 'Any'], "
        "Marked[int, object, dict]])\n"
        "Ts = TypeVarTuple('Ts', default=Unpack[tuple[Tag['object', 'Any']]])\n",
        id="legacy-generic-default-metadata",
    ),
    pytest.param("def f(*, value: int = object()) -> None: ...\n", id="default-value"),
    pytest.param("def f(*, value: int = dict()) -> None: ...\n", id="generic-default"),
    pytest.param("flag = isinstance(1, object)\n", id="isinstance-argument"),
    pytest.param("flag = isinstance({}, dict)\n", id="isinstance-generic"),
    pytest.param(
        "from typing import Literal\n\n"
        "def f(*, mode: Literal['object', 'Any', 'dict']) -> None: ...\n",
        id="literal-values",
    ),
    pytest.param(
        "from typing import Annotated\n\n"
        "def f(*, value: Annotated[int, object, dict]) -> None: ...\n",
        id="annotated-metadata",
    ),
    pytest.param(
        "from jax import Array\nfrom jaxtyping import Float\n\n"
        "type Value = Float[Array, 'object Any dict']\n",
        id="jaxtyping-shape",
    ),
    pytest.param(
        "from jaxtyping import PyTree\n\n"
        "def f(*, tree: PyTree[int, 'object']) -> None: ...\n",
        id="pytree-structure-name",
    ),
    pytest.param('def f() -> None:\n    """value: object"""\n', id="docstring"),
    pytest.param("# value: object\nvalue = 1\n", id="comment"),
    pytest.param("from typing import Any\n", id="import"),
    pytest.param(
        "table = {'object': 1}\nentry = table['object']\n", id="runtime-subscript"
    ),
    pytest.param("registry = {}\nregistry[object] = 1\n", id="runtime-key"),
    pytest.param(
        "def f(*, value: int) -> None:\n    print(object, value)\n",
        id="runtime-reference",
    ),
)


LABEL_NAMES = (
    pytest.param(
        "by_regime",
        f"{_NAMESPACE_TYPE}[str, int]",
        "annotate the keys of `by_regime` as `RegimeName`, not `str`",
        id="namespace-proxy-domain-keys",
    ),
    pytest.param(
        "regime_name",
        "str",
        "annotate `regime_name` as `RegimeName`, not `str`",
        id="regime-name",
    ),
    pytest.param(
        "source_regime",
        "str | None",
        "annotate `source_regime` as `RegimeName`, not `str`",
        id="source-regime-optional",
    ),
    pytest.param(
        "regime_name",
        "'str'",
        "annotate `regime_name` as `RegimeName`, not `str`",
        id="quoted-str",
    ),
    pytest.param(
        "state_name",
        "str",
        "annotate `state_name` as `StateName`, not `str`",
        id="state-name",
    ),
    pytest.param(
        "liquid_state",
        "str",
        "annotate `liquid_state` as `StateName`, not `str`",
        id="qualified-state",
    ),
    pytest.param(
        "action_name",
        "str",
        "annotate `action_name` as `ActionName`, not `str`",
        id="action-name",
    ),
    pytest.param(
        "outer_action",
        "str",
        "annotate `outer_action` as `ActionName`, not `str`",
        id="qualified-action",
    ),
    pytest.param(
        "func_name",
        "str",
        "annotate `func_name` as `FunctionName`, not `str`",
        id="func-name",
    ),
    pytest.param(
        "scale_function",
        "str",
        "annotate `scale_function` as `FunctionName`, not `str`",
        id="qualified-function",
    ),
    pytest.param(
        "qname",
        "str",
        "annotate `qname` as `QualifiedName`, not `str`",
        id="qname",
    ),
    pytest.param(
        "utility_qualified_name",
        "str",
        "annotate `utility_qualified_name` as `QualifiedName`, not `str`",
        id="qualified-name",
    ),
    pytest.param(
        "ce_flat_param_name",
        "str",
        "annotate `ce_flat_param_name` as `QualifiedName`, not `str`",
        id="flat-param-name",
    ),
    pytest.param(
        "param_name",
        "str",
        "annotate `param_name` as `ParameterName`, not `str`",
        id="param-name",
    ),
    pytest.param(
        "threshold_parameter_name",
        "str",
        "annotate `threshold_parameter_name` as `ParameterName`, not `str`",
        id="parameter-name",
    ),
    pytest.param(
        "regime_names",
        "tuple[str, ...]",
        "annotate the elements of `regime_names` as `RegimeName`, not `str`",
        id="regime-names",
    ),
    pytest.param(
        "state_names",
        "frozenset[str]",
        "annotate the elements of `state_names` as `StateName`, not `str`",
        id="state-names",
    ),
    pytest.param(
        "discrete_action_names",
        "list[str]",
        "annotate the elements of `discrete_action_names` as `ActionName`, not `str`",
        id="action-names",
    ),
    pytest.param(
        "function_names",
        "set[str]",
        "annotate the elements of `function_names` as `FunctionName`, not `str`",
        id="function-names",
    ),
    pytest.param(
        "state_names",
        "Sequence[str] | None",
        "annotate the elements of `state_names` as `StateName`, not `str`",
        id="optional-sequence",
    ),
    pytest.param(
        "flat_param_names",
        "tuple[str, ...]",
        "annotate the elements of `flat_param_names` as `QualifiedName`, not `str`",
        id="flat-param-names",
    ),
    pytest.param(
        "qnames",
        "list[str]",
        "annotate the elements of `qnames` as `QualifiedName`, not `str`",
        id="qnames",
    ),
    pytest.param(
        "discount_param_names",
        "tuple[str, ...]",
        "annotate the elements of `discount_param_names` as `ParameterName`, not `str`",
        id="param-names",
    ),
    pytest.param(
        "regime_to_codes",
        "dict[str, int]",
        "annotate the keys of `regime_to_codes` as `RegimeName`, not `str`",
        id="regime-to-mapping",
    ),
    pytest.param(
        "V_by_regime",
        "Mapping[str, float]",
        "annotate the keys of `V_by_regime` as `RegimeName`, not `str`",
        id="by-regime-mapping",
    ),
)

DOMAIN_NAMES = (
    pytest.param(
        "target",
        "str",
        "annotate `target` with a domain alias, not `str`",
        id="target",
    ),
    pytest.param(
        "source",
        "str | None",
        "annotate `source` with a domain alias, not `str`",
        id="source-optional",
    ),
    pytest.param(
        "budget_target",
        "str",
        "annotate `budget_target` with a domain alias, not `str`",
        id="qualified-target",
    ),
    pytest.param(
        "arg_name",
        "str",
        "annotate `arg_name` with a domain alias, not `str`",
        id="arg-name",
    ),
    pytest.param(
        "arg",
        "str",
        "annotate `arg` with a domain alias, not `str`",
        id="arg",
    ),
    pytest.param(
        "targets",
        "frozenset[str]",
        "annotate the elements of `targets` with a domain alias, not `str`",
        id="targets",
    ),
    pytest.param(
        "agent_arg_names",
        "tuple[str, ...]",
        "annotate the elements of `agent_arg_names` with a domain alias, not `str`",
        id="arg-names",
    ),
    pytest.param(
        "other_args",
        "list[str]",
        "annotate the elements of `other_args` with a domain alias, not `str`",
        id="args",
    ),
    pytest.param(
        "sources",
        "Mapping[str, int]",
        "annotate the keys of `sources` with a domain alias, not `str`",
        id="sources-mapping",
    ),
    pytest.param(
        "cells_by_target",
        "dict[str, int]",
        "annotate the keys of `cells_by_target` with a domain alias, not `str`",
        id="by-target-mapping",
    ),
    pytest.param(
        "arg_to_index",
        "dict[str, int]",
        "annotate the keys of `arg_to_index` with a domain alias, not `str`",
        id="arg-to-mapping",
    ),
)

LABEL_NAME_NEAR_MISSES = (
    pytest.param(
        "def f(*, post_decision_state: str) -> None: ...\n", id="post-decision-state"
    ),
    pytest.param(
        "def f(*, outer_post_decision_state: str) -> None: ...\n",
        id="qualified-post-decision-state",
    ),
    pytest.param("def f(*, next_state_name: str) -> None: ...\n", id="next-state"),
    pytest.param("def f(*, transaction: str) -> None: ...\n", id="embedded-word"),
    pytest.param(
        "def f(*, regime_name_suffix: str) -> None: ...\n", id="trailing-word"
    ),
    pytest.param("def f(*, regimes: str) -> None: ...\n", id="plural-without-names"),
    pytest.param("def f(*, label: str) -> None: ...\n", id="label"),
    pytest.param("def f(*, name: str) -> None: ...\n", id="bare-name"),
    pytest.param("def f(*, resource: str) -> None: ...\n", id="word-ending-in-source"),
    pytest.param("def f(*, argument: str) -> None: ...\n", id="word-starting-with-arg"),
    pytest.param("def f(*, kwargs: dict[str, int]) -> None: ...\n", id="kwargs"),
    pytest.param(
        "def f(*, signature_parameter_names: tuple[str, ...]) -> None: ...\n",
        id="signature-parameter-names",
    ),
    pytest.param(
        "def f(*, regime_name: RegimeName) -> None: ...\n", id="already-aliased"
    ),
    pytest.param("def f(*, target: RegimeName) -> None: ...\n", id="aliased-target"),
    pytest.param("def f(*, regime_name: int) -> None: ...\n", id="not-a-string"),
    pytest.param(
        "def f(*, state_names: tuple[StateName, ...]) -> None: ...\n",
        id="aliased-elements",
    ),
    pytest.param("def f(*, regime_names: str) -> None: ...\n", id="plural-scalar"),
    pytest.param(
        "def f(*, regime_to_codes: dict[RegimeName, int]) -> None: ...\n",
        id="aliased-keys",
    ),
    pytest.param(
        "def f(*, regime_to_codes: dict[int, str]) -> None: ...\n", id="str-values"
    ),
    pytest.param("def regime_name() -> str: ...\n", id="return-annotation"),
)

LABEL_NAME_POSITIONS = (
    pytest.param(
        "def f(*, regime_name: str) -> None: ...\n", 1, "param", id="parameter"
    ),
    pytest.param("class C:\n    regime_name: str\n", 2, "attribute", id="attribute"),
    pytest.param(
        "class C:\n    def __init__(self) -> None:\n"
        "        self.regime_name: str = 'a'\n",
        3,
        "attribute",
        id="instance-attribute",
    ),
    pytest.param(
        "def f() -> None:\n    regime_name: str = 'a'\n",
        2,
        "variable",
        id="local-variable",
    ),
    pytest.param("regime_name: str = 'a'\n", 1, "variable", id="module-variable"),
)

BARE_GENERICS = (
    pytest.param(
        f"from types import {_NAMESPACE_TYPE} as ReadOnly\nvalue: ReadOnly",
        [(2, "LCM002", "variable")],
        id="read-only-mapping",
    ),
    pytest.param(
        "from collections.abc import Callable\n\n"
        "def f(*, func: Callable) -> None: ...\n",
        [(3, "LCM002", "param")],
        id="callable",
    ),
    pytest.param("value: dict = {}\n", [(1, "LCM002", "variable")], id="dict"),
    pytest.param("def f() -> tuple: ...\n", [(1, "LCM002", "return")], id="tuple"),
    pytest.param(
        "def f(*, cls: type) -> None: ...\n", [(1, "LCM002", "param")], id="type"
    ),
    pytest.param(
        "from collections.abc import Callable\n\n"
        "def f(*, funcs: dict[str, Callable]) -> None: ...\n",
        [(3, "LCM002", "param")],
        id="nested",
    ),
    pytest.param(
        "import collections.abc\n\n"
        "def f(*, func: collections.abc.Callable) -> None: ...\n",
        [(3, "LCM002", "param")],
        id="qualified",
    ),
    pytest.param(
        "from types import frozendict\n\n"
        "def f(*, table: 'frozendict | None') -> None: ...\n",
        [(3, "LCM002", "param")],
        id="string-union-arm",
    ),
    pytest.param(
        "from collections.abc import Set as AbstractSet\n\n"
        "def f(*, names: AbstractSet) -> None: ...\n",
        [(3, "LCM002", "param")],
        id="renamed-abstract-set",
    ),
    pytest.param(
        "from typing import Annotated\n\n"
        "def f(*, value: Annotated[list, 'unit']) -> None: ...\n",
        [(3, "LCM002", "param")],
        id="annotated-type",
    ),
    pytest.param(
        "from typing import cast\n\nvalue = cast(dict, {})\n",
        [(3, "LCM002", "cast")],
        id="cast-target",
    ),
    pytest.param(
        "from collections.abc import Mapping\n\ntype Table = Mapping\n",
        [(3, "LCM002", "type-alias")],
        id="type-statement",
    ),
)

PARAMETERIZED_GENERICS = (
    pytest.param("def f(*, value: dict[str, int]) -> None: ...\n", id="dict"),
    pytest.param("def f(*, cls: type[int]) -> None: ...\n", id="type"),
    pytest.param("def f(*, value: tuple[()]) -> None: ...\n", id="empty-tuple"),
    pytest.param(
        "from collections.abc import Callable\n\n"
        "def f(*, func: Callable[..., None]) -> None: ...\n",
        id="callable",
    ),
    pytest.param("def f(*, path: Path) -> None: ...\n", id="not-generic"),
)


NOQA_SUPPRESSIONS = (
    pytest.param(
        "value: list  # noqa: LCM002 - hashes arbitrary objects\n", id="one-code"
    ),
    pytest.param(
        "def f(*, regime_name: str, x: list) -> None: ...  "
        "# noqa: LCM001, LCM002 - free text and anything\n",
        id="two-codes",
    ),
    pytest.param(
        "def f(*, value: list) -> None:  # noqa: ARG001, LCM002 - unused hook\n"
        "    pass\n",
        id="beside-another-linter-code",
    ),
    pytest.param("value: list  # noqa: LCM002 -- anything\n", id="double-dash"),
    pytest.param("value: list  # noqa: LCM002 \u2014 anything\n", id="em-dash"),
    pytest.param(
        "def f(\n    *,\n    value: dict[\n"
        "        str,\n        list,  # noqa: LCM002 - payloads vary\n"
        "    ],\n) -> None: ...\n",
        id="on-the-finding-line-of-a-multi-line-annotation",
    ),
)

NOQA_NON_SUPPRESSIONS = (
    pytest.param(
        "value: list  # noqa: LCM001 - another code\n",
        [(1, "LCM002", "variable"), (1, "LCM003", "noqa")],
        id="another-code",
    ),
    pytest.param(
        "value: list  # noqa\n", [(1, "LCM002", "variable")], id="blanket-noqa"
    ),
    pytest.param(
        "value: list  # noqa: LCM002 -\n",
        [(1, "LCM002", "variable")],
        id="empty-reason",
    ),
    pytest.param(
        "value: list = '# noqa: LCM002 - inside a string'\n",
        [(1, "LCM002", "variable")],
        id="text-in-a-string",
    ),
    pytest.param(
        "# annotation-exempt: heterogeneous=leaf\nvalue: list\n",
        [(2, "LCM002", "variable")],
        id="annotation-exempt-comment",
    ),
)

STALE_NOQA = (
    pytest.param(
        "value: int  # noqa: LCM002 - nothing to suppress\n",
        [(1, "LCM003", "noqa")],
        id="precise-line",
    ),
    pytest.param(
        "from typing import Any\n\n"
        "value: list  # noqa: LCM002, LCM001 - only one applies\n",
        [(3, "LCM003", "noqa")],
        id="one-of-two-codes",
    ),
    pytest.param(
        "value: int  # noqa: LCM002\n", [(1, "LCM003", "noqa")], id="without-reason"
    ),
    pytest.param(
        "# noqa: LCM002 - on the line above\nvalue: list\n",
        [(1, "LCM003", "noqa"), (2, "LCM002", "variable")],
        id="line-above-its-finding",
    ),
    pytest.param(
        "value: int  # noqa: LCM004 - a retired code\n",
        [(1, "LCM003", "noqa")],
        id="unknown-code",
    ),
)

USED_NOQA = (
    pytest.param("value: int  # noqa: ARG001\n", id="another-linter"),
    pytest.param("value: int  # noqa\n", id="blanket"),
    pytest.param(
        "value: list  # noqa: E501, LCM002 - beside another linter's code\n",
        id="used-beside-another-code",
    ),
)

LIST_DETAIL = "`list` without type arguments leaves them `Any`; spell them out"
BARE_NOQA_DETAIL = (
    f"{LIST_DETAIL}; `# noqa: LCM002` needs a reason: `# noqa: LCM002 - <why>`"
)


@pytest.mark.parametrize(
    "write",
    [
        "f.__annotations__['{key}'] = {value}",
        "f.__annotations__['{key}']: str = {value}",
        "f.__annotations__.update({key}={value})",
        "f.__annotations__ = dict({key}={value})",
        "f.__annotations__.update([['{key}', {value}]])",
        "f.__annotations__.update((('{key}', {value}),))",
        "f.__annotations__ = Table([*[('{key}', {value})]])",
        "f.__annotations__ = dict(('{key}', {value}) for _ in (1,))",
        "f.__annotations__ = {{**{{'{key}': {value}}} for _ in (1,)}}",
        "f.__annotations__ = {{}} | dict([('{key}', {value})])",
        "store(f, '__annotations__', {{**{{'{key}': {value}}}}})",
        "object.__setattr__(f, '__annotations__', Table([('{key}', {value})]))",
    ],
)
@pytest.mark.parametrize(
    ("key", "value", "codes", "lines"),
    [
        ("action_name", "'Text'", ("LCM001",), ()),
        ("state_names", "tuple[str, ...]", ("LCM001",), ()),
        ("by_regime", "'Lookup[str, int]'", ("LCM001",), (3,)),
        ("annotation", "Lookup[int, list]", ("LCM002",), (3,)),
        ("payload", "tuple[Any, list]", ("LCM002",), ()),
        ("Any", "Annotated[int, 'Lookup[str, object]']", (), ()),
    ],
)
def test_generated_annotations_preserve_field_roles_and_type_counts(
    *,
    tmp_path: Path,
    write: str,
    key: str,
    value: str,
    codes: tuple[str, ...],
    lines: tuple[int, ...],
) -> None:
    """Every spelling of a generated field checks its name and type once."""
    text = (
        "from builtins import dict as Table, setattr as store, str as Text\n"
        "from collections.abc import Mapping as Lookup\n"
        f"{write.format(key=key, value=value)}\n"
    )
    source = _write(tmp_path=tmp_path, text=text)

    assert (
        _summarize(find_annotation_violations(paths=[source])),
        count_source(source=text).lines,
    ) == ([(3, code, "generated") for code in codes], lines)


def test_find_annotation_violations_fires_beside_ignored_positions(
    tmp_path: Path,
) -> None:
    """One seeded bare `list` is the only finding among ignored positions."""
    ignored = "".join(str(case.values[0]) for case in IGNORED_POSITIONS)
    seeded_line = ignored.count("\n") + 1
    source = _write(tmp_path=tmp_path, text=f"{ignored}seeded: list\n")

    assert _summarize(find_annotation_violations(paths=[source])) == [
        (seeded_line, "LCM002", "variable")
    ]


@pytest.mark.parametrize(("template", "line", "construct"), CONSTRUCTS)
@pytest.mark.parametrize(("spelling", "codes"), SPELLINGS)
def test_find_annotation_violations_reports_a_bare_generic_in_every_construct(
    *,
    tmp_path: Path,
    template: str,
    line: int,
    construct: str,
    spelling: str,
    codes: tuple[str, ...],
) -> None:
    """A bare generic is reported in each annotation construct; `int` is not."""
    source = _write(tmp_path=tmp_path, text=template.replace("{T}", spelling))

    assert _summarize(find_annotation_violations(paths=[source])) == [
        (line, code, construct) for code in codes
    ]


_CHECKED_FROZENDICT_MODULE_TEXT = (
    "from collections.abc import Mapping\n"
    "from typing import TYPE_CHECKING, Annotated, TypeVar\n"
    "\n"
    "from beartype.vale import IsInstance\n"
    "\n"
    "if TYPE_CHECKING:\n"
    "    type CheckedFrozenDict[K, V] = frozendict[K, V]\n"
    "else:\n"
    "    _K = TypeVar('_K')\n"
    "    _V = TypeVar('_V')\n"
    f"    {CHECKED_FROZENDICT_ALIAS}\n"
)

# Edits of the sanctioned module that each void the sanction.
CHECKED_FROZENDICT_BREAKS = (
    pytest.param(("TypeVar('_V')", "_K"), id="shared-parameter"),
    pytest.param(("TypeVar('_K')", "TypeVar('_K', bound=str)"), id="bounded-key"),
    pytest.param(
        ("_V = TypeVar('_V')", "_V = TypeVar('_V')\n    _V = _K"),
        id="rebound-value",
    ),
    pytest.param(
        ("if TYPE_CHECKING:", "_K = str\nif TYPE_CHECKING:"),
        id="extra-key-binding",
    ),
    pytest.param(
        ("if TYPE_CHECKING:", "match data:\n    case {**_K}: pass\nif TYPE_CHECKING:"),
        id="mapping-rest-key",
    ),
    pytest.param(
        ("if TYPE_CHECKING:", "type Other[_V] = tuple[_V]\nif TYPE_CHECKING:"),
        id="local-type-parameter",
    ),
    pytest.param(("from typing import", "from .typing import"), id="relative-import"),
    pytest.param(
        ("import Mapping\n", "import MutableMapping as Mapping\n"),
        id="mapping-imported-under-another-name",
    ),
    pytest.param(
        (
            "\nfrom beartype",
            "\nfrom beartype.vale import Is as IsInstance\nfrom beartype",
        ),
        id="validator-imported-twice",
    ),
    pytest.param(
        (
            "if TYPE_CHECKING:",
            "def helper() -> None:\n    Mapping = 0\n\n\nif TYPE_CHECKING:",
        ),
        id="mapping-rebound-in-a-function",
    ),
    pytest.param(
        ("if TYPE_CHECKING:", "frozendict = dict\nif TYPE_CHECKING:"),
        id="frozendict-rebound",
    ),
    pytest.param(("frozendict[K, V]\n", "dict[K, V]\n"), id="another-type-statement"),
    pytest.param(
        (f"{CHECKED_FROZENDICT_ALIAS}\n", f"{CHECKED_FROZENDICT_ALIAS}\n    _W = 0\n"),
        id="not-the-last-statement-of-the-branch",
    ),
    pytest.param(
        ("if TYPE_CHECKING:", "if TYPE_CHECKING or True:"), id="another-guard"
    ),
)


@pytest.fixture
def checked_frozendict_module(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Make `<tmp_path>/typing.py` the module that may hold the definition."""
    path = tmp_path / "typing.py"
    monkeypatch.setattr(lcm_annotations, "CHECKED_FROZENDICT_MODULE", path.resolve())
    return path


def test_parameter_order_follows_the_runtime_mapping_arguments(
    checked_frozendict_module: Path,
) -> None:
    """Independent parameters may be declared in either order."""
    text = _CHECKED_FROZENDICT_MODULE_TEXT.replace(
        "_K = TypeVar('_K')\n    _V = TypeVar('_V')",
        "_V = TypeVar('_V')\n    _K = TypeVar('_K')",
    )
    checked_frozendict_module.write_text(text)

    assert count_source(source=text, path=checked_frozendict_module).lines == ()


@pytest.mark.parametrize("edit", CHECKED_FROZENDICT_BREAKS)
def test_engine_counts_mapping_when_the_alias_loses_its_exemption(
    *, checked_frozendict_module: Path, edit: tuple[str, str]
) -> None:
    """An invalid runtime alias exposes its abstract mapping to the engine check."""
    old, new = edit
    text = _CHECKED_FROZENDICT_MODULE_TEXT.replace(old, new, 1)
    line = text.splitlines().index(f"    {CHECKED_FROZENDICT_ALIAS}") + 1

    assert count_source(source=text, path=checked_frozendict_module).lines == (line,)


@pytest.mark.parametrize("text", IGNORED_POSITIONS)
def test_find_annotation_violations_ignores_non_annotation_positions(
    *, tmp_path: Path, text: str
) -> None:
    """Defaults, literals, metadata, shapes, strings and runtime code pass."""
    source = _write(tmp_path=tmp_path, text=text)

    assert find_annotation_violations(paths=[source]) == ()


@pytest.mark.parametrize(("identifier", "annotation", "detail"), LABEL_NAMES)
def test_find_annotation_violations_flags_bare_str_label_names(
    *, tmp_path: Path, identifier: str, annotation: str, detail: str
) -> None:
    """A `str` on a name with a domain alias points to that alias."""
    source = _write(
        tmp_path=tmp_path, text=f"def f(*, {identifier}: {annotation}) -> None: ...\n"
    )

    assert _details(find_annotation_violations(paths=[source])) == [
        (1, "LCM001", detail)
    ]


@pytest.mark.parametrize(("identifier", "annotation", "detail"), DOMAIN_NAMES)
def test_find_annotation_violations_flags_bare_str_on_targets_sources_and_args(
    *, tmp_path: Path, identifier: str, annotation: str, detail: str
) -> None:
    """A `str` on a target, source or argument name asks for a domain alias."""
    source = _write(
        tmp_path=tmp_path, text=f"def f(*, {identifier}: {annotation}) -> None: ...\n"
    )

    assert _details(find_annotation_violations(paths=[source])) == [
        (1, "LCM001", detail)
    ]


@pytest.mark.parametrize("text", LABEL_NAME_NEAR_MISSES)
def test_find_annotation_violations_ignores_str_on_other_names(
    *, tmp_path: Path, text: str
) -> None:
    """Names outside the label patterns, aliased names and returns pass."""
    source = _write(tmp_path=tmp_path, text=text)

    assert find_annotation_violations(paths=[source]) == ()


@pytest.mark.parametrize(("text", "line", "construct"), LABEL_NAME_POSITIONS)
def test_find_annotation_violations_flags_bare_str_in_every_named_position(
    *, tmp_path: Path, text: str, line: int, construct: str
) -> None:
    """The label rule covers parameters, attributes and variables alike."""
    source = _write(tmp_path=tmp_path, text=text)

    assert _summarize(find_annotation_violations(paths=[source])) == [
        (line, "LCM001", construct)
    ]


@pytest.mark.parametrize(("text", "expected"), BARE_GENERICS)
def test_find_annotation_violations_reports_generics_without_type_arguments(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str, str]]
) -> None:
    """A generic written without its type arguments is reported."""
    source = _write(tmp_path=tmp_path, text=text)

    assert _summarize(find_annotation_violations(paths=[source])) == expected


def test_find_annotation_violations_names_the_bare_generic(tmp_path: Path) -> None:
    """The bare-generic finding names the generic."""
    source = _write(tmp_path=tmp_path, text="value: dict = {}\n")

    assert [
        violation.detail for violation in find_annotation_violations(paths=[source])
    ] == ["`dict` without type arguments leaves them `Any`; spell them out"]


@pytest.mark.parametrize("text", PARAMETERIZED_GENERICS)
def test_find_annotation_violations_accepts_generics_with_type_arguments(
    *, tmp_path: Path, text: str
) -> None:
    """A generic with its type arguments, or a non-generic class, passes."""
    source = _write(tmp_path=tmp_path, text=text)

    assert find_annotation_violations(paths=[source]) == ()


@pytest.mark.parametrize("text", NOQA_SUPPRESSIONS)
def test_find_annotation_violations_honours_noqa_with_a_reason(
    *, tmp_path: Path, text: str
) -> None:
    """`# noqa: LCMxxx - <reason>` on the finding's line suppresses that code."""
    source = _write(tmp_path=tmp_path, text=text)

    assert find_annotation_violations(paths=[source]) == ()


@pytest.mark.parametrize(("text", "expected"), NOQA_NON_SUPPRESSIONS)
def test_find_annotation_violations_keeps_findings_without_a_matching_noqa(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str, str]]
) -> None:
    """A noqa elsewhere, for another code, or without a reason suppresses nothing."""
    source = _write(tmp_path=tmp_path, text=text)

    assert _summarize(find_annotation_violations(paths=[source])) == expected


def test_find_annotation_violations_asks_for_the_reason_of_a_bare_noqa(
    tmp_path: Path,
) -> None:
    """A `# noqa: LCMxxx` without a reason keeps the finding and asks for one."""
    source = _write(tmp_path=tmp_path, text="value: list  # noqa: LCM002\n")

    assert _details(find_annotation_violations(paths=[source])) == [
        (1, "LCM002", BARE_NOQA_DETAIL)
    ]


@pytest.mark.parametrize(("text", "expected"), STALE_NOQA)
def test_find_annotation_violations_reports_noqa_codes_without_a_finding(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str, str]]
) -> None:
    """A `# noqa` that names a `LCM` code its line does not report is a finding."""
    source = _write(tmp_path=tmp_path, text=text)

    assert _summarize(find_annotation_violations(paths=[source])) == expected


@pytest.mark.parametrize("text", USED_NOQA)
def test_find_annotation_violations_leaves_other_noqa_codes_alone(
    *, tmp_path: Path, text: str
) -> None:
    """Codes of other linters and blanket `noqa` comments are not this check's."""
    source = _write(tmp_path=tmp_path, text=text)

    assert find_annotation_violations(paths=[source]) == ()


def test_find_annotation_violations_names_the_stale_noqa_code(tmp_path: Path) -> None:
    """The stale-noqa finding names the code to remove."""
    source = _write(tmp_path=tmp_path, text="value: int  # noqa: LCM001 - none\n")

    assert _details(find_annotation_violations(paths=[source])) == [
        (1, "LCM003", "`# noqa: LCM001` matches no finding on this line; remove it")
    ]


def test_find_annotation_violations_reads_notebook_code_cells(tmp_path: Path) -> None:
    """Notebook findings carry the one-based cell number and the line in the cell."""
    source = _write_notebook(
        tmp_path=tmp_path,
        cells=(
            ("markdown", "value: list\n"),
            ("code", "import math\n"),
            ("code", "x = 1\nvalue: list = math.pi  # noqa: LCM002\n"),
        ),
    )

    assert [
        (violation.cell, violation.line, violation.code)
        for violation in find_annotation_violations(paths=[source])
    ] == [(3, 2, "LCM002")]


def test_find_annotation_violations_honours_noqa_in_notebook_cells(
    tmp_path: Path,
) -> None:
    """A `# noqa` with a reason works inside a notebook code cell."""
    source = _write_notebook(
        tmp_path=tmp_path,
        cells=(("code", "value: list  # noqa: LCM002 - any payload\n"),),
    )

    assert find_annotation_violations(paths=[source]) == ()


def test_find_annotation_violations_ignores_files_that_are_not_sources(
    tmp_path: Path,
) -> None:
    """Only `.py` files and notebooks are read."""
    source = tmp_path / "page.md"
    source.write_text("```python\nvalue: list\n```\n")

    assert find_annotation_violations(paths=[source]) == ()


def test_main_passes_silently_without_findings(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A clean file exits 0 and prints nothing."""
    source = _write(tmp_path=tmp_path, text="value: int\n")

    exit_code = main(paths=[source])

    assert (exit_code, capsys.readouterr().out) == (0, "")


def test_main_prints_every_finding_and_a_summary(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each finding is printed, then a count per rule, and the run fails."""
    source = _write(tmp_path=tmp_path, text="first: list\nsecond: list\n")
    notebook = _write_notebook(
        tmp_path=tmp_path, cells=(("code", "regime_name: str\n"),)
    )

    exit_code = main(paths=[source, notebook])

    assert (exit_code, capsys.readouterr().out) == (
        1,
        (
            f"{source}:1: LCM002 variable: {LIST_DETAIL}\n"
            f"{source}:2: LCM002 variable: {LIST_DETAIL}\n"
            f"{notebook}:cell 1:line 1: LCM001 variable: "
            "annotate `regime_name` as `RegimeName`, not `str`\n"
            "3 findings in 2 files: LCM001 1, LCM002 2\n"
        ),
    )


def _write(*, tmp_path: Path, text: str) -> Path:
    source = tmp_path / "module.py"
    source.write_text(text)
    return source


def _write_notebook(*, tmp_path: Path, cells: tuple[tuple[str, str], ...]) -> Path:
    source = tmp_path / "page.ipynb"
    source.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": cell_type,
                        "metadata": {},
                        "source": text.splitlines(keepends=True),
                    }
                    for cell_type, text in cells
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        )
    )
    return source


def _summarize(
    violations: tuple[AnnotationViolation, ...],
) -> list[tuple[int, str, str]]:
    return [
        (violation.line, violation.code, violation.construct)
        for violation in violations
    ]


def _details(
    violations: tuple[AnnotationViolation, ...],
) -> list[tuple[int, str, str]]:
    return [
        (violation.line, violation.code, violation.detail) for violation in violations
    ]


@pytest.mark.parametrize(
    ("source_code", "expected_codes"),
    [
        pytest.param(
            "from collections import deque as Queue\nvalue: 'tuple[Queue]' = ()\n",
            ("LCM002",),
            id="renamed-generic-in-string-annotation",
        ),
        pytest.param(
            "from collections.abc import Mapping as Table\nvalue: Table = {}\n",
            ("LCM002",),
            id="renamed-bare-generic",
        ),
        pytest.param(
            "from typing import Literal as Tag\nvalue: Tag['Any'] = 'Any'\n",
            (),
            id="literal-metadata-is-not-a-type",
        ),
        pytest.param(
            "from typing import Annotated as Marked\n"
            "value: Marked[int, 'object'] = 1\n",
            (),
            id="annotated-metadata-is-not-a-type",
        ),
        pytest.param(
            "from typing import cast as coerce\nvalue = coerce(dict, 1)\n",
            ("LCM002",),
            id="renamed-cast",
        ),
        pytest.param(
            "from typing import cast\nvalue = cast(typ=dict, val=1)\n",
            ("LCM002",),
            id="all-keyword-cast",
        ),
        pytest.param(
            "from typing import cast\nvalue = cast(typ=int, val=1)\n",
            (),
            id="precise-keyword-cast-control",
        ),
        pytest.param(
            "from collections import deque as Payload\n"
            "def f() -> None:\n"
            "    class Payload:\n"
            "        pass\n"
            "    value: Payload\n",
            (),
            id="inner-scope-shadow-control",
        ),
    ],
)
def test_binding_and_call_form_invariance(
    *, tmp_path: Path, source_code: str, expected_codes: tuple[str, ...]
) -> None:
    """Renamed imports and keyword `cast` calls are judged like their canonical forms.

    A name rebound in an inner scope is an ordinary name there.
    """
    path = tmp_path / "binding_case.py"
    path.write_text(source_code)
    violations = find_annotation_violations(paths=[path])
    assert tuple(violation.code for violation in violations) == expected_codes


def test_main_walks_a_directory_for_its_sources(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A directory argument checks every source below it, never passes unread."""
    package = tmp_path / "package" / "nested"
    package.mkdir(parents=True)
    (package / "module.py").write_text("value: list\n")

    exit_code = main(paths=[tmp_path / "package"])

    assert exit_code == 1
    assert "LCM002" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["empty", "missing"])
def test_main_refuses_an_argument_that_names_no_source(
    *, tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty directory or a missing path is a usage error, not a clean run."""
    (tmp_path / "empty").mkdir()

    exit_code = main(paths=[tmp_path / name])

    assert exit_code == 2
    assert name in capsys.readouterr().err


@pytest.mark.parametrize(
    ("code", "lines"),
    [
        pytest.param("class C:\n    a: HostArray\n", [3], id="class-body"),
        pytest.param("class C:\n    a: 'HostArray | None'\n", [3], id="string-union"),
        pytest.param(
            "class C:\n    a: frozendict[str, HostArray]\n", [3], id="in-a-container"
        ),
        pytest.param(
            "class C:\n    def __init__(self, *, a: HostArray) -> None:\n"
            "        self.a: HostArray = a\n",
            [4],
            id="self-attribute",
        ),
        pytest.param(
            "type Grid = HostArray | int\ntype Grids = tuple[Grid, ...]\n"
            "class C:\n    a: Grids\n",
            [5],
            id="alias-of-alias",
        ),
        pytest.param(
            "class C:\n    a: HostArray  # noqa: LCM004 - kept to detect a write\n",
            [],
            id="noqa-with-reason",
        ),
        pytest.param(
            "def f(*, a: HostArray) -> HostArray: ...\n", [], id="parameter-and-return"
        ),
        pytest.param(
            "from collections.abc import Callable\n"
            "class C:\n    f: Callable[[HostArray], HostArray]\n",
            [],
            id="stored-function",
        ),
    ],
)
def test_a_package_class_does_not_store_a_writable_host_array(
    *, tmp_path: Path, code: str, lines: list[int]
) -> None:
    """`HostArray` hides `np.ndarray` from the shared hook, so this one names it."""
    path = tmp_path / "src" / "_lcm" / "example.py"
    path.parent.mkdir(parents=True)
    path.write_text(f"from _lcm.typing import HostArray\n{code}")

    violations = find_annotation_violations(paths=[path])

    assert [(found.line, found.code) for found in violations] == [
        (line, "LCM004") for line in lines
    ]


@pytest.mark.parametrize(
    ("folder", "header"),
    [
        pytest.param("tests", "from _lcm.typing import HostArray\n", id="tests"),
        pytest.param(
            "src/lcm", "type HostArray = Num[np.ndarray, '...']\n", id="own-alias"
        ),
        pytest.param(
            "src/_lcm", "from _lcm.typing import ReadOnlyHostArray\n", id="read-only"
        ),
    ],
)
def test_other_stored_arrays_are_not_reported(
    *, tmp_path: Path, folder: str, header: str
) -> None:
    """Tests, an alias of the file itself and the read-only type are left alone."""
    name = "ReadOnlyHostArray" if "ReadOnly" in header else "HostArray"
    path = tmp_path / folder / "example.py"
    path.parent.mkdir(parents=True)
    path.write_text(f"{header}class C:\n    a: {name}\n")

    assert find_annotation_violations(paths=[path]) == ()


def test_a_notebook_annotation_names_neither_object_nor_any(tmp_path: Path) -> None:
    """The shared hook reads no notebooks, so this one refuses both names there."""
    source = _write_notebook(
        tmp_path=tmp_path,
        cells=(
            ("code", "from typing import Any\n"),
            (
                "code",
                (
                    "def f(*, a: object) -> dict[str, Any]: ...\n"
                    "x: Any = 1  # noqa: LCM005 - any payload\n"
                ),
            ),
        ),
    )

    assert [
        (found.cell, found.line, found.code)
        for found in find_annotation_violations(paths=[source])
    ] == [(2, 1, "LCM005"), (2, 1, "LCM005")]


def test_object_in_a_python_file_is_left_to_the_shared_hook(tmp_path: Path) -> None:
    """The two hooks do not report one annotation twice."""
    source = tmp_path / "example.py"
    source.write_text("def f(*, a: object) -> object: ...\n")

    assert find_annotation_violations(paths=[source]) == ()
