from pathlib import Path

import pytest

from tests.ci import precise_annotations
from tests.ci.immutable_boundaries import (
    WRITABLE_ARRAY_NAMES,
    BoundaryViolation,
    checks_rebinding,
    find_boundary_violations,
    is_public_module,
    main,
    writable_array_names,
)
from tests.ci.precise_annotations import (
    CHECKED_FROZENDICT_ALIAS,
    CHECKED_FROZENDICT_MODULE,
)

REFUSED = (
    pytest.param(
        "def f(*, x: dict[str, int]) -> None: ...", [(1, "IMM001")], id="param"
    ),
    pytest.param("def f() -> list[int]: ...", [(1, "IMM001")], id="return"),
    pytest.param("class C:\n    x: set[int]\n", [(2, "IMM001")], id="class-attribute"),
    pytest.param(
        "from dataclasses import dataclass\n@dataclass(frozen=True)\n"
        "class C:\n    x: 'bytearray'\n",
        [(4, "IMM001")],
        id="dataclass-string-attribute",
    ),
    pytest.param(
        "class C:\n    def __init__(self) -> None:\n        self.x: list[int] = []\n",
        [(3, "IMM001")],
        id="self-attribute",
    ),
    pytest.param("X: dict[str, int] | None = None\n", [(1, "IMM001")], id="module"),
    pytest.param(
        "from collections import defaultdict, deque, OrderedDict, Counter\n"
        "def f(*, a: defaultdict[str, int], b: deque[int], c: OrderedDict[str, int],"
        " d: Counter[str]) -> None: ...",
        [(2, "IMM001")] * 4,
        id="collections",
    ),
    pytest.param(
        "from collections.abc import MutableMapping, MutableSequence, MutableSet\n"
        "def f(\n    *,\n    a: MutableMapping[str, int],\n"
        "    b: MutableSequence[int],\n"
        "    c: MutableSet[int],\n) -> None: ...",
        [(4, "IMM001"), (5, "IMM001"), (6, "IMM001")],
        id="mutable-abcs",
    ),
    pytest.param(
        "from collections.abc import Mapping, Sequence, Collection\n"
        "from collections.abc import Set as AbstractSet\n"
        "def f(*, a: Mapping[str, int], b: Sequence[int], c: Collection[int],"
        " d: AbstractSet[int]) -> None: ...",
        [(3, "IMM001")] * 4,
        id="abstract-abcs-renamed",
    ),
    pytest.param(
        "import collections.abc as cabc\nimport typing as t\n"
        "def f(*, a: cabc.Mapping[str, int], b: t.List[int]) -> None: ...",
        [(3, "IMM001")] * 2,
        id="module-attributes",
    ),
    pytest.param(
        "from collections.abc import Iterable\n"
        "def f(*, xs: Iterable[int]) -> None: ...",
        [(2, "IMM001")],
        id="iterable-param",
    ),
    pytest.param(
        "from collections.abc import Iterable\n"
        "def f() -> tuple[Iterable[int], ...]: ...",
        [(2, "IMM001")],
        id="iterable-nested-in-return",
    ),
    pytest.param(
        "from collections.abc import Iterable\nimport jax\n"
        "def unflatten(aux: None, children: Iterable[int]) -> int: ...\n"
        "def other(aux: None, children: Iterable[int]) -> int: ...\n"
        "jax.tree_util.register_pytree_node(int, flatten, other_unflatten)\n",
        [(3, "IMM001"), (4, "IMM001")],
        id="iterable-param-of-unregistered-function",
    ),
    pytest.param(
        "import jax\n"
        "def unflatten(aux: None, children: list[int]) -> int: ...\n"
        "jax.tree_util.register_pytree_with_keys(int, keyed, unflatten, flatten)\n",
        [(2, "IMM001")],
        id="list-param-of-pytree-callback",
    ),
    pytest.param(
        "from collections.abc import Iterable, Sequence\nimport jax\n"
        "def unflatten(aux: None, children: Sequence[int]) -> int: ...\n"
        "def nested(aux: None, children: tuple[Iterable[int], ...]) -> int: ...\n"
        "jax.tree_util.register_pytree_node(int, flatten, unflatten)\n"
        "jax.tree_util.register_pytree_node(str, flatten, nested)\n",
        [(3, "IMM001"), (4, "IMM001")],
        id="other-abstract-or-nested-iterable-of-pytree-callback",
    ),
    pytest.param(
        "from collections.abc import Iterable\nimport jax\n"
        "class C:\n"
        "    def unflatten(self, children: Iterable[int]) -> int: ...\n"
        "jax.tree_util.register_pytree_node(int, flatten, unflatten)\n",
        [(4, "IMM001")],
        id="iterable-param-of-method-named-like-a-callback",
    ),
    pytest.param(
        "from collections.abc import Iterator\n"
        "def f() -> Iterator[dict[str, int]]: ...",
        [(2, "IMM001")],
        id="iterator-yielding-dicts",
    ),
    pytest.param(
        "from collections.abc import Callable\n"
        "def f(*, g: Callable[..., dict[str, int]]) -> None: ...",
        [(2, "IMM001")],
        id="callable-result",
    ),
    pytest.param(
        "from collections.abc import Callable\n"
        "def f(*, g: Callable[[list[int]], int]) -> None: ...",
        [(2, "IMM001")],
        id="callable-argument",
    ),
    pytest.param(
        "def f(*, x: tuple[frozenset[int], 'list[str]']) -> None: ...",
        [(1, "IMM001")],
        id="nested-string",
    ),
    pytest.param(
        "from typing import Annotated\n"
        "def f(*, x: Annotated[dict[str, int], 'meta']) -> None: ...",
        [(2, "IMM001")],
        id="annotated",
    ),
    pytest.param(
        "def f[T](*, xs: list[T]) -> T: ...", [(1, "IMM001")], id="pep695-function"
    ),
    pytest.param(
        "def f[T: dict[str, int]](*, x: T) -> T: ...",
        [(1, "IMM001")],
        id="pep695-bound",
    ),
    pytest.param("type Rows = list[int]\n", [(1, "IMM002")], id="alias-statement"),
    pytest.param(
        "type Table[K] = frozendict[K, set[int]]\n",
        [(1, "IMM002")],
        id="alias-generic-nested",
    ),
    pytest.param(
        "from typing import TypeAlias\nRows: TypeAlias = 'dict[str, int]'\n",
        [(2, "IMM002")],
        id="alias-typealias",
    ),
    pytest.param("Rows = dict[str, int]\n", [(1, "IMM002")], id="alias-assignment"),
    pytest.param(
        "type Rows = list[int]\ndef f(*, rows: Rows) -> Rows: ...\n",
        [(1, "IMM002")],
        id="alias-uses-not-reported",
    ),
    pytest.param(
        "from dataclasses import dataclass, field\n@dataclass\nclass C:\n"
        "    x: frozendict[str, int] = field(default_factory=dict)\n",
        [(4, "IMM003")],
        id="default-factory",
    ),
    pytest.param(
        "from dataclasses import field\nfrom collections import defaultdict\n"
        "class C:\n    x: tuple[int, ...] = field(default_factory=lambda: [1])\n"
        "    y: tuple[int, ...] = field(default_factory=defaultdict)\n",
        [(4, "IMM003"), (5, "IMM003")],
        id="default-factory-lambda-and-collections",
    ),
    pytest.param(
        "class C:\n    x: tuple[int, ...] = []\n    y = {}\n",
        [(2, "IMM003"), (3, "IMM003")],
        id="mutable-literal-default",
    ),
    pytest.param(
        "_CACHE = {}\n_NAMES = []\n_SEEN = set()\n_ROWS = dict(a=1)\n",
        [(1, "IMM004"), (2, "IMM004"), (3, "IMM004"), (4, "IMM004")],
        id="module-state",
    ),
    pytest.param(
        "import weakref\nfrom collections import defaultdict\n"
        "_A = weakref.WeakValueDictionary()\n_B = defaultdict(list)\n"
        "_C = {k: 1 for k in 'ab'}\n",
        [(3, "IMM004"), (4, "IMM004"), (5, "IMM004")],
        id="module-state-constructors",
    ),
    pytest.param(
        "try:\n    _A = {}\nexcept ImportError:\n    _A = []\n",
        [(2, "IMM004"), (4, "IMM004")],
        id="module-state-in-block",
    ),
    pytest.param(
        "_CACHE: dict[str, int] = {}\n",
        [(1, "IMM004"), (1, "IMM001")],
        id="annotated-module-state",
    ),
    pytest.param(
        "from typing import TypedDict\nclass Row(TypedDict):\n"
        "    names: list[str]\n    table: dict[str, int]\n",
        [(2, "IMM005")],
        id="typed-dict",
    ),
    pytest.param(
        "import typing\nRow = typing.TypedDict('Row', {'a': int})\n",
        [(2, "IMM005")],
        id="typed-dict-functional",
    ),
    pytest.param(
        "from typing import TypedDict\nclass Base(TypedDict):\n    a: int\n"
        "class Row(Base, total=False):\n    b: dict[str, int]\n"
        "class Deeper(Row):\n    c: list[int]\n",
        [(2, "IMM005"), (4, "IMM005"), (6, "IMM005")],
        id="typed-dict-through-a-local-base",
    ),
    pytest.param(
        "from typing import cast as c\n\nv = c(tuple[int], [1])\n\n"
        "def helper() -> None:\n    from typing import Callable as c\n\n    del c\n",
        [(3, "IMM007")],
        id="nested-import-keeps-the-module-binding",
    ),
)

ALLOWED = (
    pytest.param(
        "def f(*, x: tuple[int, ...], y: frozenset[str], z: frozendict[str, int])"
        " -> tuple[frozendict[str, int], ...]: ...",
        id="immutable-control",
    ),
    pytest.param(
        "def f(*args: list[int], **kwargs: dict[str, int]) -> None: ...", id="varargs"
    ),
    pytest.param(
        "def f() -> None:\n    x: dict[str, int] = {}\n    y = []\n    del x, y\n",
        id="locals",
    ),
    pytest.param(
        "import numpy as np\ndef f(*, a: np.ndarray) -> np.ndarray: ...", id="ndarray"
    ),
    pytest.param("def f(*, kind: type[dict]) -> None: ...", id="type-of-dict"),
    pytest.param(
        "from typing import Literal\ndef f(*, kind: Literal['dict']) -> None: ...",
        id="literal",
    ),
    pytest.param(
        "from collections.abc import Iterable\ndef f() -> Iterable[int]: ...",
        id="iterable-return",
    ),
    pytest.param(
        "from collections.abc import Iterable\nimport jax\n"
        "def unflatten(aux: None, children: Iterable[int]) -> int: ...\n"
        "jax.tree_util.register_pytree_with_keys(int, keyed, unflatten, flatten)\n",
        id="iterable-param-of-pytree-callback",
    ),
    pytest.param(
        "from collections.abc import Iterable\nfrom functools import partial\n"
        "from jax.tree_util import register_pytree_node\n"
        "def unflatten(aux: None, children: Iterable[int], *, kind: str) -> int: ...\n"
        "def register() -> None:\n"
        "    register_pytree_node(int, flatten, partial(unflatten, kind='a'))\n",
        id="iterable-param-of-partial-pytree-callback",
    ),
    pytest.param(
        "from collections.abc import Iterator, Generator\n"
        "def f(*, it: Iterator[int]) -> Generator[int, None, None]: ...",
        id="iterator-generator",
    ),
    pytest.param("__all__ = ['f', 'g']\n", id="dunder-all"),
    pytest.param(
        "_NAMES = ('a',)\n_SET = frozenset({'a'})\n_MAP = frozendict({'a': 1})\n",
        id="immutable-module-state",
    ),
    pytest.param(
        "from dataclasses import dataclass, field\n@dataclass\nclass C:\n"
        "    x: frozendict[str, int] = field(default_factory=lambda: frozendict({}))\n"
        "    y: tuple[int, ...] = field(default_factory=tuple)\n",
        id="immutable-default-factory",
    ),
    pytest.param(
        "type Rows = tuple[int, ...]\nNames = frozenset[str]\n", id="immutable-alias"
    ),
    pytest.param(
        "from typing import NamedTuple\nclass P(NamedTuple):\n    x: tuple[int, ...]\n",
        id="named-tuple",
    ),
)


@pytest.mark.parametrize(("text", "expected"), REFUSED)
def test_refused_construct_is_reported(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str]]
) -> None:
    """Each refused construct is reported once per offending annotation or value."""
    assert _summarize(_violations(tmp_path=tmp_path, text=text)) == expected


@pytest.mark.parametrize("text", ALLOWED)
def test_allowed_construct_passes(*, tmp_path: Path, text: str) -> None:
    """Immutable annotations, locals and the exempt positions report nothing."""
    assert _violations(tmp_path=tmp_path, text=text) == ()


CAST = "from typing import cast\n"

CASTS = (
    pytest.param(
        CAST + "def f() -> None:\n    x = cast(frozendict[str, int], {})\n",
        [(3, "IMM007")],
        id="display-in-function",
    ),
    pytest.param(
        CAST + "x = cast('tuple[int, ...]', [1, 2])\n",
        [(2, "IMM007")],
        id="string-target-list",
    ),
    pytest.param(
        CAST + "x = cast(frozenset[int], {i for i in range(3)})\n",
        [(2, "IMM007")],
        id="set-comprehension",
    ),
    pytest.param(
        CAST + "x = cast(tuple[int, ...], [i for i in range(3)])\n",
        [(2, "IMM007")],
        id="list-comprehension",
    ),
    pytest.param(
        CAST + "x = cast(frozendict[str, int], {k: 1 for k in 'ab'})\n",
        [(2, "IMM007")],
        id="dict-comprehension",
    ),
    pytest.param(
        "from collections import defaultdict\n" + CAST + "x = cast(\n"
        "    frozendict[str, list[int]],\n    defaultdict(list),\n)\n",
        [(3, "IMM007")],
        id="multi-line-constructor",
    ),
    pytest.param(
        CAST + "x = cast(tuple[int, ...] | None, list(range(3)))\n",
        [(2, "IMM007")],
        id="union-target-constructor",
    ),
    pytest.param(
        "from typing import cast as c\nx = c(frozendict[str, int], dict(a=1))\n",
        [(2, "IMM007")],
        id="aliased-import",
    ),
    pytest.param(
        "import typing\nx = typing.cast(frozenset[int], set())\n",
        [(2, "IMM007")],
        id="module-attribute",
    ),
    pytest.param(
        CAST + "def f(*, y: int) -> None:\n    x = cast(frozendict[str, int], y)\n",
        [(3, "IMM008")],
        id="opaque-value",
    ),
    pytest.param(
        CAST + "x = cast('Callable[..., frozendict[str, X]]', g)\n",
        [(2, "IMM008")],
        id="nested-string-target",
    ),
    pytest.param(
        CAST + "x = cast(\n    tuple[int, ...],\n    g(),\n)\n",
        [(2, "IMM008")],
        id="multi-line-opaque",
    ),
    pytest.param(
        "import typing as t\nx = t.cast(typ='tuple[int]', val=g())\n",
        [(2, "IMM008")],
        id="keyword-arguments",
    ),
)

UNREPORTED_CASTS = (
    pytest.param(CAST + "x = cast(int, {})\n", id="target-without-immutable"),
    pytest.param(
        "def cast(t: int, v: int) -> int:\n    return v\n"
        "x = cast(frozendict[str, int], {})\n",
        id="local-cast",
    ),
    pytest.param(
        "from mylib import cast\nx = cast(frozendict[str, int], {})\n",
        id="foreign-cast",
    ),
)


@pytest.mark.parametrize(("text", "expected"), CASTS)
def test_cast_to_immutable_type_is_reported(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str]]
) -> None:
    """A cast to a frozendict, tuple or frozenset is reported where it starts."""
    assert _summarize(_violations(tmp_path=tmp_path, text=text)) == expected


@pytest.mark.parametrize("text", UNREPORTED_CASTS)
def test_other_cast_is_not_reported(*, tmp_path: Path, text: str) -> None:
    """A cast to another type, or a `cast` that is not typing's, reports nothing."""
    assert _violations(tmp_path=tmp_path, text=text) == ()


REASONED_CAST_NOQA = (
    CAST + "x = cast(tuple[int, ...], g())  # noqa: IMM008 - g returns a tuple\n",
    CAST + "x = cast(tuple[int, ...], [1])  # noqa: IMM007 - deliberate\n",
)


@pytest.mark.parametrize("text", REASONED_CAST_NOQA)
def test_cast_noqa_with_reason_silences(*, tmp_path: Path, text: str) -> None:
    """A reasoned noqa on the line where the cast starts silences it."""
    assert _violations(tmp_path=tmp_path, text=text) == ()


def test_cast_noqa_without_reason_keeps_the_finding(tmp_path: Path) -> None:
    """A cast noqa without a reason suppresses nothing."""
    text = CAST + "x = cast(tuple[int, ...], g())  # noqa: IMM008\n"

    (violation,) = _violations(tmp_path=tmp_path, text=text)

    assert (violation.code, violation.message.endswith("needs a reason")) == (
        "IMM008",
        True,
    )


def test_unused_cast_noqa_is_reported(tmp_path: Path) -> None:
    """A noqa naming a cast code on a line without that finding is an error."""
    text = CAST + "x = cast(int, g())  # noqa: IMM008 - stale\n"

    assert _summarize(_violations(tmp_path=tmp_path, text=text)) == [(2, "IMM006")]


METHOD = "class C:\n    def __init__(self) -> None:\n"

INSTANCE_ATTRIBUTES = (
    pytest.param(METHOD + "        self.x = {}\n", [(3, "IMM009")], id="dict"),
    pytest.param(
        METHOD + "        self.x = [i for i in range(3)]\n",
        [(3, "IMM009")],
        id="list-comprehension",
    ),
    pytest.param(
        "from collections import defaultdict\n"
        + METHOD
        + "        self.x = defaultdict(list)\n",
        [(4, "IMM009")],
        id="constructor",
    ),
    pytest.param(
        METHOD + "        self.x = self.y = set()\n",
        [(3, "IMM009"), (3, "IMM009")],
        id="chained",
    ),
    pytest.param(
        "class C:\n    @classmethod\n    def make(cls) -> None:\n        cls.x = []\n",
        [(4, "IMM009")],
        id="classmethod",
    ),
)

INSTANCE_ATTRIBUTES_ALLOWED = (
    pytest.param(METHOD + "        self.x = ()\n", id="tuple"),
    pytest.param(METHOD + "        x = {}\n        del x\n", id="local"),
    pytest.param("def f(obj: C) -> None:\n    obj.x = {}\n", id="function"),
    pytest.param(
        "class C:\n    @staticmethod\n    def f(obj: C) -> None:\n        obj.x = {}\n",
        id="staticmethod",
    ),
    pytest.param(
        METHOD + "        def g() -> None:\n            self.x = {}\n",
        id="nested-function",
    ),
)

CONTEXT_VARIABLES = (
    pytest.param(
        "from contextvars import ContextVar\n_V = ContextVar('v', default=None)\n",
        [(2, "IMM010")],
        id="unannotated",
    ),
    pytest.param(
        "import contextvars\n_V = contextvars.ContextVar('v')\n",
        [(2, "IMM010")],
        id="module-attribute",
    ),
    pytest.param(
        "from contextvars import ContextVar\n_V = ContextVar[dict[str, int]]('v')\n",
        [(2, "IMM001")],
        id="subscripted-mutable",
    ),
    pytest.param(
        "from contextvars import ContextVar\n"
        "_V: ContextVar[list[int]] = ContextVar('v')\n",
        [(2, "IMM001")],
        id="annotated-mutable",
    ),
)

CONTEXT_VARIABLES_ALLOWED = (
    pytest.param(
        "from contextvars import ContextVar\n"
        "_V = ContextVar[tuple[int, ...] | None]('v', default=None)\n",
        id="subscripted",
    ),
    pytest.param(
        "from contextvars import ContextVar\n"
        "_V: ContextVar[frozendict[str, int]] = ContextVar('v')\n",
        id="annotated",
    ),
    pytest.param(
        "from contextvars import ContextVar\n"
        "def f() -> None:\n    v = ContextVar('v')\n    del v\n",
        id="local",
    ),
)

NUMPY = "import numpy as np\nimport numpy.typing as npt\n"

STORED_ARRAYS = (
    pytest.param(NUMPY + "class C:\n    a: np.ndarray\n", [(4, "IMM011")], id="np"),
    pytest.param(
        "import numpy\nclass C:\n    def __init__(self, a: numpy.ndarray) -> None:\n"
        "        self.a: numpy.ndarray = a\n",
        [(4, "IMM011")],
        id="self-attribute",
    ),
    pytest.param(
        NUMPY + "from dataclasses import dataclass\n@dataclass(frozen=True)\n"
        "class C:\n    a: npt.NDArray[np.float64] | None\n",
        [(6, "IMM011")],
        id="frozen-dataclass-ndarray",
    ),
    pytest.param(
        "from _lcm.typing import HostArray\nclass C:\n    a: 'HostArray'\n",
        [(3, "IMM011")],
        id="host-array-string",
    ),
    pytest.param(
        NUMPY + "from jaxtyping import Float\nclass C:\n"
        "    a: Float[np.ndarray, 'n']\n",
        [(5, "IMM011")],
        id="jaxtyping",
    ),
    pytest.param(
        NUMPY + "type Grid = npt.NDArray[np.float64]\ntype Grids = tuple[Grid, ...]\n"
        "class C:\n    g: Grids\n",
        [(6, "IMM011")],
        id="local-alias-of-alias",
    ),
    pytest.param(
        NUMPY + "class C:\n    a: dict[str, np.ndarray]\n",
        [(4, "IMM001"), (4, "IMM011")],
        id="also-a-container",
    ),
)

STORED_ARRAYS_ALLOWED = (
    pytest.param(
        "from _lcm.typing import ReadOnlyHostArray\nclass C:\n"
        "    a: ReadOnlyHostArray\n",
        id="read-only",
    ),
    pytest.param(
        "from _lcm.typing import ReadOnlyHostArray\n"
        "type Grid = ReadOnlyHostArray | None\nclass C:\n    a: Grid\n",
        id="alias-on-read-only",
    ),
    pytest.param(
        "from _lcm.typing import ArtifactPayload, PytreeValue\nclass C:\n"
        "    a: PytreeValue\n    b: ArtifactPayload\n",
        id="engine-tree-alias-with-read-only-array-arms",
    ),
    pytest.param(
        "import jax\nfrom jaxtyping import Array, Float\nclass C:\n"
        "    a: jax.Array\n    b: Float[Array, 'n']\n",
        id="jax",
    ),
    pytest.param(
        NUMPY + "def f(*, a: np.ndarray) -> npt.NDArray[np.float64]: ...\n",
        id="parameter-and-return",
    ),
    pytest.param(
        NUMPY + "from collections.abc import Callable\n"
        "type Builder = Callable[..., np.ndarray]\nclass C:\n    f: Builder\n"
        "    g: Callable[[np.ndarray], np.ndarray]\n",
        id="stored-function",
    ),
)

CACHED_ARRAYS = (
    pytest.param(
        NUMPY + "import functools\n@functools.cache\ndef f() -> np.ndarray: ...\n",
        [(5, "IMM012")],
        id="cache",
    ),
    pytest.param(
        NUMPY + "from functools import lru_cache\n@lru_cache(maxsize=4)\n"
        "def f() -> npt.NDArray[np.float64]: ...\n",
        [(5, "IMM012")],
        id="lru-cache-call",
    ),
    pytest.param(
        NUMPY + "from functools import lru_cache\n@lru_cache\n"
        "def f() -> np.ndarray | None: ...\n",
        [(5, "IMM012")],
        id="lru-cache-bare",
    ),
    pytest.param(
        "import functools\nfrom _lcm.typing import HostArray\nclass C:\n"
        "    @functools.cached_property\n    def a(self) -> HostArray: ...\n",
        [(5, "IMM012")],
        id="cached-property",
    ),
)

CACHED_ARRAYS_ALLOWED = (
    pytest.param(
        "import functools\nfrom _lcm.typing import ReadOnlyHostArray\n"
        "@functools.cache\ndef f() -> ReadOnlyHostArray: ...\n",
        id="read-only",
    ),
    pytest.param(NUMPY + "def f() -> np.ndarray: ...\n", id="uncached"),
)


@pytest.mark.parametrize(("text", "expected"), INSTANCE_ATTRIBUTES)
def test_unannotated_mutable_instance_attribute_is_reported(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str]]
) -> None:
    """`self.x = <mutable container>` in a method is reported."""
    assert _summarize(_violations(tmp_path=tmp_path, text=text)) == expected


@pytest.mark.parametrize("text", INSTANCE_ATTRIBUTES_ALLOWED)
def test_other_attribute_assignment_passes(*, tmp_path: Path, text: str) -> None:
    """Immutable values, locals and non-method assignments report nothing."""
    assert _violations(tmp_path=tmp_path, text=text) == ()


@pytest.mark.parametrize(("text", "expected"), CONTEXT_VARIABLES)
def test_module_context_variable_needs_its_type(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str]]
) -> None:
    """A module `ContextVar` without its type is reported; a typed one is checked."""
    assert _summarize(_violations(tmp_path=tmp_path, text=text)) == expected


@pytest.mark.parametrize("text", CONTEXT_VARIABLES_ALLOWED)
def test_typed_context_variable_passes(*, tmp_path: Path, text: str) -> None:
    """A `ContextVar` typed with an immutable value, or a local one, passes."""
    assert _violations(tmp_path=tmp_path, text=text) == ()


@pytest.mark.parametrize(("text", "expected"), STORED_ARRAYS)
def test_stored_writable_array_is_reported(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str]]
) -> None:
    """An attribute typed as a writable NumPy array is reported."""
    assert _summarize(_violations(tmp_path=tmp_path, text=text)) == expected


@pytest.mark.parametrize("text", STORED_ARRAYS_ALLOWED)
def test_read_only_jax_or_passed_array_passes(*, tmp_path: Path, text: str) -> None:
    """Read-only and JAX arrays, parameters and plain returns report nothing."""
    assert _violations(tmp_path=tmp_path, text=text) == ()


@pytest.mark.parametrize(("text", "expected"), CACHED_ARRAYS)
def test_cached_writable_array_is_reported(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str]]
) -> None:
    """A cached function that returns a writable NumPy array is reported."""
    assert _summarize(_violations(tmp_path=tmp_path, text=text)) == expected


@pytest.mark.parametrize("text", CACHED_ARRAYS_ALLOWED)
def test_cached_read_only_or_uncached_array_passes(
    *, tmp_path: Path, text: str
) -> None:
    """A cached read-only array and an uncached writable one report nothing."""
    assert _violations(tmp_path=tmp_path, text=text) == ()


def test_engine_array_aliases_match_the_engine_typing_module() -> None:
    """The fixed engine alias list is what `_lcm/typing.py` defines today."""
    source = (Path(__file__).parents[2] / "src/_lcm/typing.py").read_text()

    assert writable_array_names(source=source) == WRITABLE_ARRAY_NAMES


_CHECKED_IMPORTS = (
    "from collections.abc import Mapping\nfrom typing import Annotated, TypeVar\n"
    "from beartype.vale import Is, IsInstance\n"
)


@pytest.mark.parametrize(
    ("definition", "expected"),
    [
        pytest.param(
            CHECKED_FROZENDICT_ALIAS,
            [(4, "IMM002")],
            id="the-checked-frozendict-alias-outside-its-module",
        ),
        pytest.param(
            "LooseDict = Annotated[Mapping[_K, _V], IsInstance[frozendict]]",
            [(4, "IMM002")],
            id="another-name",
        ),
        pytest.param(
            "CheckedFrozenDict = Annotated[Mapping[_K, _V], IsInstance[dict]]",
            [(4, "IMM002")],
            id="another-container",
        ),
        pytest.param(
            "CheckedFrozenDict = Annotated[Mapping[_K, _V], Is[bool]]",
            [(4, "IMM002")],
            id="another-validator",
        ),
        pytest.param(
            "type CheckedFrozenDict[K, V] = Annotated[Mapping[K, V], "
            "IsInstance[frozendict]]",
            [(4, "IMM002")],
            id="a-type-statement",
        ),
    ],
)
def test_only_the_exact_checked_frozendict_alias_may_name_mapping(
    *, tmp_path: Path, definition: str, expected: list[tuple[int, str]]
) -> None:
    """The entry-checking alias passes; any other `Mapping` alias is reported."""
    text = f"{_CHECKED_IMPORTS}{definition}\n"

    assert _summarize(_violations(tmp_path=tmp_path, text=text)) == expected


def test_the_checked_frozendict_alias_is_defined_in_the_engine_typing_module() -> None:
    """The exempt spelling is the one `_lcm/typing.py` defines."""
    source = (Path(__file__).parents[2] / "src/_lcm/typing.py").read_text()

    assert f"\n    {CHECKED_FROZENDICT_ALIAS}\n" in source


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
_CHECKED_FROZENDICT_LINE = 11


def test_the_sanctioned_definition_passes_only_where_it_belongs(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guarded definition passes in its module; renamed `Mapping` there fails."""
    path = tmp_path / "typing.py"
    monkeypatch.setattr(
        precise_annotations, "CHECKED_FROZENDICT_MODULE", path.resolve()
    )
    path.write_text(_CHECKED_FROZENDICT_MODULE_TEXT)
    assert find_boundary_violations(paths=[path]) == ()

    path.write_text(
        _CHECKED_FROZENDICT_MODULE_TEXT.replace(
            "import Mapping\n", "import MutableMapping as Mapping\n"
        )
    )

    assert _summarize(find_boundary_violations(paths=[path])) == [
        (_CHECKED_FROZENDICT_LINE, "IMM002")
    ]


def test_the_engine_typing_module_passes_only_through_the_sanction(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_lcm/typing.py` passes; sanction another module and its alias is reported."""
    lines = CHECKED_FROZENDICT_MODULE.read_text().splitlines()
    line = lines.index(f"    {CHECKED_FROZENDICT_ALIAS}") + 1
    assert find_boundary_violations(paths=[CHECKED_FROZENDICT_MODULE]) == ()

    monkeypatch.setattr(
        precise_annotations, "CHECKED_FROZENDICT_MODULE", tmp_path / "typing.py"
    )

    assert _summarize(find_boundary_violations(paths=[CHECKED_FROZENDICT_MODULE])) == [
        (line, "IMM002")
    ]


def test_noqa_with_reason_silences_the_finding(tmp_path: Path) -> None:
    """`# noqa: IMMxxx - <reason>` on the reported line silences that code."""
    text = "_CACHE = {}  # noqa: IMM004 - filled under a lock by `register`\n"

    assert _violations(tmp_path=tmp_path, text=text) == ()


def test_noqa_without_reason_keeps_the_finding_and_asks_for_one(
    tmp_path: Path,
) -> None:
    """A `# noqa: IMMxxx` without a reason suppresses nothing."""
    (violation,) = _violations(tmp_path=tmp_path, text="_CACHE = {}  # noqa: IMM004\n")

    assert (violation.code, violation.message.endswith("needs a reason")) == (
        "IMM004",
        True,
    )


def test_noqa_on_another_line_does_not_silence(tmp_path: Path) -> None:
    """Only the reported line carries the suppression."""
    text = (
        "def f(\n    *, x: dict[str, int]\n) -> None:  # noqa: IMM001 - wrong line\n"
        "    ...\n"
    )

    assert _summarize(_violations(tmp_path=tmp_path, text=text)) == [
        (2, "IMM001"),
        (3, "IMM006"),
    ]


def test_unused_noqa_is_reported(tmp_path: Path) -> None:
    """A `# noqa` naming an IMM code that its line does not report is an error."""
    text = "_NAMES = ('a',)  # noqa: IMM004 - stale\n"

    assert _summarize(_violations(tmp_path=tmp_path, text=text)) == [(1, "IMM006")]


DATACLASS = "from dataclasses import dataclass, field\n"
ABCS = "from collections.abc import Mapping, Sequence\n"

PUBLIC_INPUTS = (
    pytest.param(
        ABCS + "def f(*, a: dict[str, int], b: Mapping[str, int]) -> None: ...\n",
        id="public-function-params",
    ),
    pytest.param(
        ABCS + "class C:\n"
        "    def __init__(self, a: list[int], b: Sequence[int]) -> None: ...\n"
        "    def run(self, *, c: set[int]) -> None: ...\n",
        id="public-method-and-init-params",
    ),
    pytest.param(
        DATACLASS + ABCS + "@dataclass(frozen=True)\n"
        "class C:\n    a: Mapping[str, int]\n    b: Sequence[int] = ()\n",
        id="public-dataclass-abstract-init-fields",
    ),
    pytest.param(
        DATACLASS + "import numpy as np\n@dataclass(frozen=True)\n"
        "class C:\n    a: np.ndarray\n",
        id="public-dataclass-writable-array-init-field",
    ),
    pytest.param(
        ABCS + "from collections.abc import Set as AbstractSet\n"
        "type UserInput = Mapping[str, int] | AbstractSet[int]\n",
        id="public-alias-abstract",
    ),
)

PUBLIC_MODULE_STILL_CHECKED = (
    pytest.param(
        "def f() -> dict[str, int]: ...\n", [(1, "IMM001")], id="public-return"
    ),
    pytest.param(
        ABCS + "class C:\n    def get(self) -> Mapping[str, int]: ...\n",
        [(3, "IMM001")],
        id="public-method-return",
    ),
    pytest.param(
        ABCS + "def _f(*, a: Mapping[str, int]) -> None: ...\n",
        [(2, "IMM001")],
        id="private-function-param",
    ),
    pytest.param(
        ABCS + "class _C:\n    def run(self, *, a: Mapping[str, int]) -> None: ...\n",
        [(3, "IMM001")],
        id="param-of-method-of-private-class",
    ),
    pytest.param(
        ABCS + "def f() -> None:\n    def g(*, a: Mapping[str, int]) -> None: ...\n",
        [(3, "IMM001")],
        id="param-of-nested-function",
    ),
    pytest.param(
        DATACLASS + "@dataclass(frozen=True)\nclass C:\n    a: dict[str, int]\n",
        [(4, "IMM001")],
        id="public-dataclass-mutable-field",
    ),
    pytest.param(
        DATACLASS + ABCS + "@dataclass(frozen=True)\nclass C:\n"
        "    a: Mapping[str, int] = field(init=False)\n",
        [(5, "IMM001")],
        id="public-dataclass-non-init-field",
    ),
    pytest.param(
        DATACLASS + ABCS + "@dataclass(frozen=True)\nclass C:\n"
        "    _a: Mapping[str, int]\n",
        [(5, "IMM001")],
        id="public-dataclass-private-field",
    ),
    pytest.param(
        ABCS + "class C:\n    a: Mapping[str, int]\n",
        [(3, "IMM001")],
        id="plain-class-attribute",
    ),
    pytest.param(
        "import numpy as np\nclass C:\n    a: np.ndarray\n",
        [(3, "IMM011")],
        id="plain-class-writable-array",
    ),
    pytest.param(
        "type UserInput = dict[str, int]\n", [(1, "IMM002")], id="mutable-alias"
    ),
    pytest.param(
        ABCS + "type _Input = Mapping[str, int]\n", [(2, "IMM002")], id="private-alias"
    ),
    pytest.param(
        ABCS + "X: Mapping[str, int] = frozendict()\n",
        [(2, "IMM001")],
        id="module-variable",
    ),
)


@pytest.mark.parametrize("text", PUBLIC_INPUTS)
def test_public_input_in_a_public_lcm_module_passes(
    *, tmp_path: Path, text: str
) -> None:
    """A public `src/lcm` module may type its public inputs as callers pass them."""
    source = _write_module(tmp_path=tmp_path, parts=("src", "lcm", "public.py"))
    source.write_text(text)

    assert find_boundary_violations(repository_root=tmp_path, paths=[source]) == ()


@pytest.mark.parametrize("text", PUBLIC_INPUTS)
def test_public_input_rule_does_not_reach_private_or_engine_modules(
    *, tmp_path: Path, text: str
) -> None:
    """A private module of `src/lcm`, and every `src/_lcm` module, get no exemption."""
    sources = tuple(
        _write_module(tmp_path=tmp_path, parts=parts)
        for parts in (
            ("src", "lcm", "_private.py"),
            ("src", "lcm", "_package", "public.py"),
            ("src", "_lcm", "public.py"),
        )
    )
    for source in sources:
        source.write_text(text)

    assert all(
        find_boundary_violations(repository_root=tmp_path, paths=[source])
        for source in sources
    )


@pytest.mark.parametrize(("text", "expected"), PUBLIC_MODULE_STILL_CHECKED)
def test_a_public_lcm_module_is_checked_outside_its_public_inputs(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str]]
) -> None:
    """Returns, private callables and other attributes are checked as in the engine."""
    source = _write_module(tmp_path=tmp_path, parts=("src", "lcm", "public.py"))
    source.write_text(text)

    assert (
        _summarize(find_boundary_violations(repository_root=tmp_path, paths=[source]))
        == expected
    )


@pytest.mark.parametrize(
    ("parts", "public"),
    [
        (("src", "lcm", "model.py"), True),
        (("src", "lcm", "__init__.py"), True),
        (("src", "lcm", "sub", "__init__.py"), True),
        (("tests", "src", "lcm", "sub", "__init__.py"), False),
        (("src", "lcm", "_compilation_cache.py"), False),
        (("src", "lcm", "_solver_api", "authority.py"), False),
        (("src", "lcm", "_solver_api", "__init__.py"), False),
        (("src", "_lcm", "model.py"), False),
        (("lcm", "model.py"), False),
        (("tests", "lcm", "model.py"), False),
    ],
)
def test_public_module_is_a_module_of_src_lcm_without_private_parts(
    *, parts: tuple[str, ...], public: bool
) -> None:
    """Only a path below `src/lcm` with no underscore part is a public module."""
    assert is_public_module(Path(*parts)) is public


ENGINE = ("src", "_lcm", "module.py")
METHOD_F = "class C:\n    def f(self) -> None:\n"
CONTEXT_VAR = (
    "from contextvars import ContextVar\n_V: ContextVar[int] = ContextVar('v')\n"
)

REBINDINGS = (
    pytest.param(METHOD_F + "        self.x = 1\n", [(3, "IMM013")], id="method"),
    pytest.param(METHOD_F + "        self.n += 1\n", [(3, "IMM013")], id="augmented"),
    pytest.param(
        METHOD_F + "        self.x: int = 1\n", [(3, "IMM013")], id="annotated"
    ),
    pytest.param(
        METHOD_F + "        self.a, b = 1, 2\n", [(3, "IMM013")], id="unpacked"
    ),
    pytest.param(METHOD_F + "        del self.x\n", [(3, "IMM013")], id="delete"),
    pytest.param(
        METHOD_F + "        for self.i in range(3):\n            pass\n",
        [(3, "IMM013")],
        id="loop-target",
    ),
    pytest.param("def f(*, o: C) -> None:\n    o.x = 1\n", [(2, "IMM013")], id="other"),
    pytest.param("f.marker = True\n", [(1, "IMM013")], id="module-level"),
    pytest.param(
        METHOD_F + "        object.__setattr__(self, 'x', 1)\n",
        [(3, "IMM013")],
        id="object-setattr",
    ),
    pytest.param(
        "def f(*, o: C) -> None:\n    setattr(o, 'x', 1)\n    delattr(o, 'y')\n",
        [(2, "IMM013"), (3, "IMM013")],
        id="setattr-delattr",
    ),
    pytest.param(
        METHOD_F + "        super().__setattr__('x', 1)\n",
        [(3, "IMM013")],
        id="super-setattr",
    ),
    pytest.param(
        METHOD + "        self.a.b = 1\n", [(3, "IMM013")], id="init-member-object"
    ),
    pytest.param(
        "class C:\n    def __init__(self, other: C) -> None:\n        other.x = 1\n",
        [(3, "IMM013")],
        id="init-other-object",
    ),
    pytest.param(
        METHOD + "        def g() -> None:\n            self.x = 1\n",
        [(4, "IMM013")],
        id="closure-in-init",
    ),
    pytest.param(
        "class C:\n    @classmethod\n    def make(cls) -> C:\n"
        "        made = cls()\n        made.x = 1\n        return made\n",
        [(5, "IMM013")],
        id="after-construction-in-classmethod",
    ),
    pytest.param(
        "class C:\n    @classmethod\n    def reset(cls) -> None:\n        cls.x = 1\n",
        [(4, "IMM013")],
        id="class-attribute",
    ),
    pytest.param(
        "def f(*, a: A) -> None:\n    a.flags.writeable = True\n",
        [(2, "IMM013")],
        id="array-made-writable",
    ),
    pytest.param(
        "class SharedCache:\n    def put(self) -> None:\n        self._entries = 1\n",
        [(3, "IMM013")],
        id="shared-cache-outside-its-module",
    ),
    pytest.param(
        "class C:\n    def _initial(self) -> None:\n        self.x = 1\n",
        [(3, "IMM013")],
        id="name-that-is-not-a-constructor-helper",
    ),
    pytest.param(
        "class C:\n    def __init__(self) -> None:\n        self._init_x()\n"
        "    def f(self) -> None:\n        self._init_x()\n"
        "    def _init_x(self) -> None:\n        self.x = 1\n"
        "    def _init_unused(self) -> None:\n        self.y = 1\n",
        [(7, "IMM013"), (9, "IMM013")],
        id="init-helper-called-outside-a-constructor-or-never",
    ),
    pytest.param(
        "def _init_grid(*, grid: C, n: int) -> None:\n"
        "    object.__setattr__(grid, 'n', n)\n",
        [(2, "IMM013")],
        id="module-level-init-helper",
    ),
    pytest.param(
        "import copy\ndef f(*, o: C) -> C:\n    copy.copy(o).x = 1\n    other = o\n"
        "    other.y = 1\n    return o\n",
        [(3, "IMM013"), (5, "IMM013")],
        id="copy-not-bound-or-alias",
    ),
    pytest.param(
        "class C:\n    def __init__(self) -> None:\n        self._init_x()\n"
        "    def _init_x(self) -> None:\n        self.x = 1\n"
        "def rebuild(*, c: C) -> None:\n    c._init_x()\n",
        [(5, "IMM013")],
        id="init-helper-called-outside-the-class",
    ),
    pytest.param(
        "import functools\nclass C:\n    @functools.cached_property\n"
        "    def x(self) -> int:\n        return 1\n",
        [(3, "IMM016")],
        id="cached-property",
    ),
    pytest.param(
        "from functools import cached_property\nclass C:\n    @cached_property\n"
        "    def x(self) -> int:\n        return 1\n",
        [(3, "IMM016")],
        id="cached-property-imported",
    ),
    pytest.param(
        "_N = 0\ndef f() -> None:\n    global _N\n    _N = 1\n",
        [(3, "IMM014")],
        id="global",
    ),
    pytest.param(
        "def f() -> int:\n    n = 0\n    def g() -> None:\n"
        "        nonlocal n\n        n += 1\n    g()\n    return n\n",
        [(4, "IMM014")],
        id="nonlocal-counter",
    ),
    pytest.param(
        CONTEXT_VAR + "def f() -> None:\n    _V.set(1)\n",
        [(4, "IMM015")],
        id="context-variable-set",
    ),
    pytest.param(
        "import contextvars\n"
        "_V: contextvars.ContextVar[int] = contextvars.ContextVar('v')\n"
        "def f() -> None:\n    token = _V.set(1)\n    _V.reset(token)\n",
        [(4, "IMM015")],
        id="context-variable-set-through-module",
    ),
    pytest.param(
        "import copy\ndef touch(*, x: C, private: bool) -> None:\n"
        "    if private:\n        x = copy.copy(x)\n    x.value = 1\n",
        [(5, "IMM013")],
        id="copy-on-one-branch-only",
    ),
    pytest.param(
        "import copy\ndef f(*, x: C) -> C:\n    x.value = 1\n"
        "    x = copy.copy(x)\n    return x\n",
        [(3, "IMM013")],
        id="write-before-the-copy",
    ),
    pytest.param(
        "import copy\ndef f(*, x: C) -> None:\n    y = copy.copy(x)\n"
        "    y = x\n    y.value = 1\n",
        [(5, "IMM013")],
        id="write-after-rebinding-to-the-original",
    ),
    pytest.param(
        "import copy\ndef f(*, x: C, c: bool) -> None:\n    y = copy.copy(x)\n"
        "    if c:\n        y = x\n    y.value = 1\n",
        [(6, "IMM013")],
        id="write-after-conditional-rebinding",
    ),
    pytest.param(
        "import jax\n_N = 0\n"
        "def unflatten(aux: None, children: tuple[int]) -> C:\n"
        "    global _N\n    _N = 1\n    return C()\n"
        "jax.tree_util.register_pytree_node(C, flatten, unflatten)\n",
        [(4, "IMM014")],
        id="global-in-a-pytree-callback",
    ),
)

REBINDINGS_ALLOWED = (
    pytest.param(METHOD + "        self.x = 1\n        self.n += 1\n", id="init"),
    pytest.param(
        "class C:\n    def __post_init__(self) -> None:\n"
        "        object.__setattr__(self, 'x', 1)\n",
        id="post-init",
    ),
    pytest.param(
        "class C:\n    def __setstate__(self, state: tuple[int]) -> None:\n"
        "        (self.x,) = state\n",
        id="setstate",
    ),
    pytest.param(
        "class C:\n    def __new__(cls) -> C:\n        made = super().__new__(cls)\n"
        "        made.x = 1\n        return made\n",
        id="new",
    ),
    pytest.param(
        "class C:\n    @classmethod\n    def make(cls) -> C:\n"
        "        made = object.__new__(cls)\n"
        "        object.__setattr__(made, 'x', 1)\n        return made\n",
        id="classmethod-constructor",
    ),
    pytest.param(
        "def make() -> Callable[[], int]:\n    def g() -> int:\n        return 1\n"
        "    g.marker = True\n    setattr(g, 'other', 1)\n    return g\n",
        id="fresh-function-marked",
    ),
    pytest.param(
        "import jax\ndef unflatten(aux: None, children: tuple[int]) -> C:\n"
        "    made = C.__new__(C)\n    made.x = children[0]\n    return made\n"
        "def other(aux: None, children: tuple[int]) -> C:\n"
        "    made = C()\n    made.x = children[0]\n    return made\n"
        "jax.tree_util.register_pytree_node(C, flatten, other)\n",
        id="pytree-callbacks",
    ),
    pytest.param(
        "class C:\n    def __init__(self, *, v: int) -> None:\n"
        "        self._init_from_values(v=v)\n"
        "    def __post_init__(self) -> None:\n        self._init_rest()\n"
        "    def _init_from_values(self, *, v: int) -> None:\n"
        "        self.v = v\n"
        "    def _init_rest(self) -> None:\n        object.__setattr__(self, 'w', 1)\n",
        id="constructor-helpers-called-only-by-constructors",
    ),
    pytest.param(
        "class A:\n    def __init__(self) -> None:\n        self._init_x()\n"
        "    def _init_x(self) -> None:\n        self.x = 1\n"
        "class B:\n    def __post_init__(self) -> None:\n        self._init_x()\n"
        "    def _init_x(self) -> None:\n        self.y = 1\n",
        id="two-classes-with-one-helper-name",
    ),
    pytest.param(
        "import functools\nclass C:\n    @functools.cache\n"
        "    def x(self) -> int:\n        return 1\n    @property\n"
        "    def y(self) -> int:\n        return 1\n",
        id="cache-and-property",
    ),
    pytest.param(
        "import copy\n"
        "def f(*, o: C) -> tuple[C, C]:\n"
        "    a = copy.copy(o)\n    object.__setattr__(a, 'x', 1)\n"
        "    b = o.copy()\n    b.x = 1\n    return a, b\n",
        id="fresh-copy",
    ),
    pytest.param(
        "import copy\ndef f(*, o: C, c: bool) -> C:\n    a = copy.copy(o)\n"
        "    if c:\n        a.x = 1\n    a.y = 2\n    return a\n",
        id="fresh-copy-written-in-a-later-block",
    ),
    pytest.param(
        "def f(*, target: Callable[..., int], error: Exception) -> None:\n"
        "    target.__signature__ = None\n    target.__name__ = 'g'\n"
        "    error.__cause__ = None\n",
        id="python-metadata-dunders",
    ),
    pytest.param(
        "def f(*, a: A) -> None:\n    a.flags.writeable = False\n",
        id="array-frozen",
    ),
    pytest.param(
        "def f(*, o: C) -> None:\n    o.items[0] = 1\n    x = o.x\n", id="read-or-item"
    ),
    pytest.param(
        CONTEXT_VAR + "def f() -> int:\n    return _V.get()\n", id="context-get"
    ),
    pytest.param(
        "def f(*, s: S) -> None:\n    s.set(1)\n", id="set-method-of-other-object"
    ),
)


@pytest.mark.parametrize(("text", "expected"), REBINDINGS)
def test_state_rebound_after_construction_in_the_engine_is_reported(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str]]
) -> None:
    """An attribute, global or context variable rebound after construction."""
    source = _write_module(tmp_path=tmp_path, parts=ENGINE)
    source.write_text(text)

    assert _summarize(find_boundary_violations(paths=[source])) == expected


@pytest.mark.parametrize("parts", [ENGINE, ("src", "lcm", "public.py")])
@pytest.mark.parametrize("text", REBINDINGS_ALLOWED)
def test_construction_and_exempt_rebinding_pass(
    *, tmp_path: Path, text: str, parts: tuple[str, ...]
) -> None:
    """Constructors, fresh objects, pytree callbacks, frozen flags and reads pass."""
    source = _write_module(tmp_path=tmp_path, parts=parts)
    source.write_text(text)

    assert find_boundary_violations(paths=[source]) == ()


@pytest.mark.parametrize(("text", "expected"), REBINDINGS)
def test_rebinding_rules_apply_to_both_packages_only(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str]]
) -> None:
    """`src/lcm` is checked like `src/_lcm`; modules outside both are not."""
    for parts in (
        ("src", "lcm", "public.py"),
        ("src", "lcm", "_private.py"),
        ("src", "lcm", "_package", "public.py"),
    ):
        source = _write_module(tmp_path=tmp_path, parts=parts)
        source.write_text(text)
        assert _summarize(find_boundary_violations(paths=[source])) == expected
    for parts in (("module.py",), ("tests", "lcm", "model.py")):
        source = _write_module(tmp_path=tmp_path, parts=parts)
        source.write_text(text)
        assert find_boundary_violations(paths=[source]) == ()


@pytest.mark.parametrize(
    ("parts", "checked"),
    [
        (("src", "_lcm", "x.py"), True),
        (("src", "lcm", "model.py"), True),
        (("src", "lcm", "_solver_api", "authority.py"), True),
        (("repo", "src", "lcm", "model.py"), True),
        (("lcm", "model.py"), False),
        (("tests", "lcm", "model.py"), False),
        (("src", "lcm_extra", "model.py"), False),
    ],
)
def test_rebinding_is_checked_below_src_lcm_and_src__lcm(
    *, parts: tuple[str, ...], checked: bool
) -> None:
    """Rebinding is checked in a module below `src/_lcm` or `src/lcm` only."""
    assert checks_rebinding(Path(*parts)) is checked


def test_a_public_method_is_checked_for_rebinding_not_for_its_inputs(
    tmp_path: Path,
) -> None:
    """The public-input exemption and the rebinding rules do not mix."""
    source = _write_module(tmp_path=tmp_path, parts=("src", "lcm", "public.py"))
    source.write_text(
        "class C:\n    def update(self, *, values: dict[str, int]) -> None:\n"
        "        self.values = values\n"
    )

    assert _summarize(
        find_boundary_violations(repository_root=tmp_path, paths=[source])
    ) == [(3, "IMM013")]


def test_the_shared_cache_class_in_its_module_may_replace_its_snapshot(
    tmp_path: Path,
) -> None:
    """Only `SharedCache` in `lcm/_solver_api/shared_cache.py` replaces its state."""
    text = "class SharedCache:\n    def put(self) -> None:\n        self._entries = 1\n"
    sanctioned = _write_module(
        tmp_path=tmp_path, parts=("src", "lcm", "_solver_api", "shared_cache.py")
    )
    sanctioned.write_text(text)
    old_home = _write_module(
        tmp_path=tmp_path, parts=("src", "_lcm", "utils", "shared_cache.py")
    )
    old_home.write_text(text)
    other = _write_module(tmp_path=tmp_path, parts=("src", "_lcm", "utils", "other.py"))
    other.write_text(text)

    assert [
        (violation.path, violation.code)
        for violation in find_boundary_violations(
            repository_root=tmp_path, paths=[sanctioned, old_home, other]
        )
    ] == [(old_home, "IMM013"), (other, "IMM013")]


def test_the_shared_cache_class_is_exempt_from_attribute_writes_only(
    tmp_path: Path,
) -> None:
    """In its module, `SharedCache` still answers for `global`,
    `cached_property` and a context variable's `set`.
    """
    sanctioned = _write_module(
        tmp_path=tmp_path, parts=("src", "lcm", "_solver_api", "shared_cache.py")
    )
    sanctioned.write_text(
        "import contextvars\nimport functools\n_N = 0\n"
        "_V: contextvars.ContextVar[int] = contextvars.ContextVar('v')\n"
        "class SharedCache:\n    def put(self) -> None:\n"
        "        self._entries = 1\n        global _N\n        _V.set(1)\n"
        "    @functools.cached_property\n    def x(self) -> int:\n        return 1\n"
    )

    assert _summarize(
        find_boundary_violations(repository_root=tmp_path, paths=[sanctioned])
    ) == [
        (8, "IMM014"),
        (9, "IMM015"),
        (10, "IMM016"),
    ]


def test_the_real_shared_cache_passes() -> None:
    """The sanctioned holder itself reports nothing."""
    source = (
        Path(__file__).parents[2] / "src" / "lcm" / "_solver_api" / "shared_cache.py"
    )

    assert find_boundary_violations(paths=[source]) == ()


def test_rebinding_noqa_with_reason_silences(tmp_path: Path) -> None:
    """The rebinding codes take the same `# noqa: IMMxxx - reason` as the others."""
    source = _write_module(tmp_path=tmp_path, parts=ENGINE)
    source.write_text(
        METHOD_F + "        self.x = 1  # noqa: IMM013 - a writer's file handle\n"
    )

    assert find_boundary_violations(paths=[source]) == ()


def test_main_prints_path_line_column_code_and_message(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each finding is one `path:line:col CODE message` line and the run fails."""
    source = _write(tmp_path=tmp_path, text="def f(*, x: list[int]) -> None: ...\n")

    exit_code = main(paths=[source], summary=False)

    assert (exit_code, capsys.readouterr().out) == (
        1,
        (
            f"{source}:1:13 IMM001 param `x` names a mutable or abstract container: "
            "`list`\n"
        ),
    )


def test_main_passes_silently_without_findings(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A clean file exits 0 and prints nothing."""
    source = _write(tmp_path=tmp_path, text="X: tuple[int, ...] = ()\n")

    assert (main(paths=[source], summary=False), capsys.readouterr().out) == (0, "")


def test_main_summary_counts_per_code_and_per_file(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--summary` prints the counts per code and per file instead of the findings."""
    source = _write(tmp_path=tmp_path, text="_A = {}\n_B = []\ntype R = list[int]\n")

    exit_code = main(paths=[source], summary=True)

    assert (exit_code, capsys.readouterr().out) == (
        1,
        f"IMM002 1\nIMM004 2\n{source} 3\n3 findings in 1 files\n",
    )


def _write(*, tmp_path: Path, text: str) -> Path:
    source = tmp_path / "module.py"
    source.write_text(text)
    return source


def _write_module(*, tmp_path: Path, parts: tuple[str, ...]) -> Path:
    source = tmp_path.joinpath(*parts)
    source.parent.mkdir(parents=True, exist_ok=True)
    return source


def _violations(*, tmp_path: Path, text: str) -> tuple[BoundaryViolation, ...]:
    return find_boundary_violations(paths=[_write(tmp_path=tmp_path, text=text)])


def _summarize(violations: tuple[BoundaryViolation, ...]) -> list[tuple[int, str]]:
    return [(violation.line, violation.code) for violation in violations]


def test_main_walks_a_directory_for_its_sources(
    *, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A directory argument checks every source below it, never passes unread."""
    package = tmp_path / "package" / "nested"
    package.mkdir(parents=True)
    (package / "module.py").write_text("def f(x: list[int]) -> dict[str, int]: ...\n")

    exit_code = main(paths=[tmp_path / "package"], summary=False)

    assert exit_code == 1
    assert "IMM001" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["empty", "missing"])
def test_main_refuses_an_argument_that_names_no_source(
    *, tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty directory or a missing path is a usage error, not a clean run."""
    (tmp_path / "empty").mkdir()

    exit_code = main(paths=[tmp_path / name], summary=False)

    assert exit_code == 2
    assert name in capsys.readouterr().err


def test_nested_engine_paths_cannot_claim_public_or_cache_exemptions(
    tmp_path: Path,
) -> None:
    nested = tmp_path / "src/_lcm/other/src/lcm"
    public = nested / "__init__.py"
    cache = nested / "_solver_api/shared_cache.py"
    cache.parent.mkdir(parents=True)
    public.write_text("def f(values: list[int]) -> None: ...\n", encoding="utf-8")
    cache.write_text(
        "class SharedCache:\n    def put(self) -> None: self.value = 1\n",
        encoding="utf-8",
    )
    findings = find_boundary_violations(repository_root=tmp_path, paths=[public, cache])
    assert _summarize(findings) == [(1, "IMM001"), (2, "IMM013")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("items = list[int]()\n", [(1, "IMM004")], id="generic"),
        pytest.param("__all__ = items = []\n", [(1, "IMM004")], id="also-exported"),
        pytest.param("items = __all__ = []\n", [(1, "IMM004")], id="exported-last"),
        pytest.param(
            "from weakref import WeakValueDictionary as Cache\n"
            "class C:\n    index = Cache[str, int]()\n",
            [(3, "IMM003")],
            id="renamed-generic",
        ),
        pytest.param(
            "from dataclasses import field as slot\n"
            "class C:\n    items = slot(default_factory=list[int])\n",
            [(3, "IMM003")],
            id="factory",
        ),
        pytest.param(
            "from dataclasses import field\n"
            "class C:\n    items = field(default_factory=lambda: set[int]())\n",
            [(3, "IMM003")],
            id="factory-body",
        ),
        pytest.param(
            CAST + "x = cast(tuple[int], list[int]())\n", [(2, "IMM007")], id="cast"
        ),
        pytest.param(
            METHOD + "        self.index = dict[str, int]()\n",
            [(3, "IMM009")],
            id="instance",
        ),
        pytest.param(
            "from typing import TypedDict\n"
            "class Base[T](TypedDict): value: T\n"
            "class Child(Base[int]): items: list[int]\n"
            "class Leaf(Child): tag: str\n",
            [(2, "IMM005"), (3, "IMM005"), (4, "IMM005")],
            id="typed-base",
        ),
        pytest.param(
            "from typing import TypedDict\n"
            "Base = TypedDict('Base', {'value': int})\n"
            "class Child(Base): items: list[int]\n",
            [(2, "IMM005"), (3, "IMM005")],
            id="functional-base",
        ),
        pytest.param(
            "from functools import cached_property as cached\n"
            "from numpy import ndarray as Matrix\n"
            "class C:\n    @cached\n    def data(self) -> Matrix: ...\n",
            [(4, "IMM016"), (5, "IMM012")],
            id="cached-array",
        ),
        pytest.param(
            "from contextvars import ContextVar as Variable\n"
            "value = Variable('value')\nvalue.set(1)\n",
            [(2, "IMM010"), (3, "IMM015")],
            id="context",
        ),
        pytest.param(
            "from contextvars import ContextVar as Variable\n"
            "value = Variable[int]('value')\nvalue.set(1)\n",
            [(3, "IMM015")],
            id="typed-context",
        ),
        pytest.param(
            "from copy import copy as clone\n"
            "def make(original):\n    other: C = clone(original)\n"
            "    other.x = 1\n    other = original\n    other.x = 2\n",
            [(6, "IMM013")],
            id="fresh-until-rebound",
        ),
        pytest.param(
            METHOD
            + "        self.__setattr__('x', 1)\n        self.__delattr__('x')\n",
            [],
            id="bound-constructor",
        ),
        pytest.param(
            METHOD_F + "        self.__setattr__('x', '__name__')\n"
            "        self.__setattr__('__name__', 'x')\n"
            "        object.__setattr__(self, 'x', '__name__')\n",
            [(3, "IMM013"), (5, "IMM013")],
            id="writer-argument",
        ),
        pytest.param(
            "def f(x=setattr(o, 'x', 1), *, y=delattr(o, 'y')): ...\n",
            [(1, "IMM013"), (1, "IMM013")],
            id="defaults",
        ),
        pytest.param(
            "tuple(item for obj.item in items)\n",
            [(1, "IMM013")],
            id="comprehension",
        ),
        pytest.param(
            "from functools import cached_property as cached\n"
            "from other import cached\n"
            "class C:\n    @cached\n    def data(self) -> int: ...\n",
            [],
            id="replaced-import",
        ),
        pytest.param(
            "def make(copy, original):\n"
            "    other = copy[0](original)\n    other.x = 2\n",
            [(3, "IMM013")],
            id="indexed-function-is-not-copy",
        ),
    ],
)
def test_boundary_expression_roles(
    *, tmp_path: Path, text: str, expected: list[tuple[int, str]]
) -> None:
    """Check constructor origin, receiver and evaluation scope at the written line."""
    source = _write_module(tmp_path=tmp_path, parts=ENGINE)
    source.write_text(text, encoding="utf-8")
    assert _summarize(find_boundary_violations(paths=[source])) == expected
