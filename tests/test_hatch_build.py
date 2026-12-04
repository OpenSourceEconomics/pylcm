"""What the exact-affine build emits, and what it says it emitted.

Two properties the build owes its caller:

- The CUDA build targets real architectures, not PTX alone. A PTX-only artifact
  has to be translated by the driver at load, and a driver older than the
  toolchain that emitted the PTX refuses it outright — the kernel does not
  launch. Naming architectures embeds ready code for them and leaves the
  translation path as a fallback rather than the only route.
- The build states which toolchain it found. Whether a CUDA library is produced
  depends on the environment the build ran in, so a build that skipped CUDA and
  a build that had no CUDA to skip are indistinguishable from an exit status —
  the difference has to be read off a missing file afterwards unless the build
  says so at the time.
"""

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Unpack

import pytest
from typing_extensions import TypedDict

import hatch_build
from _lcm.egm.upper_envelope._exact_affine import ffi


def test_the_default_cuda_build_names_architectures() -> None:
    """Without an override, the build emits code for real architectures."""
    flags = hatch_build.cuda_arch_flags(nvcc_flags=())

    assert any(flag.startswith("arch=compute_") for flag in flags)


def test_the_default_cuda_build_keeps_a_forward_compatible_fallback() -> None:
    """A virtual target is kept, so an architecture not listed can still run."""
    flags = hatch_build.cuda_arch_flags(nvcc_flags=())

    virtual = [flag for flag in flags if ",code=compute_" in flag]
    assert virtual, f"no virtual target among {flags}"


def _architectures(*, flags: list[str], kind: str) -> list[int]:
    """Return the capability numbers of every `code={kind}_NN` target, ascending."""
    return sorted(
        int(flag.rsplit(f"code={kind}_", 1)[1])
        for flag in flags
        if f",code={kind}_" in flag
    )


def test_the_cuda_build_emits_ready_code_for_the_oldest_supported_card() -> None:
    """A Volta card gets ready code, not only a translation target.

    Its capability is below every later architecture, so a virtual target emitted
    for a newer one cannot be translated onto it and the kernel does not launch.
    """
    flags = hatch_build.cuda_arch_flags(nvcc_flags=())

    assert 70 in _architectures(flags=flags, kind="sm")


def test_the_virtual_target_sits_at_the_lowest_architecture() -> None:
    """The translation target names the oldest architecture the build supports.

    Intermediate code is forward-compatible only: emitted for capability `X` it
    can be translated onto any device at `X` or above, and onto nothing below. A
    virtual target at the newest architecture therefore serves only hardware newer
    than everything already listed, which is the one case ready code covers — and
    leaves every unlisted older card with no image at all.
    """
    flags = hatch_build.cuda_arch_flags(nvcc_flags=())

    virtual = _architectures(flags=flags, kind="compute")
    assert virtual == [min(_architectures(flags=flags, kind="sm"))]


def test_an_architecture_the_toolkit_cannot_target_is_not_emitted() -> None:
    """Targets the installed CUDA toolkit rejects are dropped, not passed to it.

    A toolkit that has retired an architecture fails the whole compile on the
    first `-gencode` naming it, so emitting one target no compiler can build
    costs every other target too.
    """
    flags = hatch_build.cuda_arch_flags(
        nvcc_flags=(), supported_architectures=frozenset({75, 80, 86, 90})
    )

    assert 70 not in _architectures(flags=flags, kind="sm")


def test_the_virtual_target_follows_the_toolkit_floor() -> None:
    """The translation target tracks the oldest architecture actually emitted.

    Pinning it to an architecture the toolkit dropped would fail the build; the
    fallback has to be the lowest one this compiler can still produce.
    """
    flags = hatch_build.cuda_arch_flags(
        nvcc_flags=(), supported_architectures=frozenset({75, 80, 86, 90})
    )

    assert _architectures(flags=flags, kind="compute") == [75]


def test_a_toolkit_that_keeps_the_oldest_card_still_gets_it() -> None:
    """Where the toolkit supports the oldest card, its ready code is emitted."""
    flags = hatch_build.cuda_arch_flags(
        nvcc_flags=(), supported_architectures=frozenset({70, 75, 80, 86, 90})
    )

    assert 70 in _architectures(flags=flags, kind="sm")
    assert _architectures(flags=flags, kind="compute") == [70]


def test_the_supported_architectures_are_read_from_the_compiler() -> None:
    """The supported set is what the compiler reports, not a hardcoded list."""
    listing = "compute_75\ncompute_80\ncompute_86\n"

    assert hatch_build.parse_gpu_architectures(listing=listing) == frozenset(
        {75, 80, 86}
    )


def test_a_compiler_that_reports_nothing_leaves_the_targets_alone() -> None:
    """An unreadable listing emits the full target set rather than none.

    Dropping every target because a probe failed would silently produce a
    library with no ready code at all, which fails at launch rather than here.
    """
    assert hatch_build.parse_gpu_architectures(listing="") is None


def test_an_explicit_arch_suppresses_the_defaults() -> None:
    """A caller naming its own architecture is not given conflicting targets."""
    flags = hatch_build.cuda_arch_flags(nvcc_flags=("-arch=sm_80",))

    assert flags == []


def test_an_explicit_gencode_suppresses_the_defaults() -> None:
    """`-gencode` counts as naming an architecture, like `-arch` does."""
    flags = hatch_build.cuda_arch_flags(
        nvcc_flags=("-gencode", "arch=compute_70,code=sm_70")
    )

    assert flags == []


def test_the_build_names_the_cuda_compiler_it_found() -> None:
    """A build that produces the CUDA library says which `nvcc` produced it."""
    report = hatch_build.toolchain_report(compiler="/usr/bin/c++", nvcc="/opt/bin/nvcc")

    assert "/opt/bin/nvcc" in report


def test_the_build_states_when_it_found_no_cuda_compiler() -> None:
    """A build that produces no CUDA library says so, rather than exiting quietly."""
    report = hatch_build.toolchain_report(compiler="/usr/bin/c++", nvcc=None)

    assert "no nvcc" in report


def test_native_libraries_are_built_outside_the_checkout(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A native build writes only to its declared payload directory."""
    source_dir = tmp_path / hatch_build.PACKAGE_DIR
    source_dir.mkdir(parents=True)
    (source_dir / "certified_affine_ffi_cpu.cc").write_text("// source")
    payload_dir = tmp_path / "wheel-payload"

    def fake_compile(*, command: list[str], target: Path) -> Path:
        assert str(target) in command
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"shared object")
        return target

    monkeypatch.setattr(hatch_build.sys, "platform", "linux")
    monkeypatch.delenv("LCM_SKIP_EXACT_AFFINE", raising=False)
    monkeypatch.setenv("CXX", "/usr/bin/c++")
    monkeypatch.setattr(hatch_build.shutil, "which", lambda _name: None)
    monkeypatch.setattr(hatch_build, "_compile", fake_compile)

    written = hatch_build.build_exact_affine(
        root=tmp_path,
        output_dir=payload_dir,
        jax_include_dir="/jax/include",
    )

    assert written == [payload_dir / hatch_build.CPU_LIBRARY]
    assert not list(source_dir.glob("*.so"))


def test_native_payload_is_force_included_for_wheels_and_editable_installs(
    tmp_path: Path,
) -> None:
    """Both install modes receive the same checkout-independent payload."""
    library = tmp_path / hatch_build.CPU_LIBRARY
    library.write_bytes(b"shared object")

    build_data = {}
    hatch_build.include_native_payload(build_data=build_data, libraries=[library])

    expected = {
        str(library): f"_pylcm_native/{hatch_build.CPU_LIBRARY}",
    }
    assert build_data["force_include"] == expected
    assert build_data["force_include_editable"] == expected


def test_native_source_fingerprint_changes_with_the_kernel_source(
    tmp_path: Path,
) -> None:
    """A changed kernel source cannot reuse an installed native payload."""
    source_dir = tmp_path / hatch_build.PACKAGE_DIR
    source_dir.mkdir(parents=True)
    source = source_dir / "certified_affine_ffi_cpu.cc"
    source.write_text("first")
    (source_dir / "handler_symbols.py").write_text("symbols")
    (tmp_path / "hatch_build.py").write_text("hook")

    before = hatch_build.native_source_fingerprint(root=tmp_path)
    source.write_text("second")
    after = hatch_build.native_source_fingerprint(root=tmp_path)

    assert before != after


def test_windows_module_definition_exports_every_handler() -> None:
    """Every name in the export tuple reaches the .def file, in order.

    This compares the generated file against the tuple it is generated from, so
    it catches a broken generator and nothing else. That the tuple holds the
    right names is a separate property, pinned against `ffi._TARGETS` below.
    """
    definition = hatch_build.windows_module_definition().splitlines()

    assert definition[:2] == ["LIBRARY certified_affine_ffi_cpu", "EXPORTS"]
    assert definition[2:] == [
        f"    {name}" for name in hatch_build.EXACT_AFFINE_HANDLER_SYMBOLS
    ]


def test_the_windows_build_uses_msvc_and_the_export_definition(
    *,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Windows emits a DLL through cl.exe and passes the generated .def file."""
    source_dir = tmp_path / hatch_build.PACKAGE_DIR
    source_dir.mkdir(parents=True)
    (source_dir / "certified_affine_ffi_cpu.cc").write_text("// source")
    commands = []

    def fake_compile(*, command: list[str], target: Path) -> Path:
        commands.append(command)
        target.write_bytes(b"dll")
        return target

    monkeypatch.setattr(hatch_build.sys, "platform", "win32")
    monkeypatch.delenv("LCM_SKIP_EXACT_AFFINE", raising=False)
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr(
        hatch_build.shutil,
        "which",
        lambda name: "C:/VC/cl.exe" if name == "cl" else None,
    )
    monkeypatch.setattr(hatch_build, "_compile", fake_compile)

    payload_dir = tmp_path / ".pylcm-native-build"
    written = hatch_build.build_exact_affine(
        root=tmp_path, jax_include_dir="C:/jax/include"
    )

    assert written == [payload_dir / hatch_build.WINDOWS_CPU_LIBRARY]
    assert commands
    assert commands[0][0] == "C:/VC/cl.exe"
    assert "/LD" in commands[0]
    assert f"/Fe:{written[0]}" in commands[0]
    definition = payload_dir / "certified_affine_ffi_cpu.def"
    assert f"/DEF:{definition}" in commands[0]
    assert definition.read_text() == hatch_build.windows_module_definition()
    assert "MSVC" in capsys.readouterr().out


def test_the_windows_build_writes_its_object_file_beside_the_library(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The intermediate `.obj` lands beside the install payload."""
    source_dir = tmp_path / hatch_build.PACKAGE_DIR
    source_dir.mkdir(parents=True)
    (source_dir / "certified_affine_ffi_cpu.cc").write_text("// source")
    commands = []

    def fake_compile(*, command: list[str], target: Path) -> Path:
        commands.append(command)
        target.write_bytes(b"dll")
        return target

    monkeypatch.setattr(hatch_build.sys, "platform", "win32")
    monkeypatch.delenv("LCM_SKIP_EXACT_AFFINE", raising=False)
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr(
        hatch_build.shutil,
        "which",
        lambda name: "C:/VC/cl.exe" if name == "cl" else None,
    )
    monkeypatch.setattr(hatch_build, "_compile", fake_compile)

    hatch_build.build_exact_affine(root=tmp_path, jax_include_dir="C:/jax/include")

    payload_dir = tmp_path / ".pylcm-native-build"
    assert f"/Fo{payload_dir}\\" in commands[0]  # codespell:ignore


def test_a_non_msvc_cxx_is_refused_on_windows(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`CXX` naming a compiler that cannot parse MSVC flags fails with a reason."""
    source_dir = tmp_path / hatch_build.PACKAGE_DIR
    source_dir.mkdir(parents=True)
    (source_dir / "certified_affine_ffi_cpu.cc").write_text("// source")

    monkeypatch.setattr(hatch_build.sys, "platform", "win32")
    monkeypatch.delenv("LCM_SKIP_EXACT_AFFINE", raising=False)
    monkeypatch.setenv("CXX", "C:/msys64/mingw64/bin/g++.exe")

    with pytest.raises(RuntimeError, match="does not take MSVC flags"):
        hatch_build.build_exact_affine(root=tmp_path, jax_include_dir="C:/jax/include")


def test_an_msvc_compatible_cxx_is_accepted_on_windows(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`clang-cl` takes MSVC flags, so it builds like `cl` does."""
    source_dir = tmp_path / hatch_build.PACKAGE_DIR
    source_dir.mkdir(parents=True)
    (source_dir / "certified_affine_ffi_cpu.cc").write_text("// source")

    def fake_compile(*, command: list[str], target: Path) -> Path:  # noqa: ARG001
        target.write_bytes(b"dll")
        return target

    monkeypatch.setattr(hatch_build.sys, "platform", "win32")
    monkeypatch.delenv("LCM_SKIP_EXACT_AFFINE", raising=False)
    monkeypatch.setenv("CXX", "C:/LLVM/bin/clang-cl.exe")
    monkeypatch.setattr(hatch_build, "_compile", fake_compile)

    written = hatch_build.build_exact_affine(
        root=tmp_path, jax_include_dir="C:/jax/include"
    )

    assert written == [
        tmp_path / ".pylcm-native-build" / hatch_build.WINDOWS_CPU_LIBRARY
    ]


def test_the_opt_out_builds_no_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    """`LCM_SKIP_EXACT_AFFINE=1` installs pylcm without compiling anything."""
    monkeypatch.setenv("LCM_SKIP_EXACT_AFFINE", "1")

    assert hatch_build.build_exact_affine(root=Path("/nowhere")) == []


def test_the_opt_out_names_what_it_gave_up(
    *, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Skipping the build says which capability the install will not have."""
    monkeypatch.setenv("LCM_SKIP_EXACT_AFFINE", "1")

    hatch_build.build_exact_affine(root=Path("/nowhere"))

    assert "LCM_SKIP_EXACT_AFFINE" in capsys.readouterr().out


def test_the_opt_out_is_off_unless_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    """`LCM_SKIP_EXACT_AFFINE=0` builds the kernel; the variable is not a mere flag."""
    monkeypatch.setattr(hatch_build.sys, "platform", "linux")
    monkeypatch.setenv("LCM_SKIP_EXACT_AFFINE", "0")
    monkeypatch.setattr(hatch_build.shutil, "which", lambda _name: None)
    monkeypatch.delenv("CXX", raising=False)

    with pytest.raises(RuntimeError, match="No C\\+\\+ compiler"):
        hatch_build.build_exact_affine(
            root=Path("/nowhere"), jax_include_dir="/nowhere"
        )


def test_a_missing_compiler_fails_loudly_without_the_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An install that cannot build the kernel fails at build time, not at solve."""
    monkeypatch.setattr(hatch_build.sys, "platform", "linux")
    monkeypatch.delenv("LCM_SKIP_EXACT_AFFINE", raising=False)
    monkeypatch.setattr(hatch_build.shutil, "which", lambda _name: None)
    monkeypatch.delenv("CXX", raising=False)

    with pytest.raises(RuntimeError, match="No C\\+\\+ compiler"):
        hatch_build.build_exact_affine(
            root=Path("/nowhere"), jax_include_dir="/nowhere"
        )


def test_the_opt_out_is_read_before_the_platform_is_consulted(
    *, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """On a platform that builds nothing anyway, the opt-out still names itself.

    The two early returns are not interchangeable: one reports a deliberate choice
    and the other reports a platform limit, and an install that asked to skip should
    be told that is why, wherever it runs.
    """
    monkeypatch.setattr(hatch_build.sys, "platform", "win32")
    monkeypatch.setenv("LCM_SKIP_EXACT_AFFINE", "1")

    hatch_build.build_exact_affine(root=Path("/nowhere"))

    assert "LCM_SKIP_EXACT_AFFINE" in capsys.readouterr().out


def test_a_compile_failure_reports_diagnostics_written_to_stdout(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing compile names what the compiler said, whichever stream it used.

    MSVC writes its diagnostics to stdout rather than stderr, so a report built
    only from stderr states an exit code and nothing else — the one moment the
    message is needed.
    """
    monkeypatch.setattr(
        hatch_build.subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            args=["cl"],
            returncode=2,
            stdout="kernel.cc(9): error C2065: undeclared\n",
            stderr="",
        ),
    )
    target = tmp_path / "certified_affine_ffi_cpu.dll"

    with pytest.raises(RuntimeError, match="error C2065: undeclared"):
        hatch_build._compile(command=["cl", "/nologo"], target=target)

    assert "error C2065: undeclared" in target.with_suffix(".dll.build.log").read_text()


def test_the_export_manifest_names_every_registered_ffi_target() -> None:
    """Every handler the Python wrapper registers is in the Windows export list.

    The two lists are maintained by hand in different files: `hatch_build` owns
    the export surface the MSVC linker is given, `ffi` owns the targets JAX is
    told about. A handler added to one and not the other links a DLL missing
    that export, and no test comparing either manifest to itself can see it.
    """
    assert set(hatch_build.EXACT_AFFINE_HANDLER_SYMBOLS) == set(ffi._TARGETS)


@pytest.mark.parametrize(
    ("executable", "flags"),
    [(None, []), ("/owned/example/compiler", ["--version"]), ("cl.exe", [])],
)
def test_tool_version_preserves_report_and_absent_tool(
    *, monkeypatch: pytest.MonkeyPatch, executable: str | None, flags: list[str]
) -> None:
    """Preserve the exact version report and avoid probing an absent tool."""
    calls: list[tuple[tuple[list[str]], _ToolProbeKwargs]] = []

    def record_run(
        command: list[str], **kwargs: Unpack[_ToolProbeKwargs]
    ) -> subprocess.CompletedProcess[str]:
        calls.append(((command,), kwargs))
        return subprocess.CompletedProcess(
            args=command,
            returncode=7,
            stdout=" compiler v1 \n",
            stderr=" diagnostic \n",
        )

    monkeypatch.setattr(hatch_build.subprocess, "run", record_run)

    report = hatch_build._tool_version(executable)

    if executable is None:
        assert (report, calls) == (None, [])
    else:
        assert (report, calls) == (
            "exit=7\ncompiler v1\ndiagnostic",
            [
                (
                    ([executable, *flags],),
                    {
                        "capture_output": True,
                        "text": True,
                        "check": False,
                        "timeout": 60,
                    },
                )
            ],
        )


def test_native_build_inputs_fingerprint_msvc_on_windows(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fingerprint the Windows compiler that builds the native payload."""
    monkeypatch.setattr(hatch_build.sys, "platform", "win32")
    monkeypatch.delenv("CXX", raising=False)
    tools = {"cl": "cl.exe", "c++": "c++.exe"}
    monkeypatch.setattr(hatch_build.shutil, "which", tools.get)
    monkeypatch.setattr(hatch_build, "_tool_version", lambda executable: executable)

    inputs = hatch_build.native_build_inputs(root=_fake_checkout(tmp_path))

    assert (inputs["compiler"], inputs["compiler_version"]) == ("cl.exe", "cl.exe")


def test_tool_version_propagates_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Propagate a timed-out probe instead of reporting unavailable metadata."""
    command = ["/owned/example/compiler", "--version"]
    timeout = subprocess.TimeoutExpired(cmd=command, timeout=60)
    calls: list[tuple[tuple[list[str]], _ToolProbeKwargs]] = []

    def record_run(
        command: list[str], **kwargs: Unpack[_ToolProbeKwargs]
    ) -> subprocess.CompletedProcess[str]:
        calls.append(((command,), kwargs))
        raise timeout

    monkeypatch.setattr(hatch_build.subprocess, "run", record_run)

    with pytest.raises(subprocess.TimeoutExpired) as caught:
        hatch_build._tool_version(command[0])

    assert caught.value is timeout
    assert calls == [
        (
            (command,),
            {"capture_output": True, "text": True, "check": False, "timeout": 60},
        )
    ]


class _ToolProbeKwargs(TypedDict, closed=True):
    capture_output: bool
    text: bool
    check: bool
    timeout: int


def _fake_checkout(root: Path) -> Path:
    """Write the smallest source tree the native build and its cache key read."""
    source_dir = root / hatch_build.PACKAGE_DIR
    source_dir.mkdir(parents=True)
    (source_dir / "certified_affine_ffi_cpu.cc").write_text("// cpu source")
    (source_dir / "certified_affine_ffi_cuda.cu").write_text("// cuda source")
    (source_dir / "exact_affine_core.h").write_text("// header")
    (source_dir / "handler_symbols.py").write_text("symbols")
    (root / "hatch_build.py").write_text("hook")
    return root


def _pin_toolchain(
    *,
    monkeypatch: pytest.MonkeyPatch,
    compiler: str = "/env-a/bin/c++",
    nvcc: str | None = "/env-a/bin/nvcc",
    version: str = "tool 1.0",
) -> None:
    """Fix the toolchain the build finds, without running any real compiler."""
    monkeypatch.setattr(hatch_build.sys, "platform", "linux")
    monkeypatch.delenv("LCM_SKIP_EXACT_AFFINE", raising=False)
    monkeypatch.delenv("NVCCFLAGS", raising=False)
    monkeypatch.setenv("CXX", compiler)
    monkeypatch.setattr(
        hatch_build.shutil, "which", lambda name: nvcc if name == "nvcc" else None
    )
    monkeypatch.setattr(
        hatch_build, "_tool_version", lambda exe: None if exe is None else version
    )
    monkeypatch.setattr(
        hatch_build,
        "probe_gpu_architectures",
        lambda *, nvcc: None,  # noqa: ARG005
    )


def _key_after(
    *, monkeypatch: pytest.MonkeyPatch, root: Path, change: str
) -> tuple[str, str]:
    """Return the cache key before and after applying one named change."""
    _pin_toolchain(monkeypatch=monkeypatch)
    before = hatch_build.native_cache_key(root=root)
    source_dir = root / hatch_build.PACKAGE_DIR
    if change == "tool paths":
        _pin_toolchain(
            monkeypatch=monkeypatch,
            compiler="/env-b/bin/c++",
            nvcc="/env-b/bin/nvcc",
        )
    elif change == "tool versions":
        _pin_toolchain(monkeypatch=monkeypatch, version="tool 2.0")
    elif change == "cuda source":
        (source_dir / "certified_affine_ffi_cuda.cu").write_text("// changed")
    elif change == "header":
        (source_dir / "exact_affine_core.h").write_text("// changed")
    elif change == "nvccflags":
        monkeypatch.setenv("NVCCFLAGS", "-arch=sm_80")
    elif change == "nvcc presence":
        _pin_toolchain(monkeypatch=monkeypatch, nvcc=None)
    return before, hatch_build.native_cache_key(root=root)


def test_the_cache_key_ignores_where_the_compilers_live(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two environments with the same toolchain versions share one cache entry."""
    before, after = _key_after(
        monkeypatch=monkeypatch, root=_fake_checkout(tmp_path), change="tool paths"
    )

    assert before == after


@pytest.mark.parametrize(
    "change", ["tool versions", "cuda source", "header", "nvccflags", "nvcc presence"]
)
def test_the_cache_key_changes_with_every_build_input(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, change: str
) -> None:
    """Anything that can change the compiled bytes selects a different entry."""
    before, after = _key_after(
        monkeypatch=monkeypatch, root=_fake_checkout(tmp_path), change=change
    )

    assert before != after


def _counting_compile(
    calls: list[Path],
) -> Callable[..., Path]:
    """Return a `_compile` stand-in that writes the target and records it."""

    def fake_compile(*, command: list[str], target: Path) -> Path:
        calls.append(target)
        target.write_bytes(f"compiled by {command[0]}".encode())
        target.with_suffix(target.suffix + ".build.log").write_text("log")
        return target

    return fake_compile


def _build_twice(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[list[Path], list[Path]]:
    """Build into two fresh payload directories and return compiles and output."""
    root = _fake_checkout(tmp_path / "checkout")
    monkeypatch.setenv("PYLCM_NATIVE_CACHE_DIR", str(tmp_path / "cache"))
    _pin_toolchain(monkeypatch=monkeypatch)
    calls: list[Path] = []
    monkeypatch.setattr(hatch_build, "_compile", _counting_compile(calls))
    for name in ("first", "second"):
        written = hatch_build.build_exact_affine_cached(
            root=root, output_dir=tmp_path / name, jax_include_dir="/jax/include"
        )
    return calls, written


def test_a_cache_hit_does_not_compile(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The second identical build copies the stored libraries instead of compiling."""
    monkeypatch.delenv("PYLCM_NATIVE_CACHE", raising=False)
    calls, _ = _build_twice(monkeypatch=monkeypatch, tmp_path=tmp_path)

    assert [target.parent.name for target in calls] == ["first", "first"]


def test_a_cache_hit_installs_the_stored_libraries_and_logs(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A hit leaves the same libraries, bytes and compiler logs as the compile."""
    monkeypatch.delenv("PYLCM_NATIVE_CACHE", raising=False)
    _, written = _build_twice(monkeypatch=monkeypatch, tmp_path=tmp_path)

    assert sorted(path.name for path in (tmp_path / "second").iterdir()) == sorted(
        path.name for path in (tmp_path / "first").iterdir()
    )
    assert [path.read_bytes() for path in written] == [
        (tmp_path / "first" / path.name).read_bytes() for path in written
    ]


def test_a_cache_miss_stores_the_compiled_libraries(
    *,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A miss compiles once and leaves one complete entry under the key it printed."""
    root = _fake_checkout(tmp_path / "checkout")
    cache = tmp_path / "cache"
    monkeypatch.setenv("PYLCM_NATIVE_CACHE_DIR", str(cache))
    monkeypatch.delenv("PYLCM_NATIVE_CACHE", raising=False)
    _pin_toolchain(monkeypatch=monkeypatch)
    monkeypatch.setattr(hatch_build, "_compile", _counting_compile([]))

    hatch_build.build_exact_affine_cached(
        root=root, output_dir=tmp_path / "out", jax_include_dir="/jax/include"
    )

    key = hatch_build.native_cache_key(root=root)
    assert f"miss {key}" in capsys.readouterr().out
    assert sorted(path.name for path in (cache / key).iterdir()) == sorted(
        [
            hatch_build.CPU_LIBRARY,
            f"{hatch_build.CPU_LIBRARY}.build.log",
            hatch_build.CUDA_LIBRARY,
            f"{hatch_build.CUDA_LIBRARY}.build.log",
            hatch_build.NATIVE_CACHE_INDEX,
        ]
    )


def _damage_entry(*, entry: Path, damage: str) -> None:
    """Break a stored cache entry in one named way."""
    index = entry / hatch_build.NATIVE_CACHE_INDEX
    if damage == "truncated index":
        index.write_text(index.read_text()[:5])
    elif damage == "index not a list":
        index.write_text('{"libraries": 1}')
    elif damage == "missing listed library":
        (entry / hatch_build.CUDA_LIBRARY).unlink()
    elif damage == "listed name not a file":
        (entry / hatch_build.CUDA_LIBRARY).unlink()
        (entry / hatch_build.CUDA_LIBRARY).mkdir()
    elif damage == "no index":
        index.unlink()


def _build_after_damage(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, damage: str
) -> tuple[list[Path], list[Path], Path]:
    """Store an entry, damage it, then build twice more into fresh directories.

    Returns the compile targets of the two later builds, the libraries the first
    of them returned, and the entry.
    """
    root = _fake_checkout(tmp_path / "checkout")
    monkeypatch.setenv("PYLCM_NATIVE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("PYLCM_NATIVE_CACHE", raising=False)
    _pin_toolchain(monkeypatch=monkeypatch)
    calls: list[Path] = []
    monkeypatch.setattr(hatch_build, "_compile", _counting_compile(calls))
    hatch_build.build_exact_affine_cached(
        root=root, output_dir=tmp_path / "first", jax_include_dir="/jax/include"
    )
    entry = tmp_path / "cache" / hatch_build.native_cache_key(root=root)
    _damage_entry(entry=entry, damage=damage)
    calls.clear()
    written = hatch_build.build_exact_affine_cached(
        root=root, output_dir=tmp_path / "second", jax_include_dir="/jax/include"
    )
    hatch_build.build_exact_affine_cached(
        root=root, output_dir=tmp_path / "third", jax_include_dir="/jax/include"
    )
    return calls, written, entry


DAMAGES = [
    "truncated index",
    "index not a list",
    "missing listed library",
    "listed name not a file",
    "no index",
]


@pytest.mark.parametrize("damage", DAMAGES)
def test_a_damaged_entry_is_recompiled_once_and_then_hit(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, damage: str
) -> None:
    """The build after the damage compiles; the one after that hits the cache."""
    calls, _, _ = _build_after_damage(
        monkeypatch=monkeypatch, tmp_path=tmp_path, damage=damage
    )

    assert [target.parent.name for target in calls] == ["second", "second"]


@pytest.mark.parametrize("damage", DAMAGES)
def test_a_damaged_entry_still_returns_the_compiled_libraries(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, damage: str
) -> None:
    """The rebuild returns both libraries, written into its own output directory."""
    _, written, _ = _build_after_damage(
        monkeypatch=monkeypatch, tmp_path=tmp_path, damage=damage
    )

    assert [(path.parent.name, path.name, path.is_file()) for path in written] == [
        ("second", hatch_build.CPU_LIBRARY, True),
        ("second", hatch_build.CUDA_LIBRARY, True),
    ]


@pytest.mark.parametrize("damage", DAMAGES)
def test_a_damaged_entry_is_replaced_by_a_complete_one(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, damage: str
) -> None:
    """After the rebuild the entry lists, and holds, every library again."""
    _, _, entry = _build_after_damage(
        monkeypatch=monkeypatch, tmp_path=tmp_path, damage=damage
    )

    names = json.loads((entry / hatch_build.NATIVE_CACHE_INDEX).read_text())
    assert [(name, (entry / name).is_file()) for name in names] == [
        (hatch_build.CPU_LIBRARY, True),
        (hatch_build.CUDA_LIBRARY, True),
    ]


def test_a_damaged_entry_says_it_is_rebuilt(
    *,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The build names the damaged entry it is replacing."""
    _, _, entry = _build_after_damage(
        monkeypatch=monkeypatch, tmp_path=tmp_path, damage="truncated index"
    )

    assert f"native cache entry {entry.name} damaged; rebuilding" in (
        capsys.readouterr().out
    )


def test_a_disabled_cache_always_compiles(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`PYLCM_NATIVE_CACHE=0` compiles every time and stores nothing."""
    monkeypatch.setenv("PYLCM_NATIVE_CACHE", "0")
    calls, _ = _build_twice(monkeypatch=monkeypatch, tmp_path=tmp_path)

    assert [target.parent.name for target in calls] == [
        "first",
        "first",
        "second",
        "second",
    ]


def test_a_disabled_cache_writes_no_entry(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A disabled cache leaves its directory untouched."""
    monkeypatch.setenv("PYLCM_NATIVE_CACHE", "0")
    _build_twice(monkeypatch=monkeypatch, tmp_path=tmp_path)

    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        ({"PYLCM_NATIVE_CACHE_DIR": "/explicit"}, Path("/explicit")),
        ({"XDG_CACHE_HOME": "/xdg"}, Path("/xdg/pylcm/native")),
        ({}, Path("/someone/.cache/pylcm/native")),
    ],
)
def test_the_cache_directory_follows_the_environment(
    *,
    monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str],
    expected: Path,
) -> None:
    """An explicit directory wins, then `XDG_CACHE_HOME`, then `~/.cache`."""
    # `Path.home` reads `USERPROFILE` on Windows and `HOME` elsewhere.
    monkeypatch.setattr(Path, "home", lambda: Path("/someone"))
    for name in ("PYLCM_NATIVE_CACHE_DIR", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    assert hatch_build.native_cache_dir() == expected


@pytest.mark.parametrize(
    ("nvcc_flags", "expected"),
    [
        ((), ["--threads", "0"]),
        (("--threads", "4"), []),
        (("--threads=4",), []),
        (("-t", "2"), []),
        (("-t2",), []),
        (("-arch=sm_80",), ["--threads", "0"]),
    ],
)
def test_nvcc_compiles_architectures_in_parallel_unless_told_otherwise(
    *, nvcc_flags: tuple[str, ...], expected: list[str]
) -> None:
    """`--threads 0` is added, and never alongside a thread count the caller set."""
    assert hatch_build.nvcc_thread_flags(nvcc_flags=nvcc_flags) == expected


@pytest.mark.parametrize("nvccflags", ["", "--threads 4"])
def test_the_cuda_command_names_one_thread_count(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, nvccflags: str
) -> None:
    """The nvcc command line carries `--threads` exactly once."""
    root = _fake_checkout(tmp_path)
    _pin_toolchain(monkeypatch=monkeypatch)
    monkeypatch.setenv("NVCCFLAGS", nvccflags)
    commands: list[list[str]] = []

    def fake_compile(*, command: list[str], target: Path) -> Path:
        commands.append(command)
        target.write_bytes(b"so")
        return target

    monkeypatch.setattr(hatch_build, "_compile", fake_compile)

    hatch_build.build_exact_affine(
        root=root, output_dir=tmp_path / "out", jax_include_dir="/jax/include"
    )

    assert commands[1].count("--threads") == 1
