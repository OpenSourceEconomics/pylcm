"""Atomically store non-executable period metadata and native numerical leaves."""

import contextlib
import hashlib
import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np

from _lcm.persistence.solution import (
    _json_object_without_duplicate_keys,
    _lazy_entry,
    _PreparedPayload,
    _read_and_verify_leaves,
    _require_local_dataset,
    _validate_archive_structure,
    _write_payload_entry,
)
from _lcm.typing import FrozenJSONValue
from _lcm.utils.containers import freeze_json

# Version 2 stores value arrays with the trailing member axis.
PERIOD_ARCHIVE_SCHEMA = 2


def write_period_archive[Payload: np.ndarray](
    *,
    path: Path,
    metadata: frozendict[str, FrozenJSONValue],
    arrays: frozendict[str, Payload],
) -> str:
    """Publish one complete archive atomically and return its manifest identity."""
    descriptor, filename = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(descriptor)
    temporary = Path(filename)
    try:
        with h5py.File(temporary, "w") as archive:
            payloads = archive.create_group("payloads")
            entries = {}
            # The manifest is serialised, so payload addresses follow the names in
            # a canonical order rather than the order the arrays were written in.
            for index, name in enumerate(sorted(arrays)):
                # Payloads are stored read-only; a view leaves the caller's flag alone.
                leaf = np.asarray(arrays[name]).view()
                leaf.flags.writeable = False
                entries[name] = _write_payload_entry(
                    payloads=payloads,
                    address=f"{index:08d}",
                    prepared=_PreparedPayload(
                        identity=frozendict({"name": name}),
                        payload_kind="array",
                        leaf_paths=((),),
                        leaves=(leaf,),
                    ),
                ).entry
            encoded = json.dumps(
                {
                    "schema": PERIOD_ARCHIVE_SCHEMA,
                    "metadata": metadata,
                    "arrays": entries,
                },
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
            digest = hashlib.sha256(encoded).hexdigest()
            manifest = archive.create_dataset(
                "manifest", data=np.frombuffer(encoded, dtype=np.uint8)
            )
            manifest.attrs["sha256"] = digest
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        temporary.replace(path)
        directory_flag = getattr(os, "O_DIRECTORY", None)
        if directory_flag is not None:
            with contextlib.suppress(OSError):
                directory_fd = os.open(path.parent, os.O_RDONLY | directory_flag)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        return digest
    finally:
        temporary.unlink(missing_ok=True)


def read_period_archive(
    *, path: Path
) -> tuple[frozendict[str, FrozenJSONValue], frozendict[str, np.ndarray], str]:
    """Verify metadata and native payload checksums before returning host arrays.

    Each array is read fresh from the archive and handed out read-only.
    """
    with h5py.File(path, "r") as archive:
        dataset = _require_local_dataset(
            parent=archive,
            name="manifest",
            label="period manifest",
            allowed_attributes=frozenset({"sha256"}),
        )
        if dataset.ndim != 1 or dataset.dtype != np.dtype("uint8"):
            raise ValueError("Invalid period manifest representation.")
        encoded = dataset[()].tobytes()
        digest = hashlib.sha256(encoded).hexdigest()
        if dataset.attrs.get("sha256") != digest:
            raise ValueError("Period manifest checksum differs.")
    manifest = json.loads(
        encoded, object_pairs_hook=_json_object_without_duplicate_keys
    )
    if (
        type(manifest) is not frozendict
        or set(manifest) != {"schema", "metadata", "arrays"}
        or type(manifest["schema"]) is not int
        or manifest["schema"] != PERIOD_ARCHIVE_SCHEMA
        or type(manifest["metadata"]) is not frozendict
        or type(manifest["arrays"]) is not frozendict
        or any(type(entry) is not frozendict for entry in manifest["arrays"].values())
    ):
        raise ValueError("Unsupported period archive schema.")
    entries = {
        name: _lazy_entry(
            path=path,
            entry=freeze_json(entry),
            label=name,
            identity=frozendict({"name": name}),
        )
        for name, entry in manifest["arrays"].items()
    }
    _validate_archive_structure(path=path, entries=tuple(entries.values()))  # noqa: MOR002 - validated as a set of addresses
    arrays: dict[str, np.ndarray] = {}
    for name, entry in entries.items():
        array = _read_and_verify_leaves(
            path=path,
            label=name,
            address=entry.address,
            identity=entry.identity,
            leaves=entry.leaves,
        )[0]
        array.flags.writeable = False
        arrays[name] = array
    return freeze_json(manifest["metadata"]), frozendict(arrays), digest
