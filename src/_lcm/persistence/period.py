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
from _lcm.typing import JSONValue

# Version 2 stores value arrays with the trailing member axis.
PERIOD_ARCHIVE_SCHEMA = 2


def write_period_archive[Meta: JSONValue, Payload: np.ndarray](
    *,
    path: Path,
    metadata: dict[str, Meta],  # noqa: IMM001 - metadata is serialised by `json.dumps`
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
                )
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
) -> tuple[dict[str, JSONValue], frozendict[str, np.ndarray], str]:  # noqa: IMM001 - metadata is the parsed JSON manifest object
    """Verify metadata and native payload checksums before returning host arrays."""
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
        type(manifest) is not dict
        or set(manifest) != {"schema", "metadata", "arrays"}
        or type(manifest["schema"]) is not int
        or manifest["schema"] != PERIOD_ARCHIVE_SCHEMA
        or type(manifest["metadata"]) is not dict
        or type(manifest["arrays"]) is not dict
    ):
        raise ValueError("Unsupported period archive schema.")
    entries = {
        name: _lazy_entry(
            path=path, entry=entry, label=name, identity=frozendict({"name": name})
        )
        for name, entry in manifest["arrays"].items()
    }
    _validate_archive_structure(path=path, entries=tuple(entries.values()))  # noqa: MOR002 - validated as a set of addresses
    arrays = frozendict(
        {
            name: _read_and_verify_leaves(
                path=path,
                label=name,
                address=entry.address,
                identity=entry.identity,
                leaves=entry.leaves,
            )[0]
            for name, entry in entries.items()
        }
    )
    return manifest["metadata"], arrays, digest
