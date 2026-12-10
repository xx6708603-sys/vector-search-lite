"""JSON persistence for every index type.

File format (``vector-search-lite`` format version 2)::

    {
      "format": "vector-search-lite",
      "format_version": 2,
      "library_version": "2.0.0",
      "index_type": "brute_force" | "hnsw" | "ivf" | "quantized",
      "dim": 16,
      "metric": "cosine",
      "config": {... type-specific settings ...},
      "entries": [
        {"id": "v1", "id_type": "str", "vector": [...], "metadata": {...}}
      ]
    }

Fidelity rules:

- Only live entries are saved (tombstones are not persisted; saving
  is equivalent to saving after ``compact``).
- Floats round-trip exactly: Python's ``json`` writes the shortest
  repr that parses back to the identical float64.
- Ids must be JSON scalars: ``str`` or ``int`` (bools excluded).
  Other hashable ids raise ``TypeError`` at save time with a clear
  message instead of being silently stringified. ``id_type``
  records which of the two to restore.
- Metadata must be JSON-serializable; non-serializable metadata
  raises ``TypeError`` at save time.
- HNSW graphs are rebuilt on load by replaying entries in saved
  order with the saved seed, reproducing the original graph.
- IVF centroids are stored and restored verbatim.
- Quantized indexes store int8 codes plus quantizer ranges, so a
  round-trip never re-quantizes (no double error).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Hashable

FORMAT_NAME = "vector-search-lite"
FORMAT_VERSION = 2
LIBRARY_VERSION = "2.0.0"


def _encode_id(id: Hashable) -> tuple[Any, str]:
    if isinstance(id, bool):
        raise TypeError("bool ids cannot be persisted; use str or int ids")
    if isinstance(id, str):
        return id, "str"
    if isinstance(id, int):
        return id, "int"
    raise TypeError(
        f"id {id!r} of type {type(id).__name__} cannot be persisted; "
        "JSON persistence supports str and int ids"
    )


def _decode_id(value: Any, id_type: str) -> Hashable:
    if id_type == "str":
        if not isinstance(value, str):
            raise ValueError(f"persisted id should be str, got {value!r}")
        return value
    if id_type == "int":
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"persisted id should be int, got {value!r}")
        return value
    raise ValueError(f"unknown persisted id_type: {id_type!r}")


def _check_metadata_serializable(metadata: dict[str, Any], id: Hashable) -> None:
    try:
        json.dumps(metadata)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"metadata for id {id!r} is not JSON-serializable: {exc}"
        ) from exc


def index_to_dict(index: Any) -> dict[str, Any]:
    """Serialize any index in this package to the format dict above."""
    index_type = index.index_type
    config: dict[str, Any] = {}
    entries: list[dict[str, Any]] = []

    if index_type == "quantized":
        config["quantizer"] = index.quantizer.to_dict()
        for vid, code, meta in index.code_entries():
            encoded_id, id_type = _encode_id(vid)
            _check_metadata_serializable(meta, vid)
            entries.append(
                {"id": encoded_id, "id_type": id_type, "code": list(code), "metadata": meta}
            )
    else:
        for vid, vec, meta in index.entries():
            encoded_id, id_type = _encode_id(vid)
            _check_metadata_serializable(meta, vid)
            entries.append(
                {"id": encoded_id, "id_type": id_type, "vector": list(vec), "metadata": meta}
            )

    if index_type == "hnsw":
        config.update(
            {
                "M": index.M,
                "ef_construction": index.ef_construction,
                "ef_search": index.ef_search,
                "seed": index.seed,
            }
        )
    elif index_type == "ivf":
        config.update(
            {
                "nlist": index.nlist,
                "nprobe": index.nprobe,
                "seed": index.seed,
                "max_iter": index.max_iter,
                "centroids": [list(c) for c in index.centroids],
            }
        )

    return {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "library_version": LIBRARY_VERSION,
        "index_type": index_type,
        "dim": index.dim,
        "metric": index.metric,
        "config": config,
        "entries": entries,
    }


def save_index(index: Any, path: str) -> None:
    """Write ``index`` to ``path`` as JSON (parent dirs are created)."""
    data = index_to_dict(index)
    target = Path(path)
    if target.parent and str(target.parent) not in ("", "."):
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_index(path: str) -> Any:
    """Load an index saved by ``save_index`` and return it ready to search."""
    raw = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"file is not valid JSON: {exc}") from exc
    return index_from_dict(data)


def index_from_dict(data: dict[str, Any]) -> Any:
    """Rebuild an index from a format dict (see module docstring)."""
    if not isinstance(data, dict):
        raise ValueError("index file must contain a JSON object")
    if data.get("format") != FORMAT_NAME:
        raise ValueError(f"not a {FORMAT_NAME} index file (format={data.get('format')!r})")
    if data.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"unsupported format_version {data.get('format_version')!r}; "
            f"this library reads version {FORMAT_VERSION}"
        )
    index_type = data.get("index_type")
    dim = data.get("dim")
    metric = data.get("metric")
    config = data.get("config") or {}
    raw_entries = data.get("entries")
    if not isinstance(dim, int) or not isinstance(raw_entries, list):
        raise ValueError("index file is missing a valid dim or entries list")

    # Import here to keep module import order acyclic.
    from .brute_force import BruteForceIndex
    from .hnsw import HNSWIndex
    from .ivf import IVFIndex
    from .quantization import QuantizedIndex, ScalarQuantizer

    if index_type == "brute_force":
        index: Any = BruteForceIndex(dim=dim, metric=metric)
    elif index_type == "hnsw":
        index = HNSWIndex(
            dim=dim,
            metric=metric,
            M=int(config.get("M", 16)),
            ef_construction=int(config.get("ef_construction", 200)),
            ef_search=int(config.get("ef_search", 50)),
            seed=config.get("seed", 42),
        )
    elif index_type == "ivf":
        index = IVFIndex(
            dim=dim,
            metric=metric,
            nlist=int(config.get("nlist", 16)),
            nprobe=int(config.get("nprobe", 4)),
            seed=config.get("seed", 42),
            max_iter=int(config.get("max_iter", 50)),
        )
    elif index_type == "quantized":
        index = QuantizedIndex(dim=dim, metric=metric)
        quantizer_data = config.get("quantizer")
        if not isinstance(quantizer_data, dict):
            raise ValueError("quantized index file is missing quantizer parameters")
        index.quantizer = ScalarQuantizer.from_dict(quantizer_data)
    else:
        raise ValueError(f"unknown index_type in file: {index_type!r}")

    seen: set[Hashable] = set()
    for position, entry in enumerate(raw_entries):
        if not isinstance(entry, dict) or "id" not in entry:
            raise ValueError(f"entry {position} is malformed")
        vid = _decode_id(entry["id"], entry.get("id_type", "str"))
        if vid in seen:
            raise ValueError(f"duplicate id in index file: {vid!r}")
        seen.add(vid)
        meta = entry.get("metadata") or {}
        if index_type == "quantized":
            code = entry.get("code")
            if not isinstance(code, list):
                raise ValueError(f"entry {position} is missing its int8 code")
            index._restore_code(vid, code, meta)
        else:
            vector = entry.get("vector")
            if not isinstance(vector, list):
                raise ValueError(f"entry {position} is missing its vector")
            index.add(vid, vector, meta)

    if index_type == "ivf":
        centroids = config.get("centroids") or []
        if centroids:
            index._restore_centroids([tuple(float(x) for x in c) for c in centroids])
    return index
