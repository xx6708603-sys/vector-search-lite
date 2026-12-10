"""Metadata filter predicates for filtered search.

A filter spec describes which metadata dicts a search result may have.
Supported forms (all keys in a dict must match — logical AND):

- ``None``: matches everything.
- A callable ``metadata -> bool``: used as-is.
- A dict mapping metadata keys to conditions:
    - a scalar (str/int/float/bool/None): equality, e.g. ``{"kind": "fruit"}``
    - a tuple ``(lo, hi)``: inclusive numeric range, e.g. ``{"price": (10, 20)}``
    - a list or set: membership, e.g. ``{"kind": ["fruit", "veg"]}``
    - a dict of operators: any of ``eq``, ``ne``, ``gt``, ``gte``,
      ``lt``, ``lte``, ``in``, ``not_in``, ``exists``,
      e.g. ``{"price": {"gte": 10, "lt": 20}}``
- A list of dict specs: every spec must match (AND across specs).

Missing-key semantics: a condition on a key that is absent from the
metadata fails, except ``{"exists": False}`` which succeeds precisely
when the key is absent. Ordering comparisons (``gt`` etc.) between
incompatible types fail the match instead of raising, so one malformed
metadata record cannot crash a search.

Filter application semantics per index type (documented in each
index's ``search`` docstring): exact indexes filter during the scan;
approximate indexes over-fetch candidates and then filter, falling
back to an exact scan of remaining live entries when the graph/list
candidates do not yield ``k`` matches, so a filtered search returns
``k`` results whenever at least ``k`` live entries match.
"""

from __future__ import annotations

from typing import Any, Callable

FilterSpec = Any  # None | callable | dict | list[dict]

_OPERATORS = ("eq", "ne", "gt", "gte", "lt", "lte", "in", "not_in", "exists")
_MISSING = object()


def validate_filter(spec: FilterSpec) -> FilterSpec:
    """Validate a filter spec, raising ``ValueError`` on malformed input.

    Returns the spec unchanged so callers can validate inline.
    """
    if spec is None or callable(spec):
        return spec
    if isinstance(spec, list):
        for item in spec:
            if not isinstance(item, dict):
                raise ValueError("filter list entries must be dicts")
            validate_filter(item)
        return spec
    if not isinstance(spec, dict):
        raise ValueError(f"unsupported filter spec type: {type(spec).__name__}")
    for key, condition in spec.items():
        _validate_condition(key, condition)
    return spec


def _validate_condition(key: Any, condition: Any) -> None:
    if isinstance(condition, dict):
        if not condition:
            raise ValueError(f"filter for {key!r} is an empty operator dict")
        for op in condition:
            if op not in _OPERATORS:
                raise ValueError(
                    f"unknown filter operator {op!r} for key {key!r}; "
                    f"expected one of {_OPERATORS}"
                )
        if "exists" in condition and not isinstance(condition["exists"], bool):
            raise ValueError(f"'exists' for key {key!r} must be a bool")
        if "in" in condition and not isinstance(condition["in"], (list, tuple, set)):
            raise ValueError(f"'in' for key {key!r} must be a list, tuple or set")
        if "not_in" in condition and not isinstance(condition["not_in"], (list, tuple, set)):
            raise ValueError(f"'not_in' for key {key!r} must be a list, tuple or set")
    elif isinstance(condition, tuple):
        if len(condition) != 2:
            raise ValueError(f"range filter for {key!r} must be a (lo, hi) tuple")
        lo, hi = condition
        try:
            if lo > hi:
                raise ValueError(f"range filter for {key!r} has lo > hi: {condition!r}")
        except TypeError:
            raise ValueError(f"range filter for {key!r} bounds are not comparable: {condition!r}") from None


def matches_filter(metadata: dict[str, Any], spec: FilterSpec) -> bool:
    """Return True when ``metadata`` satisfies ``spec``."""
    if spec is None:
        return True
    if callable(spec):
        return bool(spec(metadata))
    if isinstance(spec, list):
        return all(matches_filter(metadata, item) for item in spec)
    for key, condition in spec.items():
        if not _matches_condition(metadata.get(key, _MISSING), condition):
            return False
    return True


def _matches_condition(value: Any, condition: Any) -> bool:
    if isinstance(condition, dict):
        return _matches_operators(value, condition)
    if value is _MISSING:
        return False
    if isinstance(condition, tuple):
        lo, hi = condition
        try:
            return bool(lo <= value <= hi)
        except TypeError:
            return False
    if isinstance(condition, (list, set)):
        return value in condition
    return bool(value == condition)


def _matches_operators(value: Any, operators: dict[str, Any]) -> bool:
    if "exists" in operators:
        if operators["exists"] != (value is not _MISSING):
            return False
        if value is _MISSING:
            # Only the exists check can pass for a missing key; any other
            # operator in the same dict needs a real value.
            return len(operators) == 1
    if value is _MISSING:
        return False
    for op, operand in operators.items():
        if op == "exists":
            continue
        if op == "eq":
            if not (value == operand):
                return False
        elif op == "ne":
            if not (value != operand):
                return False
        elif op == "in":
            if value not in operand:
                return False
        elif op == "not_in":
            if value in operand:
                return False
        else:
            try:
                if op == "gt" and not (value > operand):
                    return False
                if op == "gte" and not (value >= operand):
                    return False
                if op == "lt" and not (value < operand):
                    return False
                if op == "lte" and not (value <= operand):
                    return False
            except TypeError:
                return False
    return True


def describe_filter(spec: FilterSpec) -> str:
    """Short human-readable description of a filter spec (for docs/logs)."""
    if spec is None:
        return "no filter (match all)"
    if callable(spec):
        return f"callable predicate {getattr(spec, '__name__', 'anonymous')}"
    return repr(spec)
