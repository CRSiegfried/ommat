"""The ledger: the log and ``unhashed`` while a turn writes them, the closed ``Record``, and
``read_record``.

Every item enters through ``Ledger.append``, which copies the item to exact ``dict``, ``list``
and ``str``, checks the copy against private check state taken from earlier copies, stores the
copy with its canonical bytes, calls the observer with the index and the stored copy, and
returns the index. A refusal raises ``_LedgerError`` and changes nothing. The closed ledger is
a ``Record``, whose values are decoded from the stored bytes at every read.

``entry_bytes`` gives the bytes every comparison of an entry reads, and ``finished`` says
whether a read log holds no ``cause`` item.
"""

import enum
import itertools
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from ommat._answer import PROBABILITY_KINDS, AnswerKind, ValueType
from ommat._canonical import (
    _utf16_key,  # pyright: ignore[reportPrivateUsage]
    decode,
    decode_written,
    encode,
    encode_checked,
    order_of,
    record_hash,
    with_order,
)
from ommat._markers import CauseCode, MarkerKind, OutcomeKind
from ommat._provenance import (
    HASHED_DETAILS,
    LINE_BOUNDARIES,
    NAME_DETAILS,
    PASSES,
    REASONS,
    RECORDED_DETAILS,
    RECORDED_USAGE_KEYS,
    STRING_DETAILS,
    USAGE_KEYS,
    precision_conforms,
)
from ommat._refs import declared_ref, parse_ref
from ommat._values import (
    CANDIDATE_FORMAT,
    CONTEXT_FORMAT,
    DESCRIPTION_FORMAT,
    EXTRACTION_FORMAT,
    EXTRAS_FORMAT,
    GROUNDED_FORMAT,
    HASH_FORMAT,
    KEY_ORDER_FORMAT,
    LABEL_OVERFLOW_FORMAT,
    MAX_DEPTH,
    MAX_DOCUMENT_DEPTH,
    MAX_INTEGER,
    MISSING,
    NAMELESS_FORMAT,
    NOUL_DESCRIPTION_FORMAT,
    PER_REF_FORMAT,
    POLICY_FORMAT,
    PRECISION_FORMAT,
    PROFILE_FORMAT,
    READ_FORMAT,
    RECORD_FORMATS,
    SETS_FORMAT,
    SHAPE_LEAF,
    SHAPES_FORMAT,
    UNCALIBRATED_FORMAT,
    UNSUPPORTED_FORMAT,
    WARNINGS_FORMAT,
    clipped,
    described,
    domain_error,
    escape_surrogates,
    member_named,
    members_of,
    nesting_depth,
    shares_a_container,
    string_data,
)

Observer = Callable[[int, dict[str, Any]], None]
"""A sync callable taking each appended item's index and the stored copy."""


class _LedgerError(ValueError):
    """A refusal by the ledger: an engine defect in a turn, ``InvalidRecord`` at the read."""


_ITEM_DEPTH = MAX_DOCUMENT_DEPTH - 2
"""The deepest an item nests: it stands in ``log`` in the document. Its values are each
bounded by ``MAX_DEPTH`` where they stand, counted on the value as recorded."""

_UNHASHED_DEPTH = MAX_DOCUMENT_DEPTH - 1
"""The deepest ``unhashed`` nests: it stands in the document."""

_MEMBER_DEPTH = _UNHASHED_DEPTH - 1
"""The deepest an ``unhashed`` member nests: a holder standing in ``unhashed``, held to no
size bound; a call's ``usage`` within one is a value, size-tested where it stands."""


class InvalidRecord(ValueError):
    """``read_record`` refused a stored record document; the message names the first failure
    found, and the failure is chained."""


# ---------------------------------------------------------------------------------------------
# Copies


def _copy(value: Any) -> Any:
    """A copy of a domain value in exact ``dict``, ``list`` and ``str``: a tuple as a list and a
    ``str`` subclass, keys included, as its string data. The value is in the domain, so the
    recursion is at most ``MAX_DEPTH`` deep."""
    t = type(cast(object, value))
    if t is dict:
        return {string_data(k): _copy(v) for k, v in cast("dict[str, Any]", value).items()}
    if t is list or t is tuple:
        return [_copy(v) for v in cast("list[Any]", value)]
    if isinstance(value, str):
        return string_data(value)
    return value


_ORDERED = frozenset({"entry", "plan", "verdict"})
"""The item kinds that hold values, whose ``order`` a format-6 record writes."""

_ORDER = "order"


def _with_held_order(item: dict[str, Any]) -> dict[str, Any]:
    """The checked item with its own members in canonical order and its ``order``: each object
    of its values not in canonical order, as ``order_of`` gives it (§key-order)."""
    canonical = {k: item[k] for k in sorted(item, key=_utf16_key)}
    canonical[_ORDER] = order_of(canonical)
    return canonical


def _logged(item: dict[str, Any]) -> dict[str, Any]:  # pyright: ignore[reportUnusedFunction]
    """The item as ``Record.log`` reads it back after a format-6 append, without encoding: a
    copy in exact types, each float its canonical bytes read as an integer (integral, at most
    ``MAX_INTEGER`` in magnitude, ``-0.0`` included) as that ``int``; an entry, plan or verdict
    item with its own members in canonical order and its ``order``, its values' objects as
    held, and its ``order``'s keys in canonical order, as the read decodes them, not in the
    pre-order ``order_of`` gives; any other item with every object in canonical order. No
    check: the item is in the domain."""
    if item.get("item") in _ORDERED:
        logged = _with_held_order(cast("dict[str, Any]", _read_back(item, False)))
        order = cast("dict[str, Any]", logged[_ORDER])
        logged[_ORDER] = {k: order[k] for k in sorted(order, key=_utf16_key)}
        return logged
    return cast("dict[str, Any]", _read_back(item, True))


def _read_back(value: Any, canonical: bool) -> Any:
    """``_copy``, with each float the canonical bytes read as an integer as that ``int``, and,
    when ``canonical``, each object's members in canonical order."""
    t = type(cast(object, value))
    if t is dict:
        held = cast("dict[str, Any]", value)
        keys = sorted(held, key=_utf16_key) if canonical else held
        return {string_data(k): _read_back(held[k], canonical) for k in keys}
    if t is list or t is tuple:
        return [_read_back(v, canonical) for v in cast("list[Any]", value)]
    if t is float:
        f = cast(float, value)
        return int(f) if f.is_integer() and abs(f) <= MAX_INTEGER else f
    if isinstance(value, str):
        return string_data(value)
    return value


def _in_held_order(item: dict[str, Any]) -> dict[str, Any]:
    """A decoded item with each object its ``order`` names in that order; an item with none
    as it is."""
    order = item.pop(_ORDER, None)
    if order is None:
        return item
    held = cast("dict[str, Any]", with_order(item, order))
    held[_ORDER] = order
    return held


def _unordered_item(item: object, fmt: int, index: int) -> object:
    """A read item as the producer gave it: from format 6 an entry, plan or verdict item has
    its ``order`` taken off and its objects rebuilt in that order, so the append derives it
    again and the bytes are compared; an ``order`` that does not fit, or that orders the item's
    own members, which the ledger keeps in canonical order, is refused. The item is copied in
    exact types first, so no code of a key runs."""
    if type(item) is not dict or fmt < KEY_ORDER_FORMAT:
        return cast(object, item)
    found = cast("dict[str, Any]", _copy(item))
    kind = found.get("item")
    if type(kind) is not str or kind not in _ORDERED:
        return found
    if _ORDER not in found:
        raise _LedgerError(f"item {index} has no 'order' member; a format-{fmt} record's has")
    order = found[_ORDER]
    if type(order) is dict and "0" in order:
        raise _LedgerError(
            f"item {index}'s order orders its own members, which are in canonical order"
        )
    rest = {k: v for k, v in found.items() if k != _ORDER}
    try:
        return with_order(rest, cast("dict[str, list[int]]", order))
    except ValueError as unfit:
        raise _LedgerError(f"item {index}'s order does not fit it: {unfit}") from None


def _value_places(item: Any, where: str) -> list[tuple[str, Any]]:
    """Each value an item holds where the size bounds apply, read off the item as given, of
    any shape, so each is size-tested before the item is copied or encoded: an entry's
    value, each class or shape tree, a plan's reason and reply and each step's argument names,
    literal arguments and requirement values, each verdict failure's requirement value, and
    a call item's string provenance and runtime. A member of the wrong shape is left for
    the shape checks. Members are found by their keys' string data, so no code of a key
    runs, and each place is named by member names and positions alone, never by a string
    the item holds, which is not yet size-tested."""
    kind = member_named(item, "item")
    places: list[tuple[str, Any]] = []

    def put(obj: object, names: tuple[str, ...], at: str) -> None:
        for n in names:
            found = member_named(obj, n)
            if found is not MISSING:
                places.append((f"{at}'s {n!r}", found))

    if type(kind) is str and kind == "entry":
        put(item, ("value",), where)
    elif type(kind) is str and kind == "settings":
        for i, tree in enumerate(members_of(member_named(item, "classes"))):
            places.append((f"{where}'s class tree {i}", tree))
        for i, tree in enumerate(members_of(member_named(item, "shapes"))):
            places.append((f"{where}'s shape tree {i}", tree))
    elif type(kind) is str and kind == "call":
        put(item, ("snapshot", *STRING_DETAILS, "runtime", "claimed", "precision"), where)
    elif type(kind) is str and kind == "verdict":
        for i, failure in enumerate(_listed(member_named(item, "failures"))):
            at = f"{where}'s 'failures'[{i}]['requirement']"
            put(member_named(failure, "requirement"), ("value",), at)
    elif type(kind) is str and kind == "plan":
        put(item, ("reason", "reply"), where)
        for i, step in enumerate(_listed(member_named(item, "steps"))):
            at = f"{where}'s 'steps'[{i}]"
            arguments = member_named(step, "arguments")
            if type(arguments) is dict:
                given = f"{at}'s 'arguments'"
                pairs = cast("dict[Any, Any]", arguments).items()
                for j, (name, origin) in enumerate(pairs):
                    places.append((f"{given}'s name {j}", name))
                    literal = member_named(origin, "literal")
                    if literal is not MISSING:
                        places.append((f"{given} argument {j}'s literal", literal))
            for k, requirement in enumerate(_listed(member_named(step, "requirements"))):
                put(requirement, ("value",), f"{at}'s 'requirements'[{k}]")
    return places


def _sized(item: object, index: int) -> None:
    """At the read, size-test each value a stored item holds where it stands, before the
    item is walked, copied or encoded; live, its producer tests it."""
    kind = member_named(item, "item")
    known = kind if type(kind) is str and kind in _SHAPES else "of no known kind"
    for place, value in _value_places(item, f"item {index} ({known})"):
        _sized_value(value, place)


def _sized_value(value: Any, where: str) -> None:
    err = domain_error(value)
    if err is not None:
        raise _LedgerError(f"{where} is outside the value domain: {err}")


def _listed(value: object) -> list[Any] | tuple[Any, ...]:
    return cast("list[Any]", value) if type(value) is list or type(value) is tuple else []


_escape = escape_surrogates


def _escaped_copy(value: Any, limit: int, depth: int = 0) -> Any:
    """As ``_copy``, each surrogate in a string or a key escaped, a key the escape makes equal
    to an earlier one of its object dropped; two keys with one string data before the
    escape put the object outside the domain. A container nesting past ``limit`` is refused
    here, so a cycle ends; any other type is left for ``domain_error``."""
    t = type(cast(object, value))
    if t is dict or t is list or t is tuple:
        if depth >= limit:
            raise _LedgerError(f"the value nests more than {limit} deep")
        if t is dict:
            out: dict[Any, Any] = {}
            seen: set[str] = set()
            for k, v in cast("dict[Any, Any]", value).items():
                if isinstance(k, str):
                    data = string_data(k)
                    if data in seen:
                        raise _LedgerError(f"two object keys have the string data {data!r}")
                    seen.add(data)
                key = _escape(k) if isinstance(k, str) else k
                if key not in out:
                    out[key] = _escaped_copy(v, limit, depth + 1)
            return out
        return [_escaped_copy(v, limit, depth + 1) for v in cast("list[Any]", value)]
    if isinstance(value, str):
        return _escape(value)
    return value


# ---------------------------------------------------------------------------------------------
# Member checks: JSON kinds only, on exact types (a ``bool`` is never an integer).

_Check = Callable[[Any, str], None]


def _kind(test: Callable[[Any], bool], what: str) -> _Check:
    def check(value: Any, where: str) -> None:
        if not test(value):
            raise _LedgerError(f"{where} is not {what}")

    return check


def _is_int(v: Any) -> bool:
    return type(v) is int


def _is_number(v: Any) -> bool:
    return type(v) is int or type(v) is float


_ANY: _Check = _kind(lambda _: True, "anything")
_STR = _kind(lambda v: type(v) is str, "a string")
_INT = _kind(_is_int, "an integer")
_NUMBER = _kind(_is_number, "a number")
_BOOL = _kind(lambda v: type(v) is bool, "a boolean")
_OBJECT = _kind(lambda v: type(v) is dict, "an object")
_LIST = _kind(lambda v: type(v) is list, "a list")
_STR_OR_NULL = _kind(lambda v: v is None or type(v) is str, "a string or null")
_INT_OR_NULL = _kind(lambda v: v is None or type(v) is int, "an integer or null")
_NUMBER_OR_NULL = _kind(lambda v: v is None or _is_number(v), "a number or null")


def _is_strings(v: Any) -> bool:
    return type(v) is list and all(type(s) is str for s in cast("list[Any]", v))


_STRINGS = _kind(_is_strings, "a list of strings")


_DISTINCT_STRINGS = _kind(
    lambda v: _is_strings(v) and len(set(cast("list[str]", v))) == len(v),
    "a list of distinct strings",
)


def _or_null(check: _Check) -> _Check:
    def or_null(value: Any, where: str) -> None:
        if value is not None:
            check(value, where)

    return or_null


def _list_of(check: _Check) -> _Check:
    def list_of(value: Any, where: str) -> None:
        _LIST(value, where)
        for i, member in enumerate(cast("list[Any]", value)):
            check(member, f"{where}[{i}]")

    return list_of


def _members(
    obj: Any, where: str, required: Mapping[str, _Check], optional: Mapping[str, _Check] = {}
) -> dict[str, Any]:
    """Refuse an object with a member its kind does not name, a missing required member, or a
    member of the wrong JSON kind."""
    _OBJECT(obj, where)
    members = cast("dict[str, Any]", obj)
    for name in members:
        if name not in required and name not in optional:
            raise _LedgerError(f"{where} has the member {name!r}, which its kind does not name")
    for name in required:
        if name not in members:
            raise _LedgerError(f"{where} has no {name!r} member")
    for name, value in members.items():
        check = required.get(name) or optional[name]
        check(value, f"{where}'s {name!r}")
    return members


def _cause(value: Any, where: str) -> None:
    """A cause as a marker holds one: a code from the closed set, and refs as strings; the
    append tests the code against its record's format's set."""
    m = _members(value, where, {"code": _STR, "refs": _STRINGS})
    # Every format's codes: a shape check knows no record. The append's ``_check_format``
    # then tests each code against the record's own format's set.
    if m["code"] not in _ANY_CAUSE_CODE:
        raise _LedgerError(f"{where}'s code {m['code']!r} is not in the closed cause set")


_STATE = "t:state"
_PER_REF_CODES = frozenset({CauseCode.timed_out.value, CauseCode.raised.value})
"""The codes a binding gives a ref whose provider request failed, from format 4."""
_GATED_CODES: dict[CauseCode, int] = {
    CauseCode.unsupported: UNSUPPORTED_FORMAT,
    CauseCode.label_overflow: LABEL_OVERFLOW_FORMAT,
}
"""Each code a later format added, with the first format that holds it."""
_RETIRED_CODES: dict[str, int] = {"settled": NAMELESS_FORMAT}
"""Each code a format before ``CauseCode``'s holds, with the first format that does not."""
_CAUSE_CODES: dict[int, frozenset[str]] = {
    fmt: frozenset(c.value for c in CauseCode if fmt >= _GATED_CODES.get(c, 1))
    | {code for code, last in _RETIRED_CODES.items() if fmt < last}
    for fmt in RECORD_FORMATS
}
"""Each format's closed cause set."""
_ANY_CAUSE_CODE: frozenset[str] = frozenset[str]().union(*_CAUSE_CODES.values())


_ANSWER_KINDS = frozenset(AnswerKind)
_PROBABILITY_KINDS = frozenset(k.value for k in PROBABILITY_KINDS)
_VALUE_TYPES = frozenset(v.value for v in ValueType)
_PLAN_KINDS = frozenset({"execute", "clarify", "inform", "escalate", "broken"})
"""A ``plan`` item's kinds, which a record of formats 1 to 7 holds."""
_VERDICT_KINDS = frozenset({"passed", "refused"})
"""A ``verdict`` item's kinds, which a record of formats 1 to 7 holds."""
_ENTRY_CAUSES: dict[str, list[str]] = {
    CauseCode.raised.value: ["codec"],
    CauseCode.invalid_return.value: [_STATE],
    CauseCode.design_changed.value: [],
}
"""The codes of a broken entry's ``Unavailable`` at ``t:state``, from format 8, each with the
refs decide gives it."""
_MARKER_KINDS = frozenset(k.value for k in MarkerKind)


def _marker(value: Any, where: str) -> None:
    m = _members(value, where, {"kind": _STR, "cause": _cause})
    if m["kind"] not in _MARKER_KINDS:
        raise _LedgerError(f"{where}'s kind {m['kind']!r} is not Unsure, Unavailable or Unasked")


def _context_entry(value: Any, where: str) -> None:
    """A context entry: exactly ``ref``, ``text`` and ``marker``, the text a string and the
    marker null, or the text null and the marker a marker."""
    m = _members(value, where, {"ref": _STR, "text": _STR_OR_NULL, "marker": _or_null(_marker)})
    if (m["text"] is None) == (m["marker"] is None):
        raise _LedgerError(f"{where} holds neither or both of a text and a marker")


def _plan_context(value: Any, where: str) -> None:
    """A ``plan`` item's ``context`` block, formats 5 to 7: the design's name, the entries and
    the switches."""
    _members(
        value,
        where,
        {
            "design": _STR_OR_NULL,
            "entries": _list_of(_context_entry),
            "plan": _BOOL,
            "steps": _BOOL,
            "record": _BOOL,
        },
    )


def _outcome(value: Any, where: str) -> None:
    if value == OutcomeKind.returned:
        return
    if type(value) is dict and list(cast("dict[str, Any]", value)) == ["failed"]:
        _cause(value["failed"], f"{where}'s 'failed'")
        return
    raise _LedgerError(f'{where} is neither "returned" nor {{"failed": cause}}')


def _questions(value: Any, where: str) -> None:
    _OBJECT(value, where)
    for ref, question in cast("dict[str, Any]", value).items():
        try:
            parsed = parse_ref(ref)
        except ValueError:
            parsed = None
        if parsed is None or parsed.level != "q":
            raise _LedgerError(f"{where} has the key {ref!r}, which is not a q: ref")
        if parsed.fields:
            raise _LedgerError(f"{where} has the key {ref!r}, which has a field path")
        if parsed.candidate is not None:
            raise _LedgerError(
                f"{where} has the key {ref!r}, a grounded ref; it is keyed by declared ref"
            )
        at = f"{where}[{ref!r}]"
        kind = member_named(cast(object, question), "kind")
        if kind == AnswerKind.extraction:
            q = _members(question, at, _EXTRACTION_QUESTION)
        else:
            q = _members(question, at, {"identity": _STR, "kind": _STR, "labels": _ANY})
        kind, labels = q["kind"], q["labels"]
        if kind not in _ANSWER_KINDS:
            raise _LedgerError(f"{at}'s kind {kind!r} is not noul, choice, score or extraction")
        if kind == AnswerKind.extraction:
            if labels is not None:
                raise _LedgerError(f"{at}'s labels are not null, as an extraction's are")
            if q["value_type"] not in _VALUE_TYPES:
                raise _LedgerError(f"{at}'s value_type {q['value_type']!r} is not one of the six")
        elif kind == AnswerKind.noul:
            if labels is not None:  # from format 4, which the format check holds
                _LABELS(labels, f"{at}'s labels")
                named = [m if type(m) is str else m["name"] for m in cast("list[Any]", labels)]
                if named != ["yes", "no"] or all(type(m) is str for m in labels):
                    raise _LedgerError(
                        f"{at}'s labels are not null or yes then no with one described"
                    )
        elif type(cast(object, labels)) is dict and kind == AnswerKind.choice:
            # ``at`` from format 4 on, which the format check holds.
            members = {"fixed": _LABELS, "candidates": _STR}
            if "at" in cast("dict[str, Any]", labels):
                members["at"] = _INT
            _members(labels, f"{at}'s labels", members)
        elif type(cast(object, labels)) is dict:
            raise _LedgerError(f"{at}'s labels are an object, which only a choice's may be")
        else:
            _LABELS(labels, f"{at}'s labels")


def _is_label(v: Any) -> bool:
    """A declared label as a call item writes it: a name, or exactly an object of a string
    ``name`` and a string ``description``; shallow, as the design document declared it."""
    if type(v) is str:
        return True
    if type(v) is not dict:
        return False
    members = cast("dict[str, Any]", v)
    return set(members) == {"name", "description"} and all(type(m) is str for m in members.values())


_LABELS = _kind(
    lambda v: type(v) is list and all(_is_label(m) for m in cast("list[Any]", v)),
    "a list of labels, each a string or an object of a name and a description",
)


def _described(questions: dict[str, Any]) -> bool:
    """Whether a call item's questions declare a label as an object; their shape has passed."""
    for question in questions.values():
        labels = cast("dict[str, Any]", question)["labels"]
        if type(labels) is dict:
            labels = cast("dict[str, Any]", labels)["fixed"]
        if type(labels) is list and any(type(m) is dict for m in cast("list[Any]", labels)):
            return True
    return False


def _sources(value: Any, where: str) -> None:
    """A batch's source ids: strings, at least one, strictly in code-point order."""
    _STRINGS(value, where)
    ids = cast("list[str]", value)
    if not ids:
        raise _LedgerError(f"{where} is empty; a call item lists the sources it asked")
    for before, after in itertools.pairwise(ids):
        if before >= after:
            raise _LedgerError(
                f"{where}: {clipped(before)}, {clipped(after)} are not in code-point order"
            )


def _answer(value: Any, where: str) -> None:
    """An answer's shape: no label, probability, range, grammar or span bound is tested,
    which interpret's answer check does under replay as on a live turn."""
    if member_named(cast(object, value), "kind") == AnswerKind.extraction:
        m = _members(value, where, _EXTRACTION_ANSWER)
        if m["value_type"] not in _VALUE_TYPES:
            raise _LedgerError(f"{where}'s value_type {m['value_type']!r} is not one of the six")
        return
    m = _members(value, where, {"kind": _STR, "labels": _STRINGS, "probabilities": _OBJECT})
    if m["kind"] not in _PROBABILITY_KINDS:
        raise _LedgerError(f"{where}'s kind {m['kind']!r} is not noul, choice or score")


def _is_member_value(v: Any) -> bool:
    """An extraction ``value`` or ``guess``: null, a string, a number, or a list of those."""
    if v is None or type(v) is str or _is_number(v):
        return True
    return type(v) is list and all(
        type(m) is str or _is_number(m) or m is None for m in cast("list[Any]", v)
    )


def _is_pair(v: Any) -> bool:
    return (
        type(v) is list
        and len(cast("list[Any]", v)) == 2
        and all(map(_is_int, cast("list[Any]", v)))
    )


def _is_span(v: Any) -> bool:
    """An extraction ``span``: null, a list of two integers, or a list of such lists."""
    if v is None or _is_pair(v):
        return True
    return type(v) is list and all(_is_pair(p) for p in cast("list[Any]", v))


def _run_settings(value: Any, where: str) -> None:
    _members(
        value,
        where,
        {
            "round_bound": _INT,
            "timeout": _NUMBER,
            "budget": _NUMBER_OR_NULL,
            "deadline": _NUMBER_OR_NULL,
        },
        # A record before format 11's: the format check tests whether it holds one.
        {"certificate_cap": _INT_OR_NULL},
    )


def _value(value: Any, where: str) -> None:
    """A value as recorded: of the domain's types, nesting at most ``MAX_DEPTH`` deep where it
    stands. Its size is its producer's to test live, and the read's (``_sized``)."""
    err = domain_error(value, MAX_DEPTH)
    if err is not None:
        raise _LedgerError(f"{where} is outside the value domain: {err}")


def _requirement(value: Any, where: str) -> None:
    _members(value, where, {"ref": _STR, "value": _value})


def _arguments(value: Any, where: str) -> None:
    _OBJECT(value, where)
    for name, origin in cast("dict[str, Any]", value).items():
        if type(origin) is dict and "literal" in origin:
            _value(origin["literal"], f"{where}[{name!r}]'s literal")


def _step(value: Any, where: str) -> None:
    _members(
        value,
        where,
        {"tool": _STR, "arguments": _arguments, "requirements": _list_of(_requirement)},
    )


def _failure_step(value: Any, where: str) -> None:
    if not ((type(value) is int and value >= 1) or value == "plan"):
        raise _LedgerError(f'{where} is neither an integer of at least 1 nor "plan"')


def _failure(value: Any, where: str) -> None:
    """A verdict item's failure, as a record before format 8 holds it."""
    m = _members(
        value,
        where,
        {"step": _failure_step, "requirement": _or_null(_requirement), "ref": _STR_OR_NULL},
    )
    requirement, ref = m["requirement"], m["ref"]
    if (requirement is None) != (ref is None):
        raise _LedgerError(f"{where}'s requirement and ref are not null together")
    if requirement is None and m["step"] == "plan":
        raise _LedgerError(f'{where} has a null requirement and ref beside the step "plan"')
    if requirement is not None and ref != requirement["ref"]:
        raise _LedgerError(f"{where}'s ref is not its requirement's ref")


def _entry_shape(item: dict[str, Any], where: str) -> None:
    _members(
        item,
        where,
        {"item": _STR, "ref": _STR, "round": _INT, "call": _INT_OR_NULL},
        {
            "value": _value,
            "marker": _marker,
            "rows": _LIST,
            "derivation": _LIST,
            "read": _DISTINCT_STRINGS,
        },
    )
    if ("value" in item) == ("marker" in item):
        raise _LedgerError(f"{where} has both value and marker, or neither")
    ref: str = item["ref"]
    try:
        level = parse_ref(ref).level
    except ValueError:  # not a ref: _entry refuses it with its own message
        level = None
    if level == "q" and "value" in item:
        _answer(item["value"], f"{where}'s 'value'")


def _check_read(item: dict[str, Any], fmt: int, where: str) -> None:
    """An entry's ``read``: held from format 12 by each entry holding ``derivation``, and by no
    other entry, nor by any before it."""
    if "read" in item and fmt < READ_FORMAT:
        raise _LedgerError(f"{where} holds read, which a format-{fmt} record does not")
    if "read" in item and "derivation" not in item:
        raise _LedgerError(f"{where} holds read with no derivation")
    if "read" not in item and "derivation" in item and fmt >= READ_FORMAT:
        raise _LedgerError(f"{where} holds derivation with no read")


def _verdict_shape(item: dict[str, Any], where: str) -> None:
    _members(item, where, {"item": _STR, "kind": _STR, "failures": _list_of(_failure)})
    if item["kind"] not in _VERDICT_KINDS:
        raise _LedgerError(f"{where}'s kind {item['kind']!r} is not passed or refused")
    if (item["kind"] == "passed") != (not item["failures"]):
        raise _LedgerError(f"{where}'s failures are not empty exactly when its kind is passed")


def _cause_item_shape(item: dict[str, Any], where: str) -> None:
    _members(item, where, {"item": _STR, "cause": _cause})
    if item["cause"] != {"code": "cancelled", "refs": []}:
        raise _LedgerError(f'{where}\'s cause is not {{"code": "cancelled", "refs": []}}')


def _shape(required: Mapping[str, _Check], optional: Mapping[str, _Check] = {}) -> _Check:
    def shape(item: Any, where: str) -> None:
        _members(item, where, {"item": _STR, **required}, optional)

    return shape


def _then_kind(kinds: frozenset[str], what: str, shape: _Check) -> _Check:
    def check(item: Any, where: str) -> None:
        shape(item, where)
        if item["kind"] not in kinds:
            raise _LedgerError(f"{where}'s kind {item['kind']!r} is not {what}")

    return check


_EXTRACTION_ANSWER: dict[str, _Check] = {
    "kind": _STR,
    "value_type": _STR,
    "is_list": _BOOL,
    "value": _kind(_is_member_value, "null, a string, a number or a list of those"),
    "guess": _kind(_is_member_value, "null, a string, a number or a list of those"),
    "p_null": _NUMBER_OR_NULL,
    "confidence": _NUMBER_OR_NULL,
    "span": _kind(_is_span, "null, a list of two integers or a list of such lists"),
}
_EXTRACTION_QUESTION: dict[str, _Check] = {
    "identity": _STR,
    "kind": _STR,
    "labels": _ANY,
    "value_type": _STR,
    "is_list": _BOOL,
}


def _precision_shape(value: Any, where: str) -> None:
    """A ``precision``'s JSON kinds: null, an integer, ``"unrounded"`` or exactly
    ``{"step": s}`` with ``s`` a string; the append tests which a format holds."""
    if value is None or type(value) is int or value == "unrounded":
        return
    if type(value) is dict:
        members = cast("dict[str, object]", value)
        if list(members) == ["step"] and type(members["step"]) is str:
            if not precision_conforms(members):  # the step's grammar, as the profile gives it
                raise _LedgerError(f"{where}'s step is not a step of its grammar")
            return
    raise _LedgerError(f'{where} is not an integer or null, "unrounded" or a step')


_PRECISION = cast(_Check, _precision_shape)


def _is_versions(value: Any) -> bool:
    if type(value) is not dict:
        return False
    members = cast("dict[str, object]", value)
    return bool(members) and all(type(x) is str for x in members.values())


_VERSIONS = _kind(_is_versions, "a non-empty object of strings")


def _claimed_shape(value: Any, where: str) -> None:
    """A ``claimed``: a list of strings, each a detail's name of the provenance profile, or
    ``calibrated``, which the format check refuses from format 7."""
    _STRINGS(value, where)
    for name in cast("list[str]", value):
        if name not in RECORDED_DETAILS:
            raise _LedgerError(f"{where} names {clipped(name)}, which is no detail")


_CLAIMED = cast(_Check, _claimed_shape)
_PROFILE_ONLY = ("provider", "model_requested", "model_reported", "revision", "runtime", "claimed")
"""The call item's members from format 5, in place of ``snapshot``."""
_CALLS_PROFILE = ("request_id", "calibrated", "missing", "clients")
"""A ``calls`` entry's members from format 5, ``calibrated`` only before format 7."""

_SHAPES: dict[str, _Check] = {
    "design": _shape({"hash": _STR, "format": _INT, "helpers": _INT}),
    "settings": _shape(
        {"settings": _run_settings, "providers": _OBJECT},
        # Each format's own: the format check tests which tree member it holds.
        {
            "classes": _OBJECT,
            "shapes": _OBJECT,
            "grounded": _OBJECT,
            "sets": _OBJECT,
            "policy": _STR,
        },
    ),
    "entry": cast(_Check, _entry_shape),
    "call": _shape(
        {
            "round": _INT,
            "sources": _sources,
            "outcome": _outcome,
            "elicitation": _STR_OR_NULL,
            "prompt": _STR_OR_NULL,
            "questions": _questions,
        },
        {  # each format's own: the append tests which it holds
            "precision": _PRECISION,
            "snapshot": _STR_OR_NULL,
            "provider": _STR_OR_NULL,
            "model_requested": _STR_OR_NULL,
            "model_reported": _STR_OR_NULL,
            "revision": _STR_OR_NULL,
            "runtime": _or_null(_VERSIONS),
            "claimed": _CLAIMED,
        },
    ),
    "round": _shape({"round": _INT, "cost": _NUMBER, "deadline": _BOOL}),
    "certificate": _shape({"round": _INT}),  # a record before format 11's
    "plan": _then_kind(
        _PLAN_KINDS,
        "a plan kind",
        _shape(
            {
                "kind": _STR,
                "steps": _list_of(_step),
                "reason": _STR_OR_NULL,
                "reply": _STR_OR_NULL,
                "cause": _or_null(_cause),
            },
            {
                "slots": _OBJECT,
                "rows": _LIST,
                "derivation": _LIST,
                "context": _or_null(cast(_Check, _plan_context)),
            },
        ),
    ),
    "verdict": cast(_Check, _verdict_shape),
    "cause": cast(_Check, _cause_item_shape),
}


# ---------------------------------------------------------------------------------------------
# Grounded refs, admitted only where the record holds one under a grounded declared ref


def _grounded(ref: Any) -> bool:
    if type(ref) is not str:
        return False
    try:
        return parse_ref(ref).candidate is not None
    except ValueError:  # not a ref: a role name, rule:N or step:N
        return False


def _cause_refs(cause: Any, place: str) -> list[tuple[str, Any, bool]]:
    return [(f"{place}'s refs", r, True) for r in cast("dict[str, Any]", cause)["refs"]]


def _ref_places(
    kind: str, item: dict[str, Any], fmt: int = SETS_FORMAT
) -> list[tuple[str, Any, bool]]:
    """Each place of an item that redaction rewrites a grounded ref in, and an entry's
    ``read``, which holds none: an entry's ref, a cause's refs, an origin's ref, a
    requirement's ref and a failure's ref, each with whether it may hold a grounded ref: an
    entry's ref and every cause's refs, wherever the cause stands, may. The item has passed
    its shape check."""
    places: list[tuple[str, Any, bool]] = []
    if kind == "entry":
        places.append(("its ref", item["ref"], True))
        if "marker" in item:
            places += _cause_refs(item["marker"]["cause"], "its marker's cause")
        places += [("its read", r, False) for r in item.get("read", ())]
    elif kind == "call" and type(item["outcome"]) is dict:
        places += _cause_refs(item["outcome"]["failed"], "its outcome's cause")
    elif kind == "cause":
        places += _cause_refs(item["cause"], "its cause")
    elif kind == "plan":
        if item["cause"] is not None:
            places += _cause_refs(item["cause"], "its cause")
        places += _context_places(item)
        for n, step in enumerate(cast("list[dict[str, Any]]", item.get("steps", [])), 1):
            for name, origin in cast("dict[str, Any]", step["arguments"]).items():
                if type(origin) is dict and "ref" in origin:
                    ref: Any = cast("dict[str, Any]", origin)["ref"]
                    # A grounded plan's expanded origin, from format 7, with no field path.
                    admitted = fmt >= SETS_FORMAT and not _has_fields(ref)
                    places.append((f"step {n}'s argument {name!r}", ref, admitted))
            for r in cast("list[dict[str, Any]]", step["requirements"]):
                places.append((f"step {n}'s requirement", r["ref"], False))
    elif kind == "verdict":
        for i, failure in enumerate(cast("list[dict[str, Any]]", item["failures"])):
            places.append((f"failure {i}'s ref", failure["ref"], False))
            if failure["requirement"] is not None:
                places.append((f"failure {i}'s requirement", failure["requirement"]["ref"], False))
    return places


def _context_places(item: dict[str, Any]) -> list[tuple[str, Any, bool]]:
    """Each of a ``plan`` item's context entry's ref, which holds no grounded ref, and its
    marker's cause refs."""
    places: list[tuple[str, Any, bool]] = []
    for i, entry in enumerate(_context_entries(item)):
        places.append((f"context entry {i}'s ref", entry["ref"], False))
        if entry["marker"] is not None:
            places += _cause_refs(entry["marker"]["cause"], f"context entry {i}'s marker")
    return places


def _context_entries(item: dict[str, Any]) -> list[dict[str, Any]]:
    """A ``plan`` item's context entries, none when it holds no block. The item has passed its
    shape check."""
    context = item.get("context")
    return [] if context is None else cast("list[dict[str, Any]]", context["entries"])


def _grounded_refs(
    kind: str,
    item: dict[str, Any],
    grounded: Mapping[str, str],
    trees: Mapping[str, Any],
    where: str,
    fmt: int = SETS_FORMAT,
) -> None:
    """Refuse a grounded ref outside the places a record admits one, a step argument's from
    format 7, whose declared ref is not a key of the ``settings`` item's ``grounded``, or
    whose field path names a field its declared ref's tree, of ``trees``, does not hold."""
    for place, ref, admitted in _ref_places(kind, item, fmt):
        if not _grounded(ref):
            continue
        if not admitted:
            raise _LedgerError(f"{where}: {place} {ref!r} is a grounded ref, which it never holds")
        parsed = parse_ref(ref)  # a grounded ref, so in the grammar; a field path may follow
        declared = f"{parsed.level}:{parsed.name}"
        if declared not in grounded:
            raise _LedgerError(
                f"{where}: {place} {ref!r} is a grounded ref whose declared ref is not grounded "
                "in the settings"
            )
        tree: Any = trees.get(declared)
        for name in parsed.fields:  # a slot's needs key keeps its field path
            if type(tree) is not dict or name not in tree:
                raise _LedgerError(
                    f"{where}: {place} {ref!r} names a field its {_tree_word(fmt)} does not hold"
                )
            tree = cast("dict[str, Any]", tree)[name]


# ---------------------------------------------------------------------------------------------
# Class trees and shape trees
#
# A record before format 9 holds each ref's class tree under ``classes``; from format 9 its
# shape tree under ``shapes``, the same structure with ``SHAPE_LEAF`` at every leaf. Every
# structural check reads the one the record's format holds.


class _ClassName(enum.StrEnum):
    """The three redaction classes."""

    open = "open"
    identifier = "identifier"
    content = "content"


_CLASS_NAMES = frozenset(_ClassName)


def _tree_member(fmt: int) -> str:
    """The ``settings`` item's member holding each ref's tree in a format-``fmt`` record."""
    return "classes" if fmt < SHAPES_FORMAT else "shapes"


def _leaf_word(fmt: int) -> str:
    """What a format-``fmt`` record's tree holds at a leaf, in a refusal."""
    return "class name" if fmt < SHAPES_FORMAT else "leaf"


def _tree_word(fmt: int) -> str:
    """What a format-``fmt`` record's tree is called in a refusal."""
    return "class tree" if fmt < SHAPES_FORMAT else "shape tree"


def _trees(item: dict[str, Any], fmt: int) -> dict[str, Any]:
    """A ``settings`` item's trees, from the member its format holds; the format check has
    passed it."""
    return cast("dict[str, Any]", item[_tree_member(fmt)])


def _check_trees(item: dict[str, Any], fmt: int, where: str) -> None:
    """Refuse a ``settings`` item's ``shapes`` before format 9 and its ``classes`` from it, the
    absence of the one its format holds, and from format 9 a malformed shape tree."""
    held = _tree_member(fmt)
    refused = "shapes" if fmt < SHAPES_FORMAT else "classes"
    if refused in item:
        raise _LedgerError(f"{where} holds {refused}, which a format-{fmt} record does not")
    if held not in item:
        raise _LedgerError(f"{where} has no {held!r} member")
    if fmt >= SHAPES_FORMAT:  # every shape tree, whether or not an entry is held to it
        for ref, tree in cast("dict[str, Any]", item[held]).items():
            if _tree_malformed(tree, fmt):
                raise _LedgerError(f"{where}'s shape tree of {clipped(ref)} is malformed")


def _tree_malformed(tree: Any, fmt: int) -> bool:
    """Whether a tree is not of its format's form: an object of trees, a one-member list of
    one, or a leaf, a class name before format 9 and ``SHAPE_LEAF`` from it."""
    if type(tree) is str:
        return tree not in _CLASS_NAMES if fmt < SHAPES_FORMAT else tree != SHAPE_LEAF
    if type(tree) is dict:
        return any(_tree_malformed(t, fmt) for t in cast("dict[str, Any]", tree).values())
    if type(tree) is list:
        members = cast("list[Any]", tree)
        return len(members) != 1 or _tree_malformed(members[0], fmt)
    return True


def _misfit(value: Any, tree: Any, where: str) -> str | None:
    """Where ``value`` does not fit the well-formed ``tree``, or ``None`` when it fits."""
    if value is None:
        return None
    if type(value) is list:
        for i, member in enumerate(cast("list[Any]", value)):
            found = _misfit(member, tree, f"{where}[{i}]")
            if found is not None:
                return found
        return None
    if type(tree) is str:
        return None
    if type(value) is not dict:
        return f"{where} is not an object, as its tree needs"
    members = cast("dict[str, Any]", value)
    if type(tree) is dict:
        nodes = cast("dict[str, Any]", tree)
        for key, member in members.items():
            if key not in nodes:
                return f"{where} has the key {key!r}, which its tree does not list"
            found = _misfit(member, nodes[key], f"{where}[{key!r}]")
            if found is not None:
                return found
        return None
    beneath = cast("list[Any]", tree)[0]
    for key, member in members.items():
        found = _misfit(member, beneath, f"{where}[{key!r}]")
        if found is not None:
            return found
    return None


# ---------------------------------------------------------------------------------------------
# unhashed shapes

_KEYED = frozenset({"calls", "exceptions", "reads"})
_INVALID_NAMES = frozenset(
    {
        "code",
        "snapshot",
        *HASHED_DETAILS,
        "claimed",
        "usage",
        "attempts",
        "request_id",
        "calibrated",
        "missing",
        "clients",
        "truncated",
        "warnings",
        "extras",
    }
)
_NUMBERS = _kind(
    lambda v: type(v) is dict and all(_is_number(n) for n in cast("dict[str, Any]", v).values()),
    "an object of numbers",
)


def _unexpected(value: Any, where: str) -> None:
    _STRINGS(value, where)
    if not value:
        raise _LedgerError(f"{where} is empty; an empty member is not written")


def _invalid(value: Any, where: str) -> None:
    _OBJECT(value, where)
    if not value:
        raise _LedgerError(f"{where} is empty; an empty member is not written")
    for name, text in cast("dict[str, Any]", value).items():
        if name not in _INVALID_NAMES:
            raise _LedgerError(f"{where} has the key {name!r}, which is not a known member")
        _STR(text, f"{where}[{name!r}]")


def _sums(value: Any, where: str) -> None:
    _OBJECT(value, where)
    if not value:
        raise _LedgerError(f"{where} is empty; an empty member is not written")
    for key, number in cast("dict[str, Any]", value).items():
        _NUMBER(number, f"{where}[{clipped(key)}]")


def _truncated(value: Any, where: str) -> None:
    """The refs a binding reported cut short: a non-empty list of strings, distinct and in
    code-point order."""
    _STRINGS(value, where)
    if not value:
        raise _LedgerError(f"{where} is empty; an empty member is not written")
    for before, after in itertools.pairwise(cast("list[str]", value)):
        if before >= after:
            raise _LedgerError(
                f"{where}: {clipped(before)}, {clipped(after)} are not distinct and in code-point "
                "order"
            )


def _warnings(value: Any, where: str) -> None:
    """The binding's warning lines: a non-empty list of strings, in its order."""
    _STRINGS(value, where)
    if not value:
        raise _LedgerError(f"{where} is empty; an empty member is not written")


def _missing(value: Any, where: str) -> None:
    _OBJECT(value, where)
    if not value:
        raise _LedgerError(f"{where} is empty; an empty member is not written")
    for name, reason in cast("dict[str, Any]", value).items():
        if name not in RECORDED_DETAILS:
            raise _LedgerError(f"{where} has the key {clipped(name)}, which names no detail")
        if type(reason) is not str or reason not in REASONS:
            raise _LedgerError(f"{where}[{name!r}] is not a reason of the provenance profile")


def _extras(value: Any, where: str) -> None:
    """A binding's per-request objects: a list of objects, one not empty, in its order."""
    _LIST(value, where)
    for i, member in enumerate(cast("list[Any]", value)):
        _OBJECT(member, f"{where}[{i}]")
    if not any(cast("list[Any]", value)):
        raise _LedgerError(f"{where} is empty; an empty member is not written")


_CALL_REQUIRED: dict[str, _Check] = {
    "start": _STR,
    "latency": _NUMBER,
    "usage": _or_null(_NUMBERS),
    "attempts": _INT_OR_NULL,
}
"""A ``calls`` entry's members every format holds."""

_CALL_OPTIONAL: dict[str, _Check] = {
    "unexpected": _unexpected,
    "invalid": _invalid,
    "sums": _sums,
    "truncated": _truncated,
    "warnings": _warnings,
    "request_id": _STR,
    "calibrated": _BOOL,
    "missing": _missing,
    "clients": _VERSIONS,
    "extras": _extras,
}
"""A ``calls`` entry's other members, each written only when it holds something; the format
check refuses one its format does not have."""


def _call_entry(value: Any, where: str) -> None:
    _members(value, where, _CALL_REQUIRED, _CALL_OPTIONAL)


def _sums_keys(
    entry: dict[str, Any], questions: Mapping[str, str], grounded: Mapping[str, str], where: str
) -> None:
    """Refuse a ``sums`` key or a ``truncated`` ref that names no key of its call item's
    ``questions``, looked up with any grounded bracket removed, and in this engine a grounded one.
    The entry has passed its shape check."""
    named = [("sums", key) for key in cast("dict[str, Any]", entry.get("sums", {}))]
    named += [("truncated", ref) for ref in cast("list[str]", entry.get("truncated", []))]
    for member, key in named:
        try:
            found = declared_ref(key) in questions
        except ValueError:  # not a ref
            found = False
        what = "key" if member == "sums" else "ref"
        if not found:
            raise _LedgerError(
                f"{where}'s {member!r} has the {what} {clipped(key)}, which names no key of its "
                "call item's questions"
            )
        if _grounded(key) and declared_ref(key) not in grounded:
            raise _LedgerError(
                f"{where}'s {member!r} {what} {clipped(key)} is a grounded ref whose declared ref "
                "is not grounded in the settings"
            )


def _exception_entry(value: Any, where: str) -> None:
    _members(value, where, {"type": _STR, "message": _STR, "traceback": _STR})


_KEYED_ENTRY: dict[str, _Check] = {
    "calls": _call_entry,
    "exceptions": _exception_entry,
    "reads": _STR,
}


# The item kinds each keyed member's log index names.
# A ``plan`` item, and so an index naming one, is in records of formats 1 to 7 only.
_KEYED_KINDS: dict[str, frozenset[str]] = {
    "calls": frozenset({"call"}),
    "exceptions": frozenset({"call", "entry", "plan"}),
    "reads": frozenset({"entry", "plan"}),
}
_INDEX_KEY = re.compile(r"0|[1-9][0-9]*")


def _check_grounded(item: dict[str, Any], fmt: int, where: str) -> None:
    """Refuse a ``settings`` item's ``grounded`` before format 6 or its absence from it, and a
    map that is not keyed by declared refs that are keys of ``providers``, each naming a set:
    from format 7 a key of ``sets``, before it a key of ``providers``, not itself grounded,
    whose class tree is a class name."""
    if fmt < GROUNDED_FORMAT:
        if "grounded" in item:
            raise _LedgerError(f"{where} holds grounded, which a format-{fmt} record does not")
        _check_sets(item, fmt, where)  # which refuses sets before format 7
        return
    if "grounded" not in item:
        raise _LedgerError(f"{where} has no 'grounded' member")
    grounded = cast("dict[str, Any]", item["grounded"])
    providers = cast("dict[str, Any]", item["providers"])
    trees = _trees(item, fmt)
    sets = _check_sets(item, fmt, where)
    for key, set_ref in grounded.items():
        if not _declared(key) or key not in providers:
            raise _LedgerError(
                f"{where}'s grounded has the key {key!r}, not a provided declared ref"
            )
        if (
            type(set_ref) is not str
            or not _declared(set_ref)
            or set_ref not in providers
            or set_ref in grounded
        ):
            raise _LedgerError(
                f"{where}'s grounded names {set_ref!r} for {key!r}, not an ungrounded provided ref"
            )
        if sets is not None:
            if set_ref not in sets:
                raise _LedgerError(f"{where}'s grounded names {set_ref!r}, which is no key of sets")
        elif type(trees.get(set_ref)) is not str:  # format 6 only: a class tree
            raise _LedgerError(
                f"{where}'s grounded names {set_ref!r}, whose class tree is not a class name"
            )


def _check_cap(settings: dict[str, Any], fmt: int, where: str) -> None:
    """Refuse a ``settings`` item's run settings holding ``certificate_cap`` from format 11, or
    lacking it before."""
    if fmt >= NAMELESS_FORMAT:
        if "certificate_cap" in settings:
            raise _LedgerError(
                f"{where}'s settings hold certificate_cap, which a format-{fmt} record does not"
            )
    elif "certificate_cap" not in settings:
        raise _LedgerError(f"{where}'s settings have no 'certificate_cap' member")


def _check_policy(item: dict[str, Any], fmt: int, where: str) -> None:
    """Refuse a ``settings`` item's ``policy`` outside formats 8 to 10 or its absence from it
    within them, and one that is not a ``d:`` key of ``providers`` with no field path, or that
    is a key of ``grounded``."""
    if not POLICY_FORMAT <= fmt < NAMELESS_FORMAT:
        if "policy" in item:
            raise _LedgerError(f"{where} holds policy, which a format-{fmt} record does not")
        return
    if "policy" not in item:
        raise _LedgerError(f"{where} has no 'policy' member")
    policy = cast(str, item["policy"])
    providers = cast("dict[str, Any]", item["providers"])
    if not (_declared(policy) and policy.startswith("d:") and policy in providers):
        raise _LedgerError(f"{where}'s policy {clipped(policy)} is not a d: key of its providers")
    if policy in cast("dict[str, Any]", item.get("grounded", {})):
        raise _LedgerError(f"{where}'s policy {clipped(policy)} is a grounded declared ref")


def _check_broken(item: dict[str, Any], fmt: int, where: str) -> None:
    """Refuse a ``t:state`` entry holding a marker before format 8, and from it one that is
    not ``Unavailable`` with an entry cause holding the refs decide gives it: ``raised``
    naming ``codec``, ``invalid-return`` naming ``t:state``, or ``design-changed`` naming
    nothing."""
    if fmt < POLICY_FORMAT:
        raise _LedgerError(f"{where} is a t:state entry holding a marker; the state is a value")
    marker = cast("dict[str, Any]", item["marker"])
    code, refs = marker["cause"]["code"], marker["cause"]["refs"]
    if marker["kind"] != "Unavailable" or code not in _ENTRY_CAUSES:
        raise _LedgerError(
            f"{where} is a t:state entry holding a marker other than Unavailable with an entry "
            "cause: raised, invalid-return or design-changed"
        )
    if refs != _ENTRY_CAUSES[code]:
        shown = ", ".join(clipped(r) for r in refs[:3]) + (", ..." if len(refs) > 3 else "")
        raise _LedgerError(
            f"{where}: its {code} cause names [{shown}]; a broken entry's names "
            f"{_ENTRY_CAUSES[code]!r}"
        )


def _check_sets(item: dict[str, Any], fmt: int, where: str) -> dict[str, Any] | None:
    """Refuse a ``settings`` item's ``sets`` before format 7 or its absence from it, and a map
    that is not keyed by declared refs that are keys of ``providers``, each value null where
    the set's tree is a leaf, or a field of its member record's tree whose node is a leaf. The
    map, from format 7; ``None`` before it."""
    if fmt < SETS_FORMAT:
        if "sets" in item:
            raise _LedgerError(f"{where} holds sets, which a format-{fmt} record does not")
        return None
    if "sets" not in item:
        raise _LedgerError(f"{where} has no 'sets' member")
    sets = cast("dict[str, Any]", item["sets"])
    providers = cast("dict[str, Any]", item["providers"])
    trees = _trees(item, fmt)
    for key, field in sets.items():
        if not _declared(key) or key not in providers:
            raise _LedgerError(f"{where}'s sets has the key {key!r}, not a provided declared ref")
        tree = trees.get(key)
        if field is None:
            fits = type(tree) is str
        else:
            fits = (
                type(field) is str
                and type(tree) is dict
                and type(cast("dict[str, Any]", tree).get(field)) is str
            )
        if not fits:
            raise _LedgerError(
                f"{where}'s sets names {field!r} for {key!r}, which is not null over a "
                f"{_leaf_word(fmt)} or a field of its member record's tree"
            )
    return sets


def _has_fields(ref: object) -> bool:
    """Whether ``ref`` is a ref with a field path."""
    if type(ref) is not str:
        return False
    try:
        return bool(parse_ref(ref).fields)
    except ValueError:
        return False


def _declared(ref: object) -> bool:
    """Whether ``ref`` is a ref with no grounded bracket and no field path."""
    if type(ref) is not str:
        return False
    try:
        parsed = parse_ref(ref)
    except ValueError:
        return False
    return parsed.candidate is None and not parsed.fields


def _check_unhashed(
    member: str,
    value: Any,
    kinds: list[str],
    questions: Mapping[int, Mapping[str, str]],
    fmt: int,
    grounded: Mapping[str, str],
) -> None:
    """Refuse a known ``unhashed`` member whose shape is not the observer's, or a key of a keyed
    member that is not a decimal log index naming an item of ``kinds``, the log's item kinds
    so far, of the kind the member is keyed by, or a ``calls`` entry's ``sums`` key that
    names no key of its call item's ``questions``, kept by index; an unknown member is kept
    as written."""
    where = f"unhashed {member!r}"
    if member == "turn":
        _members(value, where, {"start": _STR}, {"end": _STR})
    elif member in ("engine", "codec"):
        _STR(value, where)
    elif member in _KEYED:
        _OBJECT(value, where)
        for key, entry in cast("dict[str, Any]", value).items():
            if not _INDEX_KEY.fullmatch(key):
                raise _LedgerError(
                    f"{where} has the key {clipped(key)}, which is no log index in decimal"
                )
            # A key longer than the log's length names no item; int() is never given more.
            index = len(kinds) if len(key) > len(str(len(kinds))) else int(key)
            if index >= len(kinds) or kinds[index] not in _KEYED_KINDS[member]:
                named = kinds[index] if index < len(kinds) else "no item"
                raise _LedgerError(
                    f"{where} has the key {key!r}, which names {named}, not an item of the kind "
                    f"{', '.join(sorted(_KEYED_KINDS[member]))}"
                )
            _KEYED_ENTRY[member](entry, f"{where}[{key!r}]")
            if member == "calls":
                _call_entry_format(entry, fmt, f"{where}[{key!r}]")
                _sums_keys(entry, questions[index], grounded, f"{where}[{key!r}]")


def _call_entry_format(entry: dict[str, Any], fmt: int, where: str) -> None:
    """Refuse a ``calls`` entry's member, or ``invalid`` key, that the record's format does not
    have. The entry has passed its shape check."""
    invalid = cast("dict[str, Any]", entry.get("invalid", {}))
    since = (
        ("truncated", EXTRACTION_FORMAT),
        ("warnings", WARNINGS_FORMAT),
        ("precision", PRECISION_FORMAT),
        ("extras", EXTRAS_FORMAT),
        *((name, PROFILE_FORMAT) for name in _PROFILE_ONLY),
        *((name, PROFILE_FORMAT) for name in _CALLS_PROFILE),
    )
    for name, first in since:
        if fmt < first and (name in entry or name in invalid):
            raise _LedgerError(f"{where} holds {name}, which a format-{fmt} record does not")
    if fmt >= PROFILE_FORMAT and "snapshot" in invalid:
        raise _LedgerError(f"{where} holds snapshot, which a format-{fmt} record does not")
    missing = cast("dict[str, Any]", entry.get("missing", {}))
    if fmt >= UNCALIBRATED_FORMAT and any("calibrated" in m for m in (entry, invalid, missing)):
        raise _LedgerError(f"{where} holds calibrated, which a format-{fmt} record does not")
    if fmt >= EXTRAS_FORMAT and f"usage.{PASSES}" in missing:
        raise _LedgerError(f"{where} holds usage.{PASSES}, which a format-{fmt} record does not")
    usage = entry.get("usage")
    keys = USAGE_KEYS if fmt >= EXTRAS_FORMAT else RECORDED_USAGE_KEYS
    if fmt >= POLICY_FORMAT and type(usage) is dict:
        for key in cast("dict[str, Any]", usage):
            if key not in keys:
                raise _LedgerError(
                    f"{where} holds the usage key {clipped(key)}, which a format-{fmt} record "
                    "does not"
                )
    attempts, extras = entry.get("attempts"), cast(object, entry.get("extras"))
    if type(attempts) is int and type(extras) is list and len(cast("list[Any]", extras)) > attempts:
        raise _LedgerError(
            f"{where} holds more objects than its {attempts} attempts in extras; a call holds one "
            "per request it sent"
        )


def _codes(kind: str, item: dict[str, Any]) -> list[tuple[str, str]]:
    """Each place of an item a cause code stands, and the code. The item has passed its shape
    check."""
    places: list[tuple[str, Any]] = []
    if kind == "entry" and "marker" in item:
        places.append(("its marker's cause", item["marker"]["cause"]))
    elif kind == "call" and type(item["outcome"]) is dict:
        places.append(("its outcome's cause", cast(object, item["outcome"]["failed"])))
    elif (kind == "plan" and item["cause"] is not None) or kind == "cause":
        places.append(("its cause", item["cause"]))
    if kind == "plan":
        for i, entry in enumerate(_context_entries(item)):
            if entry["marker"] is not None:
                places.append((f"context entry {i}'s marker's cause", entry["marker"]["cause"]))
    return [(place, cast(str, cause["code"])) for place, cause in places]


# ---------------------------------------------------------------------------------------------
# The ledger

_STATE_NODE = ("state",)

_Grow = tuple[Callable[[], None], Callable[[], None]]
"""A change the commit makes in place, and its undo."""

# Phases of the kind order.
_EMPTY, _DESIGNED, _SETTLED, _BODY, _PLANNED, _VERDICT, _CAUSED = range(7)


class Ledger:
    """The open ledger: no public name. Decide opens it and closes it; ``read_record`` builds one
    to check a stored record."""

    def __init__(self, observer: Observer | None = None) -> None:
        self._observer = observer
        self._items: list[dict[str, Any]] = []  # the stored copies, handed to the observer
        self._bytes: list[bytes] = []
        self._kinds: list[str] = []  # each item's kind, kept apart from the stored copies
        self._unhashed: dict[str, Any] = {}
        self._record: Record | None = None
        self.observer_error: BaseException | None = None
        """The exception the observer call raised: the observer's mark. Set once,
        never cleared; decide tells the observer's exception from another by identity."""
        # Check state, taken off each copy before the observer sees it.
        self._phase = _EMPTY
        self._providers: dict[str, bytes] = {}
        # Each ref's tree: its class tree before format 9, its shape tree from it.
        self._trees: dict[str, Any] = {}
        self._grounded: dict[str, str] = {}
        self._sets: dict[str, str | None] = {}
        self._policy: str | None = None  # the settings item's policy, formats 8 to 10
        self._broken: dict[str, Any] | None = None  # a marker t:state entry's marker
        self._round = 0
        self._round_ended = False
        self._round_has_entry = False
        self._round_calls: set[int] = set()
        self._round_bound = 0
        self._cut: int | None = None  # the round whose round item has deadline true
        self._sources: dict[str, int] = {}  # each listed source id, by its call item's index
        self._questions: dict[int, dict[str, str]] = {}  # each call item's questions' kinds
        self._returned: set[int] = set()  # the call items recorded returned
        self._format = 0  # the design item's format, which the rest of the log is read under
        self._written: set[str] = set()
        self._node: tuple[object, ...] | None = None
        self._node_last = ""
        self._done_nodes: set[tuple[object, ...]] = set()

    @property
    def closed(self) -> bool:
        return self._record is not None

    def append(self, item: object) -> int:
        """Check ``item``, store a copy with its canonical bytes, call the observer with the
        index and the stored copy, and return the index; a refusal writes nothing."""
        if self.closed:
            raise _LedgerError("the ledger is closed: nothing is appended after close")
        err = domain_error(item, _ITEM_DEPTH)
        if err is not None:
            raise _LedgerError(f"the item is outside the value domain: {err}")
        copy = _copy(item)
        if type(copy) is not dict:
            raise _LedgerError("the item is not an object")
        stored = cast("dict[str, Any]", copy)
        kind = stored.get("item")
        index = len(self._items)
        where = f"item {index}"
        shape = _SHAPES.get(kind) if type(kind) is str else None
        if shape is None:
            raise _LedgerError(f"{where} is of no item kind the ledger knows: {kind!r}")
        where = f"{where} ({kind})"
        shape(stored, where)
        if kind != "design":
            self._check_format(cast(str, kind), stored, where)
        _grounded_refs(cast(str, kind), stored, self._grounded, self._trees, where, self._format)
        self._check_origins(cast(str, kind), stored, where)
        commit = self._check_order(cast(str, kind), stored, index, where)
        if kind in _ORDERED and self._format >= KEY_ORDER_FORMAT:
            stored = _with_held_order(stored)
        # The copy is the checked item in exact types, so it is encoded with no second walk.
        data = encode_checked(stored)
        try:
            self._items.append(stored)
            self._bytes.append(data)
            self._kinds.append(cast(str, kind))
            commit()  # undoes its own grows if one raises
        except BaseException:
            # Nothing of the item stays: an error past the checks changes nothing either.
            del self._items[index:], self._bytes[index:], self._kinds[index:]
            raise
        if self._observer is not None:
            try:
                self._observer(index, stored)
            except BaseException as exc:
                if self.observer_error is None:
                    self.observer_error = exc
                raise
        return index

    def _check_format(self, kind: str, item: dict[str, Any], where: str) -> None:
        """Refuse a form the log's format does not have: a cause code outside its set, a
        ``certificate`` item or a ``certificate_cap`` run setting from format 11, an entry's
        ``read`` before format 12, beside no ``derivation`` or missing beside one, a call
        item's precision before format 3 or its absence from it, a precision other than an
        integer or null before format 5, a call item's ``snapshot`` from format 5 or the
        profile's members before it, and a described label before format 3. Before the design
        item every kind is refused by the order check."""
        fmt = self._format
        if fmt not in RECORD_FORMATS:
            return  # no design item yet: the order check refuses the item
        for place, code in _codes(kind, item):
            if code not in _CAUSE_CODES[fmt]:
                raise _LedgerError(
                    f"{where}: {place}'s code {code!r} is not in format {fmt}'s cause set"
                )
        if kind in ("plan", "verdict") and fmt >= POLICY_FORMAT:
            raise _LedgerError(f"{where}: a format-{fmt} record holds no {kind} item")
        if kind == "certificate" and fmt >= NAMELESS_FORMAT:
            raise _LedgerError(f"{where}: a format-{fmt} record holds no {kind} item")
        if kind == "plan":
            self._check_context(item, fmt, where)
        if kind == "settings":
            _check_trees(item, fmt, where)
            _check_grounded(item, fmt, where)
            _check_policy(item, fmt, where)
            _check_cap(item["settings"], fmt, where)
        if kind == "entry" and item["ref"] == _STATE and "marker" in item:
            _check_broken(item, fmt, where)
        if kind == "entry":
            _check_read(item, fmt, where)
        if kind != "call":
            return
        if fmt >= PRECISION_FORMAT and "precision" not in item:
            raise _LedgerError(f"{where} has no 'precision' member")
        if fmt < PRECISION_FORMAT and "precision" in item:
            raise _LedgerError(f"{where} holds precision, which a format-{fmt} record does not")
        if fmt < PROFILE_FORMAT and type(item.get("precision")) not in (int, type(None)):
            raise _LedgerError(
                f"{where}'s precision is not an integer or null, which a format-{fmt} record's is"
            )
        held = ("snapshot",) if fmt < PROFILE_FORMAT else _PROFILE_ONLY
        refused = _PROFILE_ONLY if fmt < PROFILE_FORMAT else ("snapshot",)
        for name in held:
            if name not in item:
                raise _LedgerError(f"{where} has no {name!r} member")
        for name in refused:
            if name in item:
                raise _LedgerError(f"{where} holds {name}, which a format-{fmt} record does not")
        if fmt >= UNCALIBRATED_FORMAT and "calibrated" in item.get("claimed", ()):
            raise _LedgerError(f"{where} claims calibrated, which a format-{fmt} record does not")
        if fmt >= EXTRAS_FORMAT and f"usage.{PASSES}" in item.get("claimed", ()):
            raise _LedgerError(
                f"{where} claims usage.{PASSES}, which a format-{fmt} record does not"
            )
        for name in NAME_DETAILS if fmt >= EXTRAS_FORMAT else ():
            value = item.get(name)
            if type(value) is str and any(c in LINE_BOUNDARIES for c in value):
                raise _LedgerError(
                    f"{where}'s {name} holds a line boundary, which a format-{fmt} record's does "
                    "not: it names one"
                )
        if fmt < NOUL_DESCRIPTION_FORMAT and any(
            q["kind"] == AnswerKind.noul and q["labels"] is not None
            for q in cast("dict[str, Any]", item["questions"]).values()
        ):
            raise _LedgerError(
                f"{where}: its questions declare a noul's labels, which a format-{fmt} record "
                "does not"
            )
        label_sets = [
            q["labels"]
            for q in cast("dict[str, Any]", item["questions"]).values()
            if type(q["labels"]) is dict
        ]
        if label_sets and fmt < CANDIDATE_FORMAT:
            raise _LedgerError(
                f"{where}: its questions declare a candidate-valued label set, which a "
                f"format-{fmt} record does not"
            )
        if any("at" not in s for s in label_sets):
            raise _LedgerError(f"{where}: a candidate-valued label set has no 'at' member")
        if fmt < DESCRIPTION_FORMAT and _described(item["questions"]):
            raise _LedgerError(
                f"{where}: its questions declare a described label, which a format-{fmt} "
                "record does not"
            )

    # The order checks compute the new check state and return the commit that sets it: the
    # members it adds to the sets and the map kept in place, each grow with its undo, then the
    # values it assigns, so an append costs no copy of them and a refusal, before the commit,
    # changes nothing.

    def _check_order(
        self, kind: str, item: dict[str, Any], index: int, where: str
    ) -> Callable[[], None]:
        phase = self._phase
        if kind in ("design", "settings") and phase > (_EMPTY if kind == "design" else _DESIGNED):
            raise _LedgerError(f"{where}: the {kind} item comes once")
        if phase == _EMPTY and kind != "design":
            raise _LedgerError(f"{where}: the design item comes first")
        if phase == _DESIGNED and kind != "settings":
            raise _LedgerError(f"{where}: the settings item comes second")
        if phase == _VERDICT:
            raise _LedgerError(f"{where}: nothing comes after the verdict item")
        if phase == _CAUSED:
            raise _LedgerError(f"{where}: nothing comes after the cause item")
        if phase == _PLANNED and kind != "verdict":
            raise _LedgerError(f"{where}: only the verdict item comes after the plan item")
        if kind == "verdict" and phase != _PLANNED:
            raise _LedgerError(f"{where}: the verdict item comes after the plan item")
        if (
            phase == _SETTLED
            and kind not in ("plan", "cause")
            and not (kind == "entry" and item["ref"] == _STATE and item["round"] == 0)
        ):
            # A cause here is a cancellation a sync component raised.
            if self._format >= POLICY_FORMAT:
                raise _LedgerError(
                    f"{where}: after the settings item comes the t:state entry in round 0, "
                    "or at a cancellation the cause item"
                )
            raise _LedgerError(
                f"{where}: after the settings item comes the t:state entry in round 0, "
                "at a broken entry the plan item, or at a cancellation the cause item"
            )
        if self._broken is not None:
            self._check_broken_order(kind, item, where)
        if kind == "design":
            fmt = item["format"]
            if fmt not in RECORD_FORMATS:
                raise _LedgerError(f"{where}: the format {fmt} is not one this ledger knows")
            return self._set(_phase=_DESIGNED, _format=fmt)
        if kind == "settings":
            return self._settings(item)
        if kind == "verdict":
            return self._set(_phase=_VERDICT)
        if kind == "plan":
            self._require_round_ended(where)
            return self._set(_phase=_PLANNED)
        if kind == "cause":
            # It may end a round with no round item: a cancellation raised other than at an
            # await keeps every item before it.
            return self._set(_phase=_CAUSED)
        return self._round_item(kind, item, index, where)

    def _check_broken_order(self, kind: str, item: dict[str, Any], where: str) -> None:
        """After a ``t:state`` entry holding a marker, a broken entry's: nothing from format
        11; before it the policy's entry in round 0 with no call, holding that marker, and
        nothing after it."""
        if self._format >= NAMELESS_FORMAT:
            raise _LedgerError(f"{where}: nothing comes after a t:state entry holding a marker")
        if self._policy not in self._written:
            if not (
                kind == "entry"
                and item["ref"] == self._policy
                and item["round"] == 0
                and item["call"] is None
                and item.get("marker") == self._broken
            ):
                raise _LedgerError(
                    f"{where}: after a t:state entry holding a marker comes the policy's entry "
                    "in round 0, with no call, holding that marker"
                )
        else:
            raise _LedgerError(f"{where}: nothing comes after a broken entry's policy entry")

    def _set(self, *grows: "_Grow", **state: object) -> Callable[[], None]:
        def commit() -> None:
            # The grows first, which allocate, each undone in reverse if a later one raises;
            # the assignments, which cannot fail, last.
            undos: list[Callable[[], None]] = []
            try:
                for grow, undo in grows:
                    grow()
                    undos.append(undo)
            except BaseException:
                for undo in reversed(undos):
                    undo()
                raise
            for name, value in state.items():
                setattr(self, name, value)

        return commit

    def _settings(self, item: dict[str, Any]) -> Callable[[], None]:
        # Private copies: the observer may change the stored one.
        # Each provider id is a holder's string, not a value: no size bound.
        providers = {
            k: encode(v, _ITEM_DEPTH) for k, v in cast("dict[str, Any]", item["providers"]).items()
        }
        trees = _copy(_trees(item, self._format))
        grounded = cast("dict[str, str]", _copy(item.get("grounded", {})))
        sets = cast("dict[str, str | None]", _copy(item.get("sets", {})))
        bound = cast(int, item["settings"]["round_bound"])
        return self._set(
            _phase=_SETTLED,
            _policy=cast("str | None", item.get("policy")),
            _providers=providers,
            _trees=trees,
            _grounded=grounded,
            _sets=sets,
            _round_bound=bound,
        )

    def _check_origins(self, kind: str, item: dict[str, Any], where: str) -> None:
        """Refuse an origin holding ``candidate``, and one holding ``set`` before format 7 or
        whose ``set`` names no key of the ``settings`` item's ``sets`` that an earlier entry
        holds a value at, or whose literal does not fit that set's tree. The item has
        passed its shape check."""
        if kind != "plan":
            return
        for n, step in enumerate(cast("list[dict[str, Any]]", item["steps"]), 1):
            for name, origin in cast("dict[str, Any]", step["arguments"]).items():
                if type(origin) is not dict:
                    continue
                at = f"{where}: step {n}'s argument {name!r}"
                members = cast("dict[str, Any]", origin)
                if "candidate" in members:
                    raise _LedgerError(f"{at} is a candidate origin, which a record never holds")
                if "set" not in members:
                    continue
                if self._format < SETS_FORMAT:
                    raise _LedgerError(
                        f"{at} carries set, which a format-{self._format} record does not"
                    )
                set_ref = members["set"]
                if type(set_ref) is not str or set_ref not in self._sets:
                    raise _LedgerError(f"{at} carries set {set_ref!r}, which is no key of sets")
                if not any(
                    i.get("item") == "entry" and i.get("ref") == set_ref and "value" in i
                    for i in self._items
                ):
                    raise _LedgerError(
                        f"{at} carries set {set_ref!r}, at which no earlier entry holds a value"
                    )
                found = _misfit(members.get("literal"), self._trees.get(set_ref), "its literal")
                if found is not None:
                    raise _LedgerError(f"{at}: {found}")

    def _require_round_ended(self, where: str) -> None:
        if self._round >= 1 and not self._round_ended:
            raise _LedgerError(f"{where}: round {self._round} has no round item before it")

    def _round_item(
        self, kind: str, item: dict[str, Any], index: int, where: str
    ) -> Callable[[], None]:
        n: int = item["round"]
        if n == 0 and kind in ("call", "round", "certificate"):
            raise _LedgerError(f"{where}: round 0 has no {kind} item")
        if n < self._round:
            raise _LedgerError(f"{where}: round {n} is below the last round, {self._round}")
        if n > self._round + 1:
            raise _LedgerError(f"{where}: round {n} skips a number after round {self._round}")
        # Interpret stops after the round the deadline cuts and at the round bound.
        if self._cut is not None and n > self._cut:
            raise _LedgerError(
                f"{where}: round {n} comes after round {self._cut}, which the deadline cut"
            )
        if n > self._round_bound:
            raise _LedgerError(f"{where}: round {n} is above the round bound, {self._round_bound}")
        new = n > self._round
        if new:
            self._require_round_ended(where)
        elif self._round_ended:
            what = "two round items" if kind == "round" else "an item after its round item"
            raise _LedgerError(f"{where}: round {n} holds {what}")
        has_entry = False if new else self._round_has_entry
        calls: set[int] = set() if new else self._round_calls
        state: dict[str, object] = {"_phase": _BODY, "_round": n}
        grows: list[_Grow] = []
        if new:
            state.update(_round_ended=False, _round_has_entry=False, _round_calls=calls)
        if kind == "certificate" and not new:
            raise _LedgerError(f"{where}: the certificate item comes first in its round")
        if kind == "round":
            state["_round_ended"] = True
            if item["deadline"] is True:
                state["_cut"] = n
        elif kind == "call":
            if has_entry:
                raise _LedgerError(f"{where}: a call item comes before the entries of its round")
            sources = tuple(self._call_sources(item, where))  # not the copy the observer sees
            asked = {
                ref: cast(str, q["kind"])
                for ref, q in cast("dict[str, dict[str, Any]]", item["questions"]).items()
            }
            if self._format < EXTRACTION_FORMAT and AnswerKind.extraction in asked.values():
                raise _LedgerError(
                    f"{where}: its questions hold an extraction question, which a "
                    f"format-{self._format} record does not"
                )
            questions = self._questions

            def kept() -> None:
                questions[index] = asked

            def unkept() -> None:
                questions.pop(index, None)

            def listed() -> None:
                self._sources.update(dict.fromkeys(sources, index))

            def unlisted() -> None:  # none of them was listed before: the check refuses it
                for sid in sources:
                    self._sources.pop(sid, None)

            grows.append((listed, unlisted))
            grows.append((kept, unkept))
            grows.append((lambda: calls.add(index), lambda: calls.discard(index)))
            if item["outcome"] == OutcomeKind.returned:
                returned = self._returned
                grows.append((lambda: returned.add(index), lambda: returned.discard(index)))
        elif kind == "entry":
            call = item["call"]
            if call is not None and call not in calls:
                raise _LedgerError(f"{where}: its call {call} names no call item of round {n}")
            self._asked(item, None if call is None else self._questions[call], where)
            self._per_ref(item, call, where)
            state["_round_has_entry"] = True
            if item["ref"] == _STATE and "marker" in item:
                state["_broken"] = item["marker"]
            entry_state, entry_grows = self._entry(item, where)
            state.update(entry_state)
            grows += entry_grows
        return self._set(*grows, **state)

    def _asked(self, item: dict[str, Any], questions: Mapping[str, str] | None, where: str) -> None:
        """A ``q:`` entry naming a call item names a question of it; a value entry's answer is
        of a kind its format has and, naming a call item, of the kind that question gives."""
        ref: str = item["ref"]
        try:
            parsed = parse_ref(ref)
        except ValueError:  # not a ref: _entry refuses it with its own message
            return
        if parsed.level != "q":
            return
        kind = item["value"]["kind"] if "value" in item else None
        if self._format < EXTRACTION_FORMAT and kind == AnswerKind.extraction:
            raise _LedgerError(
                f"{where}: an extraction answer, which a format-{self._format} record does not hold"
            )
        if questions is None:
            return
        key = declared_ref(ref)
        if key not in questions:
            raise _LedgerError(f"{where}: {key!r} is not a question of its call item")
        if kind is not None and kind != questions[key]:
            raise _LedgerError(
                f"{where}: its answer's kind {kind!r} is not its question's, {questions[key]!r}"
            )

    def _per_ref(self, item: dict[str, Any], call: int | None, where: str) -> None:
        """A ``timed-out`` or ``raised`` marker on an entry its returned call wrote is the
        binding's provider request, which a record before format 4 does not hold."""
        if self._format >= PER_REF_FORMAT or call is None or call not in self._returned:
            return
        marker = item.get("marker")
        if marker is not None and marker["cause"]["code"] in _PER_REF_CODES:
            raise _LedgerError(
                f"{where}: a {marker['cause']['code']} marker under returned call item {call}, "
                f"which a format-{self._format} record does not hold"
            )

    def _call_sources(self, item: dict[str, Any], where: str) -> list[str]:
        """This call item's sources, none listed before; a source is called once."""
        sources = cast("list[str]", item["sources"])
        for sid in sources:
            earlier = self._sources.get(sid)
            if earlier is not None:
                raise _LedgerError(
                    f"{where}: its sources list {sid!r}, which call item {earlier} lists"
                )
        return sources

    def _check_context(self, item: dict[str, Any], fmt: int, where: str) -> None:
        """A ``plan`` item's ``context``: held from format 5 and refused before it; each
        entry's ref ``t:state`` or a ``d:`` key of the settings' providers, a field path on it
        naming a key at each place of that ref's tree."""
        if fmt < CONTEXT_FORMAT:
            if "context" in item:
                raise _LedgerError(f"{where} holds context, which a format-{fmt} record does not")
            return
        if "context" not in item:
            raise _LedgerError(f"{where} has no 'context' member")
        for i, entry in enumerate(_context_entries(item)):
            ref = cast(str, entry["ref"])
            at = f"{where}: context entry {i}'s ref {clipped(ref)}"
            try:
                parsed = parse_ref(ref)
            except ValueError:
                raise _LedgerError(f"{at} is not a ref") from None
            base = f"{parsed.level}:{parsed.name}"
            if parsed.candidate is not None or not (
                base == _STATE or (parsed.level == "d" and base in self._providers)
            ):
                raise _LedgerError(f"{at} is not t:state or a d: ref of the settings' providers")
            tree: Any = self._trees.get(base)
            for name in parsed.fields:
                if type(tree) is not dict or name not in tree:
                    raise _LedgerError(f"{at} names a field its {_tree_word(fmt)} does not hold")
                tree = cast("dict[str, Any]", tree)[name]

    def _entry(self, item: dict[str, Any], where: str) -> tuple[dict[str, object], list["_Grow"]]:
        ref: str = item["ref"]
        if ref in self._written:
            raise _LedgerError(f"{where}: a second entry for {ref!r}; an entry is written once")
        if ref == _STATE:
            key, node = _STATE, _STATE_NODE
        else:
            try:
                key = declared_ref(ref)
            except ValueError as exc:
                raise _LedgerError(f"{where}: {exc}") from exc
            provider = self._providers.get(key)
            if provider is None:
                raise _LedgerError(f"{where}: {key!r} is not a key of the settings' providers")
            node = ("provider", provider)
        if node == self._node:
            if ref <= self._node_last:
                raise _LedgerError(
                    f"{where}: {ref!r} is not after {self._node_last!r} in code-point order"
                )
            ended = None
        elif node in self._done_nodes:
            raise _LedgerError(f"{where}: {ref!r} is not contiguous with its node's entries")
        else:
            ended = self._node  # the node this entry ends, if any
        if key in self._grounded:
            if ref == key and "value" in item:
                raise _LedgerError(
                    f"{where}: {ref!r} is grounded, so its declared ref holds a marker or nothing"
                )
            if ref != key and key in self._written:
                raise _LedgerError(
                    f"{where}: {ref!r} is written beside the marker at its declared ref {key!r}"
                )
        tree = self._trees.get(key)
        word = _tree_word(self._format)
        if tree is None:
            raise _LedgerError(
                f"{where}: {key!r} has no {word} in the settings' {_tree_member(self._format)}"
            )
        if _tree_malformed(tree, self._format):
            raise _LedgerError(f"{where}: the {word} of {key!r} is malformed")
        if "value" in item:
            misfit = _misfit(item["value"], tree, "the value")
            if misfit is not None:
                raise _LedgerError(f"{where}: {misfit}")

        # Neither is held yet: the checks above refuse a second entry and a done node.
        grows: list[_Grow] = [(lambda: self._written.add(ref), lambda: self._written.discard(ref))]
        if ended is not None:
            done = self._done_nodes
            grows.append((lambda: done.add(ended), lambda: done.discard(ended)))
        return {"_node": node, "_node_last": ref}, grows

    def write_unhashed(self, member: str, value: object, index: int | None = None) -> None:
        """Write ``value`` to ``unhashed``'s ``member``, under the log ``index`` for ``calls``,
        ``exceptions`` and ``reads``; ``turn`` is merged, so ``start`` and then ``end`` are
        written apart. The value is copied with each surrogate escaped, no observer is called,
        and a known member of the wrong shape is refused."""
        if self.closed:
            raise _LedgerError("the ledger is closed: nothing is written after close")
        member = string_data(member)
        # A member is a holder, nesting at most as deep as it stands in the document; a
        # keyed write stands one deeper. A call's usage is a value its producer size-tests.
        limit = _MEMBER_DEPTH - 1 if member in _KEYED else _MEMBER_DEPTH
        copy = _escaped_copy(value, limit)
        err = domain_error(copy, limit)
        if err is not None:
            raise _LedgerError(f"the unhashed {member!r} write is outside the value domain: {err}")
        if member in _KEYED:
            if type(index) is not int:
                raise _LedgerError(f"unhashed {member!r} is written under a log index")
            if not -MAX_INTEGER <= index <= MAX_INTEGER:  # str() of it may be refused
                raise _LedgerError(
                    f"unhashed {member!r} is written under an index of {index.bit_length()} bits, "
                    "which names no item"
                )
            key = str(index)  # a negative index is no log index: the key check refuses it
            existing = cast("dict[str, Any]", self._unhashed.get(member, {}))
            if key in existing:
                raise _LedgerError(f"unhashed {member!r}[{key!r}] is written once")
            new = {**existing, key: copy}
        elif index is not None:
            raise _LedgerError(f"unhashed {member!r} is not keyed by a log index")
        elif member == "turn":
            _OBJECT(copy, "unhashed 'turn'")
            turn = cast("dict[str, Any]", self._unhashed.get("turn", {}))
            again = [name for name in cast("dict[str, Any]", copy) if name in turn]
            if again:
                raise _LedgerError(f"unhashed 'turn'[{again[0]!r}] is written once")
            new = {**turn, **copy}
        else:
            if member in ("engine", "codec") and member in self._unhashed:
                raise _LedgerError(f"unhashed {member!r} is written once")
            new = copy
        self._set_unhashed(member, new)

    def _set_unhashed(self, member: str, value: Any) -> None:
        # The value is in the domain: a write checks its copy, whose keyed and turn members the
        # shapes keep shallow, and the read checks each member before any append.
        _check_unhashed(member, value, self._kinds, self._questions, self._format, self._grounded)
        self._unhashed = {**self._unhashed, member: value}

    def prefix_hash(self, n: int) -> str:
        """The record hash over the log's first ``n`` items."""
        return _prefix_hash(self._bytes, n)

    @property
    def drifted_copies(self) -> tuple[int, ...]:
        """The indices of stored copies that no longer encode to their bytes, re-encoded each
        time it is read: the test that a component changes no value it reads."""
        return tuple(
            i
            for i, (copy, data) in enumerate(zip(self._items, self._bytes, strict=True))
            if not _encodes_to(copy, data)
        )

    def close(self) -> "Record":
        """Close the ledger and return its ``Record``; closing ends no round. A later close
        returns the same record."""
        if self._record is not None:
            return self._record
        if not self._items:
            raise _LedgerError("the ledger closes from its design item on: it holds no item")
        unhashed = encode(self._unhashed, _UNHASHED_DEPTH)
        self._record = Record(_BUILT_BY_LEDGER, tuple(self._bytes), unhashed)
        return self._record


def _encodes_to(value: object, data: bytes) -> bool:
    try:
        return encode(value, _ITEM_DEPTH) == data
    except ValueError:
        return False


# ---------------------------------------------------------------------------------------------
# The closed record

_BUILT_BY_LEDGER = object()


class Record:
    """A closed record: its log's canonical bytes and its ``unhashed`` member. Built only by
    the ledger; ``read_record`` reads a stored one back. Every attribute is derived from the
    bytes at each read and stored nowhere."""

    __slots__ = ("_items", "_unhashed")

    def __init__(self, token: object, items: tuple[bytes, ...], unhashed: bytes) -> None:
        if token is not _BUILT_BY_LEDGER:
            raise TypeError("a Record is built only by the ledger; read one with read_record")
        self._items = items
        self._unhashed = unhashed

    @property
    def document(self) -> bytes:
        """The canonical bytes of the record document, ``{"log": [...], "unhashed": {...}}``;
        from format 3 on also ``hash``, the record hash, derived from the log's bytes."""
        body = b'"log":[' + b",".join(self._items) + b'],"unhashed":' + self._unhashed + b"}"
        if self._format < HASH_FORMAT:
            return b"{" + body
        return b'{"hash":' + encode(self.record_hash) + b"," + body

    @property
    def _format(self) -> int:
        """The design item's format."""
        return cast(int, decode_written(self._items[0])["format"])

    @property
    def record_hash(self) -> str:
        """The record hash over the whole log."""
        return record_hash(self._items)

    @property
    def design_hash(self) -> str:
        """The ``design`` item's ``hash``."""
        return cast(str, decode_written(self._items[0])["hash"])

    @property
    def cause(self) -> dict[str, Any] | None:
        """The derived cause, ``{"code", "refs"}``, or ``None``: the ``cause`` item's; from
        format 8 a broken entry's, the marker ``t:state`` holds; before it a broken plan's."""
        log = self.log
        if log[-1]["item"] == "cause":
            return cast("dict[str, Any]", log[-1]["cause"])
        if self._format >= POLICY_FORMAT:
            for item in log:
                if item["item"] == "entry" and item["ref"] == _STATE and "marker" in item:
                    return cast("dict[str, Any]", item["marker"]["cause"])
            return None
        plans = [item for item in log if item["item"] == "plan"]
        state = any(item["item"] == "entry" and item["ref"] == _STATE for item in log)
        if plans and not state:
            return cast("dict[str, Any] | None", plans[0]["cause"])
        return None

    @property
    def log(self) -> list[dict[str, Any]]:
        """The log's items as plain objects, decoded afresh at each read, each object of an item
        that holds an ``order`` in the order it gives."""
        return [_in_held_order(cast("dict[str, Any]", decode_written(d))) for d in self._items]

    @property
    def entries(self) -> dict[str, dict[str, Any]]:
        """Each entry item of the log, as ``log`` gives it, keyed by its ref, a grounded ref as
        written, in log order, decoded afresh at each read. The ledger writes one entry per ref,
        so nothing is lost."""
        return {cast(str, item["ref"]): item for item in self.log if item["item"] == "entry"}

    @property
    def unhashed(self) -> dict[str, Any]:
        """``unhashed`` as a plain object, decoded afresh at each read."""
        return cast("dict[str, Any]", decode_written(self._unhashed))

    def __repr__(self) -> str:
        return f"Record(record_hash={self.record_hash!r}, items={len(self._items)})"


def finished(log: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a read log is a finished turn's: it holds no ``cause`` item. Only a cancelled
    turn writes one; a turn its observer ended writes none, so its record reads as finished
    however far it got."""
    return not any(item["item"] == "cause" for item in log)


def entry_bytes(log: Sequence[Mapping[str, Any]], ref: str) -> bytes | None:
    """The entry at ``ref`` compared: the canonical bytes of its ``value`` or ``marker`` member,
    keyed by its name, so a marker's cause and refs count; ``None`` when the log holds no entry
    at ``ref``."""
    for item in log:
        if item.get("item") == "entry" and item.get("ref") == ref:
            member = "value" if "value" in item else "marker"
            return encode({member: item[member]}, MAX_DOCUMENT_DEPTH)
    return None


def record_prefix_hash(record: Record, n: int) -> str:
    """The record hash over a closed record's first ``n`` items; no public name."""
    return _prefix_hash(record._items, n)  # pyright: ignore[reportPrivateUsage]


def _prefix_hash(items: list[bytes] | tuple[bytes, ...], n: int) -> str:
    if type(n) is not int or not 0 <= n <= len(items):
        raise _LedgerError(f"a prefix of {described(n)} items is not one of a log of {len(items)}")
    return record_hash(items[:n])


# ---------------------------------------------------------------------------------------------
# The read

_RECORD_MEMBERS = ("log", "unhashed")
_HASH = "hash"


_HASH_LENGTH = len("sha256:") + 64


def _stated(text: str) -> str:
    """A stated hash as a message names it: whole up to a hash's length, else clipped."""
    data = string_data(text)
    return repr(data) if len(data) <= _HASH_LENGTH else clipped(data)


def _named_one_of(key: object, names: tuple[str, ...]) -> bool:
    """Whether a key is a string whose data is one of ``names``, read by its type alone."""
    return issubclass(type(key), str) and string_data(cast(str, key)) in names


def read_record(document: object) -> Record:
    """Read a stored record document, bytes or parsed, into a ``Record``, or raise
    ``InvalidRecord`` naming the first failure."""
    if issubclass(type(document), bytes):
        # Its data through bytes' own slice: no __bytes__ or other override of a subclass runs.
        data = bytes.__getitem__(cast(bytes, document), slice(None))
        try:
            parsed: object = decode(data)
        except ValueError as exc:
            raise InvalidRecord(f"the record document does not parse: {exc}") from exc
    else:
        # Before any other walk: a container at two places would expand at each.
        if shares_a_container(document):
            raise InvalidRecord("the record document holds a list or object at two places")
        if nesting_depth(document, MAX_DOCUMENT_DEPTH) > MAX_DOCUMENT_DEPTH:
            raise InvalidRecord(f"the record document nests more than {MAX_DOCUMENT_DEPTH} deep")
        parsed = document
    try:
        return _read(parsed)
    except _LedgerError as exc:
        raise InvalidRecord(f"the record is invalid: {exc}") from exc


def _read(doc: object) -> Record:
    if type(doc) is not dict:
        raise _LedgerError("the record document is not one JSON object")
    # Each member is found by its key's type and string data, so no code of a key runs; two
    # keys of one string data would make the member found depend on their order.
    names: set[str] = set()
    for key in cast("dict[object, Any]", doc):
        if issubclass(type(key), str):
            data = string_data(cast(str, key))
            if data in names:
                raise _LedgerError(f"two object keys have the string data {clipped(data)}")
            names.add(data)
    log = member_named(cast(object, doc), "log")
    first = cast("list[Any]", log)[0] if (type(log) is list or type(log) is tuple) and log else None
    item = member_named(first, "item")
    if not (issubclass(type(item), str) and string_data(cast(str, item)) == "design"):
        raise _LedgerError("the log has no design item first")
    fmt = member_named(first, "format")
    fmt = None if fmt is MISSING else fmt
    if type(fmt) is not int or fmt not in RECORD_FORMATS:
        known = ", ".join(str(f) for f in sorted(RECORD_FORMATS))
        raise _LedgerError(
            f"the record's format {described(fmt)} is not one this reader knows: {known}"
        )
    members = (*_RECORD_MEMBERS, _HASH) if fmt >= HASH_FORMAT else _RECORD_MEMBERS
    others = [k for k in cast("dict[object, Any]", doc) if not _named_one_of(k, members)]
    if fmt < HASH_FORMAT and any(_named_one_of(k, (_HASH,)) for k in others):
        raise _LedgerError(f"the document holds hash, which a format-{fmt} record does not")
    if others:
        view = (
            ", as a redacted view's is"
            if any(_named_one_of(k, ("redacted",)) for k in others)
            else ""
        )
        shown = "[" + ", ".join(described(k) for k in others) + "]"
        named = "log, unhashed and hash" if fmt >= HASH_FORMAT else "log and unhashed"
        raise _LedgerError(f"the document has members other than {named}{view}: {shown}")
    unhashed = member_named(cast(object, doc), "unhashed")
    if unhashed is MISSING:
        raise _LedgerError("the document has no unhashed member")
    stated = member_named(cast(object, doc), _HASH)
    if fmt >= HASH_FORMAT and stated is MISSING:
        raise _LedgerError(f"the document has no hash member; a format-{fmt} record holds its hash")
    # The domain is checked per item and on unhashed, each value it holds size-tested where
    # it stands before its holder is walked, never on the log as one value.
    for i, item in enumerate(cast("list[Any]", log)):
        # The item as a holder first: it shares no container, so the walk is linear in it.
        err = domain_error(item, _ITEM_DEPTH)
        if err is not None:
            raise _LedgerError(f"log item {i} is outside the value domain: {err}")
        _sized(item, i)
    if type(unhashed) is not dict:
        raise _LedgerError("unhashed is not an object")
    err = domain_error(cast(object, unhashed), _UNHASHED_DEPTH)
    if err is not None:
        raise _LedgerError(f"unhashed is outside the value domain: {err}")
    for i, entry in enumerate(members_of(member_named(cast(object, unhashed), "calls"))):
        for name in ("usage", "warnings", "request_id", "clients", "extras"):  # each a value
            found = member_named(entry, name)
            if found is not MISSING:
                _sized_value(found, f"unhashed 'calls' entry {i}'s {name!r}")
    ledger = Ledger()
    for i, item in enumerate(cast("list[Any]", log)):
        ledger.append(_unordered_item(item, fmt, i))
    for name, value in cast("dict[str, Any]", unhashed).items():
        ledger._set_unhashed(string_data(name), _copy(value))  # pyright: ignore[reportPrivateUsage]
    record = ledger.close()
    # After the log reads: the hash is recomputed from its bytes.
    if fmt >= HASH_FORMAT and type(stated) is not str:
        raise _LedgerError(
            f"the document has a hash that is not a string; a format-{fmt} record holds its hash"
        )
    # Derived from the bytes, never read as truth: a stated hash the log does not give is an
    # edit made without recomputing it.
    if fmt >= HASH_FORMAT and string_data(cast(str, stated)) != record.record_hash:
        raise _LedgerError(
            f"the document's hash {_stated(cast(str, stated))} is not its log's record hash, "
            f"{record.record_hash}"
        )
    return record
