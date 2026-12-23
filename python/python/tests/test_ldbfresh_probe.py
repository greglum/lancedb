# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The LanceDB Authors

# ruff: noqa: E501

"""Probe for the stale-handle write fix. Not for the pull request.

Every case opens handle ``a``, lets handle ``b`` commit, then writes through ``a``.
The same file goes on top of the fix and on top of the tests-only commit.

- With the fix, every test should pass.
- Without it, exactly the names in ``FAILS_WITHOUT_FIX`` should fail, each with the
  output recorded in ``TODAY``.

``EXPECTED`` holds what lancedb 0.43.0b16 printed with an interval of 0. ``PATCHED``
lists the few cases where the fix is not expected to match that, with the reason.
Run it without ``-x``. Request counts are printed, not asserted.
"""

import collections
import contextlib
import hashlib
import io
import re
import sys
import threading
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, NamedTuple, Optional
from urllib.parse import parse_qs, unquote, urlsplit
from xml.sax.saxutils import escape, unescape

import lancedb
import pyarrow as pa
import pytest

ZERO = timedelta(0)
I64 = pa.int64()

EXAMPLE = """\
import tempfile
import lancedb

with tempfile.TemporaryDirectory() as uri:
    db = lancedb.connect(uri)
    a = db.create_table("t", [{"id": 1, "v": 1}])
    b, c, d = (db.open_table("t") for _ in range(3))
    a.add([{"id": k, "v": k} for k in (5, 6, 7)])

    print(b.delete("id = 5"))
    print(c.update(where="id = 6", values={"v": 60}))
    d.merge_insert("id").when_matched_update_all().when_not_matched_insert_all().execute(
        [{"id": 7, "v": 700}]
    )
    print(db.open_table("t").to_arrow().sort_by("id").to_pylist())
"""

EXAMPLE_AFTER = """\
DeleteResult(num_deleted_rows=1, version=3)
UpdateResult(rows_updated=1, version=4)
[{'id': 1, 'v': 1}, {'id': 6, 'v': 60}, {'id': 7, 'v': 700}]
"""


def T(required=(), **columns):
    fields = [pa.field(k, I64, k not in required) for k in columns]
    return pa.table(
        {k: pa.array(v, I64) for k, v in columns.items()}, schema=pa.schema(fields)
    )


def rows(table):
    found = sorted(
        ",".join(f"{k}={v}" for k, v in row.items())
        for row in table.to_arrow().to_pylist()
    )
    return " ".join(found) or "(empty)"


def outcome(call, table):
    """The result as text, or the error without build paths and schema dumps."""
    try:
        return str(call(table))
    except Exception as e:
        message = " ".join(str(e).split())
        message = re.split(r", (?:/|location)|: Schema \{", message)[0]
        return f"{type(e).__name__}: {message}"


class Case(NamedTuple):
    before: Callable  # another handle's commit
    act: Callable  # the write through the stale handle
    switched: bool = True  # does the fix change this write path?
    start: Callable = lambda: T(id=[1, 2], v=[10, 20])
    setup: Optional[Callable] = None


def add5(b):
    b.add(T(id=[5], v=[50]))


def add3(b):
    for k in (5, 6, 7):
        b.add(T(id=[k], v=[k * 10]))


def drop_v(b):
    b.drop_columns(["v"])


def rename_v(b):
    b.alter_columns({"path": "v", "rename": "w"})


def cast_v(b):
    b.alter_columns({"path": "v", "data_type": pa.int32()})


def add_w(b):
    b.add_columns({"w": "v + 1"})


def overwrite(b):
    b.add(T(id=[5], v=[50]), mode="overwrite")


def upsert(data, **options):
    def act(a):
        merge = a.merge_insert("id")
        merge = merge.when_matched_update_all().when_not_matched_insert_all()
        if "use_rte" in options:
            merge = merge.use_rte(options["use_rte"])
        return merge.execute(data)

    return act


def insert_if_absent(a):
    return a.merge_insert("id").when_not_matched_insert_all().execute(UP)


def mirror(a):
    merge = a.merge_insert("id").when_matched_update_all().when_not_matched_insert_all()
    return merge.when_not_matched_by_source_delete().execute(T(id=[1], v=[11]))


def add_index(t, **options):
    t.create_index("id", config=lancedb.index.BTree(), **options)


def twice(call):
    return lambda a: " THEN ".join(str(call(a)) for _ in range(2))


def then_read(call):
    return lambda a: f"{call(a)} | reads v{a.version}, {a.count_rows()} rows"


def fail_then_read(call):
    def act(a):
        with pytest.raises(Exception) as e:
            call(a)
        return f"{e.type.__name__} | reads v{a.version}"

    return act


def by_checkout(a):
    a.checkout(1)
    return a


def by_tag(a):
    a.tags.create("pin", 1)
    a.checkout("pin")
    return a


def at_latest(a):
    a.checkout_latest()
    a.checkout(a.version)
    return a


def pinned(pin, call):
    return lambda a: call(pin(a))


def enable_rte(b):
    b.enable_rte(lancedb.RTEWriteSpec.unsharded())


def rte_upsert_then_read(a):
    return f"{upsert(T(['id'], id=[2, 3], v=[7, 8]))(a)} | reads {rows(a)}"


UP = T(id=[5], v=[99])
TWO = T(id=[1, 6], v=[99, 60])
WIDE = T(id=[1, 6], v=[99, 60], w=[7, 8])
SIX = T(id=[6], v=[60])

CASES = {
    # sweep.py: rows added elsewhere
    "delete": Case(add5, lambda a: a.delete("id = 5")),
    "update": Case(add5, lambda a: a.update(where="id = 5", values={"v": 99})),
    "update all rows": Case(add5, lambda a: a.update(values={"v": 0})),
    "upsert": Case(add5, upsert(UP)),
    "insert if absent": Case(add5, insert_if_absent),
    "mirror": Case(add5, mirror),
    "add append": Case(add5, lambda a: a.add(SIX), False),
    "add overwrite": Case(add5, lambda a: a.add(SIX, mode="overwrite"), False),
    "add_columns": Case(add5, lambda a: a.add_columns({"w": "v + 1"}), False),
    "alter rename": Case(
        add5, lambda a: a.alter_columns({"path": "v", "rename": "w"}), False
    ),
    "alter cast": Case(
        add5, lambda a: a.alter_columns({"path": "v", "data_type": pa.int32()}), False
    ),
    "drop_columns": Case(add5, lambda a: a.drop_columns(["v"]), False),
    "optimize": Case(add5, lambda a: type(a.optimize()).__name__, False),
    "create index": Case(add5, add_index, False),
    # sweep.py: a row changed elsewhere, in a fragment both handles know
    "update, shared row": Case(
        lambda b: b.update(where="id = 1", values={"v": 11}),
        lambda a: a.update(where="id = 1", values_sql={"v": "v + 1"}),
    ),
    "delete by a value set elsewhere": Case(
        lambda b: b.update(where="id = 1", values={"v": 11}),
        lambda a: a.delete("v = 11"),
    ),
    # sweep.py: schema changed elsewhere
    **{
        f"{op} | {change}": Case(before, act, op != "add")
        for op, act in {
            "add": lambda a: a.add(SIX),
            "delete": lambda a: a.delete("v = 10"),
            "update": lambda a: a.update(where="id = 1", values={"v": 99}),
            "upsert": upsert(TWO),
        }.items()
        for change, before in {
            "v dropped": drop_v,
            "v renamed": rename_v,
            "v cast": cast_v,
            "w added": add_w,
        }.items()
    },
    "upsert with w | w added": Case(add_w, upsert(WIDE)),
    "upsert with w | v renamed": Case(rename_v, upsert(T(id=[1, 6], w=[99, 60]))),
    "upsert with w | v renamed, after checkout_latest": Case(
        rename_v,
        lambda a: (a.checkout_latest(), upsert(T(id=[1, 6], w=[99, 60]))(a))[1],
    ),
    "add with w | w added": Case(
        add_w, lambda a: a.add(T(id=[6], v=[60], w=[8])), False
    ),
    "update w | w added": Case(
        add_w, lambda a: a.update(where="id = 1", values={"w": 7})
    ),
    "delete on w | w added": Case(add_w, lambda a: a.delete("w = 11")),
    "add_columns | w added": Case(
        add_w, lambda a: a.add_columns({"x": "v + 2"}), False
    ),
    "drop_columns | w added": Case(add_w, lambda a: a.drop_columns(["v"]), False),
    "alter rename | w added": Case(
        add_w, lambda a: a.alter_columns({"path": "v", "rename": "z"}), False
    ),
    # sweep.py: table overwritten elsewhere
    "add | overwritten": Case(overwrite, lambda a: a.add(SIX), False),
    "delete | overwritten": Case(overwrite, lambda a: a.delete("id = 5")),
    "update | overwritten": Case(
        overwrite, lambda a: a.update(where="id = 5", values={"v": 99})
    ),
    "upsert | overwritten": Case(overwrite, upsert(UP)),
    "delete no match, no other writer": Case(
        lambda b: None, lambda a: a.delete("id = 77")
    ),
    "drop_index | made elsewhere": Case(
        add_index, lambda a: a.drop_index("id_idx"), False
    ),
    # sweep2.py
    "update twice": Case(
        add5, twice(lambda a: a.update(where="id = 5", values={"v": 99}))
    ),
    "delete twice": Case(add5, twice(lambda a: a.delete("id = 5"))),
    "cleanup": Case(
        add3,
        lambda a: a.cleanup_old_versions(ZERO, delete_unverified=True).old_versions,
        False,
    ),
    "optimize with cleanup": Case(
        add3,
        lambda a: (
            type(a.optimize(cleanup_older_than=ZERO, delete_unverified=True)).__name__
        ),
        False,
    ),
    "create branch": Case(add5, lambda a: rows(a.branches.create("x")), False),
    "field metadata": Case(
        lambda b: b.update_field_metadata({"path": "v", "metadata": {"b": "1"}}),
        lambda a: (
            a.update_field_metadata({"path": "v", "metadata": {"a": "1"}}),
            sorted(a.schema.field("v").metadata),
        ),
        False,
    ),
    "tag the handle's version": Case(
        add5,
        lambda a: (a.tags.create("t1", a.version), a.tags.list()["t1"]["version"]),
        False,
    ),
    "set primary key, nullable": Case(
        add5, lambda a: a.set_unenforced_primary_key("id"), False
    ),
    "restore": Case(add5, lambda a: (a.restore(1), a.version), False),
    "replace index": Case(
        lambda b: (add_index(b), add5(b)),
        lambda a: (add_index(a, replace=True), [i.name for i in a.list_indices()]),
        False,
    ),
    "failed delete, then read": Case(
        add5, fail_then_read(lambda a: a.delete("nope = 1"))
    ),
    "no-match delete, then read": Case(add5, then_read(lambda a: a.delete("id = 77"))),
    "no-match update, then read": Case(
        add5, then_read(lambda a: a.update(where="id = 77", values={"v": 1}))
    ),
    # Handles pinned to a version must refuse the write with the same error.
    **{
        f"pinned {how} | {op}": Case(add5, pinned(pin, act))
        for how, pin in {
            "by checkout": by_checkout,
            "by tag": by_tag,
            "at latest": at_latest,
        }.items()
        for op, act in {
            "delete": lambda a: a.delete("id = 5"),
            "update": lambda a: a.update(where="id = 5", values={"v": 9}),
            "upsert": upsert(UP),
            # Skips the RTE lookup, so only the new accessor checks the pin.
            "upsert, use_rte(False)": upsert(UP, use_rte=False),
            "insert if absent": insert_if_absent,
        }.items()
    },
    # Not in the sweeps: another handle turns the RTE on.
    "upsert | RTE enabled": Case(
        enable_rte,
        rte_upsert_then_read,
        start=lambda: T(["id"], id=[1, 2], v=[10, 20]),
        setup=lambda t: t.set_unenforced_primary_key("id"),
    ),
}


def recorded(text):
    """Parse lines of ``name => result => rows``."""
    lines = (line.split(" => ") for line in text.strip().splitlines())
    return {name: (result, found) for name, result, found in lines}


# lancedb 0.43.0b16, interval 0: (result, rows a fresh handle reads).
EXPECTED = recorded("""
delete => DeleteResult(num_deleted_rows=1, version=3) => id=1,v=10 id=2,v=20
update => UpdateResult(rows_updated=1, version=3) => id=1,v=10 id=2,v=20 id=5,v=99
update all rows => UpdateResult(rows_updated=3, version=3) => id=1,v=0 id=2,v=0 id=5,v=0
upsert => MergeResult(version=3, num_updated_rows=1, num_inserted_rows=0, num_deleted_rows=0, num_attempts=1, num_rows=1) => id=1,v=10 id=2,v=20 id=5,v=99
insert if absent => MergeResult(version=3, num_updated_rows=0, num_inserted_rows=0, num_deleted_rows=0, num_attempts=1, num_rows=0) => id=1,v=10 id=2,v=20 id=5,v=50
mirror => MergeResult(version=3, num_updated_rows=1, num_inserted_rows=0, num_deleted_rows=2, num_attempts=1, num_rows=1) => id=1,v=11
add append => AddResult(version=3) => id=1,v=10 id=2,v=20 id=5,v=50 id=6,v=60
add overwrite => AddResult(version=3) => id=6,v=60
add_columns => AddColumnsResult(version=3) => id=1,v=10,w=11 id=2,v=20,w=21 id=5,v=50,w=51
alter rename => AlterColumnsResult(version=3) => id=1,w=10 id=2,w=20 id=5,w=50
alter cast => AlterColumnsResult(version=3) => id=1,v=10 id=2,v=20 id=5,v=50
drop_columns => DropColumnsResult(version=3) => id=1 id=2 id=5
optimize => OptimizeStats => id=1,v=10 id=2,v=20 id=5,v=50
create index => None => id=1,v=10 id=2,v=20 id=5,v=50
update, shared row => UpdateResult(rows_updated=1, version=3) => id=1,v=12 id=2,v=20
delete by a value set elsewhere => DeleteResult(num_deleted_rows=1, version=3) => id=2,v=20
add | v dropped => ValueError: Invalid input, field 'v' does not exist in table schema => id=1 id=2
add | v renamed => ValueError: Invalid input, field 'v' does not exist in table schema => id=1,w=10 id=2,w=20
add | v cast => AddResult(version=3) => id=1,v=10 id=2,v=20 id=6,v=60
add | w added => AddResult(version=3) => id=1,v=10,w=11 id=2,v=20,w=21 id=6,v=60,w=None
delete | v dropped => ColumnNotFoundError: Column 'v' was not found => id=1 id=2
delete | v renamed => ColumnNotFoundError: Column 'v' was not found => id=1,w=10 id=2,w=20
delete | v cast => DeleteResult(num_deleted_rows=1, version=3) => id=2,v=20
delete | w added => DeleteResult(num_deleted_rows=1, version=3) => id=2,v=20,w=21
update | v dropped => ValueError: Invalid input, Column 'v' does not exist in dataset schema => id=1 id=2
update | v renamed => ValueError: Invalid input, Column 'v' does not exist in dataset schema => id=1,w=10 id=2,w=20
update | v cast => UpdateResult(rows_updated=1, version=3) => id=1,v=99 id=2,v=20
update | w added => UpdateResult(rows_updated=1, version=3) => id=1,v=99,w=11 id=2,v=20,w=21
upsert | v dropped => ValueError: Field 'v' not found in target schema => id=1 id=2
upsert | v renamed => ValueError: Field 'v' not found in target schema => id=1,w=10 id=2,w=20
upsert | v cast => MergeResult(version=3, num_updated_rows=1, num_inserted_rows=1, num_deleted_rows=0, num_attempts=1, num_rows=2) => id=1,v=99 id=2,v=20 id=6,v=60
upsert | w added => MergeResult(version=3, num_updated_rows=1, num_inserted_rows=1, num_deleted_rows=0, num_attempts=1, num_rows=2) => id=1,v=99,w=11 id=2,v=20,w=21 id=6,v=60,w=None
upsert with w | w added => MergeResult(version=3, num_updated_rows=1, num_inserted_rows=1, num_deleted_rows=0, num_attempts=1, num_rows=2) => id=1,v=99,w=7 id=2,v=20,w=21 id=6,v=60,w=8
upsert with w | v renamed => MergeResult(version=3, num_updated_rows=1, num_inserted_rows=1, num_deleted_rows=0, num_attempts=1, num_rows=2) => id=1,w=99 id=2,w=20 id=6,w=60
upsert with w | v renamed, after checkout_latest => MergeResult(version=3, num_updated_rows=1, num_inserted_rows=1, num_deleted_rows=0, num_attempts=1, num_rows=2) => id=1,w=99 id=2,w=20 id=6,w=60
add with w | w added => AddResult(version=3) => id=1,v=10,w=11 id=2,v=20,w=21 id=6,v=60,w=8
update w | w added => UpdateResult(rows_updated=1, version=3) => id=1,v=10,w=7 id=2,v=20,w=21
delete on w | w added => DeleteResult(num_deleted_rows=1, version=3) => id=2,v=20,w=21
add_columns | w added => AddColumnsResult(version=3) => id=1,v=10,w=11,x=12 id=2,v=20,w=21,x=22
drop_columns | w added => DropColumnsResult(version=3) => id=1,w=11 id=2,w=21
alter rename | w added => AlterColumnsResult(version=3) => id=1,z=10,w=11 id=2,z=20,w=21
add | overwritten => AddResult(version=3) => id=5,v=50 id=6,v=60
delete | overwritten => DeleteResult(num_deleted_rows=1, version=3) => (empty)
update | overwritten => UpdateResult(rows_updated=1, version=3) => id=5,v=99
upsert | overwritten => MergeResult(version=3, num_updated_rows=1, num_inserted_rows=0, num_deleted_rows=0, num_attempts=1, num_rows=1) => id=5,v=99
delete no match, no other writer => DeleteResult(num_deleted_rows=0, version=2) => id=1,v=10 id=2,v=20
drop_index | made elsewhere => None => id=1,v=10 id=2,v=20
update twice => UpdateResult(rows_updated=1, version=3) THEN UpdateResult(rows_updated=1, version=4) => id=1,v=10 id=2,v=20 id=5,v=99
delete twice => DeleteResult(num_deleted_rows=1, version=3) THEN DeleteResult(num_deleted_rows=0, version=4) => id=1,v=10 id=2,v=20
cleanup => 3 => id=1,v=10 id=2,v=20 id=5,v=50 id=6,v=60 id=7,v=70
optimize with cleanup => OptimizeStats => id=1,v=10 id=2,v=20 id=5,v=50 id=6,v=60 id=7,v=70
create branch => id=1,v=10 id=2,v=20 id=5,v=50 => id=1,v=10 id=2,v=20 id=5,v=50
field metadata => (UpdateFieldMetadataResult(version=3), [b'a', b'b']) => id=1,v=10 id=2,v=20
tag the handle's version => (None, 2) => id=1,v=10 id=2,v=20 id=5,v=50
set primary key, nullable => RuntimeError: lance error: LanceError(Schema): Primary key column and all its ancestors must not be nullable: Field(id=0, name=id, type=int64) => id=1,v=10 id=2,v=20 id=5,v=50
restore => (None, 3) => id=1,v=10 id=2,v=20
replace index => (None, ['id_idx']) => id=1,v=10 id=2,v=20 id=5,v=50
failed delete, then read => ColumnNotFoundError | reads v2 => id=1,v=10 id=2,v=20 id=5,v=50
no-match delete, then read => DeleteResult(num_deleted_rows=0, version=3) | reads v3, 3 rows => id=1,v=10 id=2,v=20 id=5,v=50
no-match update, then read => UpdateResult(rows_updated=0, version=2) | reads v2, 3 rows => id=1,v=10 id=2,v=20 id=5,v=50
pinned by checkout | delete => ValueError: Invalid input, table cannot be modified when a specific version is checked out => id=1,v=10 id=2,v=20 id=5,v=50
pinned by checkout | update => ValueError: Invalid input, table cannot be modified when a specific version is checked out => id=1,v=10 id=2,v=20 id=5,v=50
pinned by checkout | upsert => ValueError: Invalid input, table cannot be modified when a specific version is checked out => id=1,v=10 id=2,v=20 id=5,v=50
pinned by checkout | upsert, use_rte(False) => ValueError: Invalid input, table cannot be modified when a specific version is checked out => id=1,v=10 id=2,v=20 id=5,v=50
pinned by checkout | insert if absent => ValueError: Invalid input, table cannot be modified when a specific version is checked out => id=1,v=10 id=2,v=20 id=5,v=50
pinned by tag | delete => ValueError: Invalid input, table cannot be modified when a specific version is checked out => id=1,v=10 id=2,v=20 id=5,v=50
pinned by tag | update => ValueError: Invalid input, table cannot be modified when a specific version is checked out => id=1,v=10 id=2,v=20 id=5,v=50
pinned by tag | upsert => ValueError: Invalid input, table cannot be modified when a specific version is checked out => id=1,v=10 id=2,v=20 id=5,v=50
pinned by tag | upsert, use_rte(False) => ValueError: Invalid input, table cannot be modified when a specific version is checked out => id=1,v=10 id=2,v=20 id=5,v=50
pinned by tag | insert if absent => ValueError: Invalid input, table cannot be modified when a specific version is checked out => id=1,v=10 id=2,v=20 id=5,v=50
pinned at latest | delete => ValueError: Invalid input, table cannot be modified when a specific version is checked out => id=1,v=10 id=2,v=20 id=5,v=50
pinned at latest | update => ValueError: Invalid input, table cannot be modified when a specific version is checked out => id=1,v=10 id=2,v=20 id=5,v=50
pinned at latest | upsert => ValueError: Invalid input, table cannot be modified when a specific version is checked out => id=1,v=10 id=2,v=20 id=5,v=50
pinned at latest | upsert, use_rte(False) => ValueError: Invalid input, table cannot be modified when a specific version is checked out => id=1,v=10 id=2,v=20 id=5,v=50
pinned at latest | insert if absent => ValueError: Invalid input, table cannot be modified when a specific version is checked out => id=1,v=10 id=2,v=20 id=5,v=50
upsert | RTE enabled => MergeResult(version=0, num_updated_rows=0, num_inserted_rows=0, num_deleted_rows=0, num_attempts=0, num_rows=2) | reads id=1,v=10 id=2,v=7 id=3,v=8 => id=1,v=10 id=2,v=20
""")

# lancedb 0.43.0b16, default interval, where it differs from EXPECTED.
TODAY = recorded("""
delete => DeleteResult(num_deleted_rows=0, version=3) => id=1,v=10 id=2,v=20 id=5,v=50
update => UpdateResult(rows_updated=0, version=1) => id=1,v=10 id=2,v=20 id=5,v=50
update all rows => UpdateResult(rows_updated=2, version=3) => id=1,v=0 id=2,v=0 id=5,v=50
upsert => MergeResult(version=3, num_updated_rows=0, num_inserted_rows=1, num_deleted_rows=0, num_attempts=1, num_rows=1) => id=1,v=10 id=2,v=20 id=5,v=50 id=5,v=99
insert if absent => MergeResult(version=3, num_updated_rows=0, num_inserted_rows=1, num_deleted_rows=0, num_attempts=1, num_rows=1) => id=1,v=10 id=2,v=20 id=5,v=50 id=5,v=99
mirror => MergeResult(version=3, num_updated_rows=1, num_inserted_rows=0, num_deleted_rows=1, num_attempts=1, num_rows=1) => id=1,v=11 id=5,v=50
add_columns => RuntimeError: lance error: Retryable commit conflict for version 2: This Merge transaction was preempted by concurrent transaction Append at version 2. Please retry. => id=1,v=10 id=2,v=20 id=5,v=50
alter cast => RuntimeError: lance error: Retryable commit conflict for version 2: This Merge transaction was preempted by concurrent transaction Append at version 2. Please retry. => id=1,v=10 id=2,v=20 id=5,v=50
delete by a value set elsewhere => DeleteResult(num_deleted_rows=0, version=3) => id=1,v=11 id=2,v=20
add | v dropped => AddResult(version=3) => id=1 id=2 id=6
add | v renamed => AddResult(version=3) => id=1,w=10 id=2,w=20 id=6,w=60
add | v cast => RuntimeError: lance error: Retryable commit conflict for version 2: This Append transaction was preempted by concurrent transaction Merge at version 2. Please retry. => id=1,v=10 id=2,v=20
delete | v dropped => DeleteResult(num_deleted_rows=1, version=3) => id=2
delete | v renamed => DeleteResult(num_deleted_rows=1, version=3) => id=2,w=20
update | v dropped => UpdateResult(rows_updated=1, version=3) => id=1 id=2
update | v renamed => UpdateResult(rows_updated=1, version=3) => id=1,w=99 id=2,w=20
upsert | v dropped => MergeResult(version=3, num_updated_rows=1, num_inserted_rows=1, num_deleted_rows=0, num_attempts=1, num_rows=2) => id=1 id=2 id=6
upsert | v renamed => MergeResult(version=3, num_updated_rows=1, num_inserted_rows=1, num_deleted_rows=0, num_attempts=1, num_rows=2) => id=1,w=99 id=2,w=20 id=6,w=60
upsert | v cast => RuntimeError: lance error: Append with different schema: `v` should have type int32 but type was int64 => id=1,v=10 id=2,v=20
upsert | w added => MergeResult(version=3, num_updated_rows=1, num_inserted_rows=1, num_deleted_rows=0, num_attempts=2, num_rows=2) => id=1,v=99,w=11 id=2,v=20,w=21 id=6,v=60,w=None
upsert with w | w added => ValueError: Field 'w' not found in target schema => id=1,v=10,w=11 id=2,v=20,w=21
upsert with w | v renamed => ValueError: Field 'w' not found in target schema => id=1,w=10 id=2,w=20
add with w | w added => ValueError: Invalid input, field 'w' does not exist in table schema => id=1,v=10,w=11 id=2,v=20,w=21
update w | w added => ValueError: Invalid input, Column 'w' does not exist in dataset schema => id=1,v=10,w=11 id=2,v=20,w=21
delete on w | w added => ColumnNotFoundError: Column 'w' was not found => id=1,v=10,w=11 id=2,v=20,w=21
add_columns | w added => RuntimeError: lance error: Retryable commit conflict for version 2: This Merge transaction was preempted by concurrent transaction Merge at version 2. Please retry. => id=1,v=10,w=11 id=2,v=20,w=21
drop_columns | w added => RuntimeError: lance error: Retryable commit conflict for version 2: This Project transaction was preempted by concurrent transaction Merge at version 2. Please retry. => id=1,v=10,w=11 id=2,v=20,w=21
alter rename | w added => RuntimeError: lance error: Retryable commit conflict for version 2: This Project transaction was preempted by concurrent transaction Merge at version 2. Please retry. => id=1,v=10,w=11 id=2,v=20,w=21
add | overwritten => RuntimeError: lance error: Incompatible transaction: This Append transaction is incompatible with concurrent transaction Overwrite at version 2. => id=5,v=50
delete | overwritten => RuntimeError: lance error: Incompatible transaction: This Delete transaction is incompatible with concurrent transaction Overwrite at version 2. => id=5,v=50
update | overwritten => UpdateResult(rows_updated=0, version=1) => id=5,v=50
upsert | overwritten => RuntimeError: lance error: Incompatible transaction: This Update transaction is incompatible with concurrent transaction Overwrite at version 2. => id=5,v=50
drop_index | made elsewhere => RuntimeError: lance error: Lance index not found: name=id_idx => id=1,v=10 id=2,v=20
update twice => UpdateResult(rows_updated=0, version=1) THEN UpdateResult(rows_updated=0, version=1) => id=1,v=10 id=2,v=20 id=5,v=50
delete twice => DeleteResult(num_deleted_rows=0, version=3) THEN DeleteResult(num_deleted_rows=1, version=4) => id=1,v=10 id=2,v=20
cleanup => 0 => id=1,v=10 id=2,v=20 id=5,v=50 id=6,v=60 id=7,v=70
tag the handle's version => (None, 1) => id=1,v=10 id=2,v=20 id=5,v=50
replace index => RuntimeError: lance error: Retryable commit conflict for version 2: This CreateIndex transaction was preempted by concurrent transaction CreateIndex at version 2. Please retry. => id=1,v=10 id=2,v=20 id=5,v=50
failed delete, then read => ColumnNotFoundError | reads v1 => id=1,v=10 id=2,v=20 id=5,v=50
no-match update, then read => UpdateResult(rows_updated=0, version=1) | reads v1, 2 rows => id=1,v=10 id=2,v=20 id=5,v=50
upsert | RTE enabled => MergeResult(version=4, num_updated_rows=1, num_inserted_rows=1, num_deleted_rows=0, num_attempts=1, num_rows=2) | reads id=1,v=10 id=2,v=7 id=3,v=8 => id=1,v=10 id=2,v=7 id=3,v=8
""")

# Where the fix should not match EXPECTED on a default handle.
# - Paths the fix leaves alone keep today's output.
# - Python checks an upsert's columns against the schema the handle last read, so
#   some upserts after a schema change fail with a different message, or still fail.
# - A write that fails does not move the handle's reads.
PATCHED = recorded("""
add_columns => RuntimeError: lance error: Retryable commit conflict for version 2: This Merge transaction was preempted by concurrent transaction Append at version 2. Please retry. => id=1,v=10 id=2,v=20 id=5,v=50
alter cast => RuntimeError: lance error: Retryable commit conflict for version 2: This Merge transaction was preempted by concurrent transaction Append at version 2. Please retry. => id=1,v=10 id=2,v=20 id=5,v=50
add | v dropped => AddResult(version=3) => id=1 id=2 id=6
add | v renamed => AddResult(version=3) => id=1,w=10 id=2,w=20 id=6,w=60
add | v cast => RuntimeError: lance error: Retryable commit conflict for version 2: This Append transaction was preempted by concurrent transaction Merge at version 2. Please retry. => id=1,v=10 id=2,v=20
upsert | v dropped => RuntimeError: lance error: Append with different schema: fields did not match, missing=[], unexpected=[v] => id=1 id=2
upsert | v renamed => RuntimeError: lance error: Append with different schema: fields did not match, missing=[], unexpected=[v] => id=1,w=10 id=2,w=20
upsert | v cast => RuntimeError: lance error: Append with different schema: `v` should have type int32 but type was int64 => id=1,v=10 id=2,v=20
upsert with w | w added => ValueError: Field 'w' not found in target schema => id=1,v=10,w=11 id=2,v=20,w=21
upsert with w | v renamed => ValueError: Field 'w' not found in target schema => id=1,w=10 id=2,w=20
add with w | w added => ValueError: Invalid input, field 'w' does not exist in table schema => id=1,v=10,w=11 id=2,v=20,w=21
add_columns | w added => RuntimeError: lance error: Retryable commit conflict for version 2: This Merge transaction was preempted by concurrent transaction Merge at version 2. Please retry. => id=1,v=10,w=11 id=2,v=20,w=21
drop_columns | w added => RuntimeError: lance error: Retryable commit conflict for version 2: This Project transaction was preempted by concurrent transaction Merge at version 2. Please retry. => id=1,v=10,w=11 id=2,v=20,w=21
alter rename | w added => RuntimeError: lance error: Retryable commit conflict for version 2: This Project transaction was preempted by concurrent transaction Merge at version 2. Please retry. => id=1,v=10,w=11 id=2,v=20,w=21
add | overwritten => RuntimeError: lance error: Incompatible transaction: This Append transaction is incompatible with concurrent transaction Overwrite at version 2. => id=5,v=50
drop_index | made elsewhere => RuntimeError: lance error: Lance index not found: name=id_idx => id=1,v=10 id=2,v=20
cleanup => 0 => id=1,v=10 id=2,v=20 id=5,v=50 id=6,v=60 id=7,v=70
tag the handle's version => (None, 1) => id=1,v=10 id=2,v=20 id=5,v=50
replace index => RuntimeError: lance error: Retryable commit conflict for version 2: This CreateIndex transaction was preempted by concurrent transaction CreateIndex at version 2. Please retry. => id=1,v=10 id=2,v=20 id=5,v=50
failed delete, then read => ColumnNotFoundError | reads v1 => id=1,v=10 id=2,v=20 id=5,v=50
""")

FAILS_WITHOUT_FIX = [
    "delete",
    "delete by a value set elsewhere",
    "delete on w | w added",
    "delete twice",
    "delete | overwritten",
    "delete | v dropped",
    "delete | v renamed",
    "insert if absent",
    "mirror",
    "no-match update, then read",
    "update",
    "update all rows",
    "update twice",
    "update w | w added",
    "update | overwritten",
    "update | v dropped",
    "update | v renamed",
    "upsert",
    "upsert | RTE enabled",
    "upsert | overwritten",
    "upsert | v dropped",
    "upsert | v renamed",
    "upsert | w added",
]

# (write, versions behind, interval): requests without the fix (measured on the wheel)
# and with it (emulated with checkout_latest(); RTE and interval 0 from the source).
COST_PREDICTED = {
    ("delete, 1 match", 0, "default"): "6, 7",
    ("delete, 1 match", 1, "default"): "8, 9",
    ("delete, 1 match", 10, "default"): "27, 18",
    ("delete, no match", 0, "default"): "4, 5",
    ("delete, no match", 1, "default"): "6, 7",
    ("delete, no match", 10, "default"): "25, 16",
    ("update, 1 match", 0, "default"): "8, 9",
    ("update, 1 match", 1, "default"): "10, 11",
    ("update, 1 match", 10, "default"): "29, 20",
    ("update, no match", 0, "default"): "1, 2",
    ("update, no match", 1, "default"): "1, 4",
    ("update, no match", 10, "default"): "1, 13",
    ("upsert, 1 row", 0, "default"): "8, 9",
    ("upsert, 1 row", 1, "default"): "10, 11",
    ("upsert, 1 row", 10, "default"): "29, 20",
    ("upsert, indexed key", 0, "default"): "8, 9",
    ("upsert, indexed key", 1, "default"): "10, 11",
    ("upsert, indexed key", 10, "default"): "29, 20",
    ("upsert, RTE", 0, "default"): "1, 1",
    ("delete, 1 match", 0, "0"): "8, 8",
    ("update, 1 match", 0, "0"): "10, 10",
    ("upsert, 1 row", 0, "0"): "14, 12",
}


def run_case(case, uri, interval, tweak=None):
    first = lancedb.connect(uri).create_table("t", case.start())
    if case.setup:
        case.setup(first)
    a = lancedb.connect(uri, read_consistency_interval=interval).open_table("t")
    case.before(lancedb.connect(uri).open_table("t"))
    if tweak:
        tweak(a)
    result = outcome(case.act, a)
    return result, rows(lancedb.connect(uri).open_table("t"))


@pytest.mark.parametrize("name", CASES)
def test_default_interval(tmp_path, name):
    got = run_case(CASES[name], tmp_path, None)
    expected = PATCHED.get(name, EXPECTED[name])
    same = "the output recorded without the fix"
    note = same if got == TODAY.get(name, EXPECTED[name]) else "a NEW output"
    assert got == expected, f"{name}: got {note}: {got}"


@pytest.mark.parametrize("name", CASES)
def test_interval_zero(tmp_path, name):
    """Control. Passes with and without the fix, or the recorded output is out of date."""
    assert run_case(CASES[name], tmp_path, ZERO) == EXPECTED[name]


def test_example_from_the_text():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(EXAMPLE, {})
    assert out.getvalue() == EXAMPLE_AFTER


class S3(BaseHTTPRequestHandler):
    """Just enough S3 to hold a small table and count requests."""

    protocol_version = "HTTP/1.1"
    objects: dict = {}
    lock = threading.Lock()
    counts: collections.Counter = collections.Counter()

    def log_message(self, *args):
        pass

    def reply(self, status, body=b"", length=None, **headers):
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key.replace("_", "-"), value)
        self.send_header("Content-Length", str(len(body) if length is None else length))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def handle_request(self):
        url = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query, True).items()}
        key = unquote(url.path).lstrip("/").partition("/")[2]
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        with self.lock:
            kind = "LIST" if "list-type" in query else self.command
            self.counts[kind] += 1
            getattr(self, f"on_{kind}")(key, query, body)

    do_GET = do_HEAD = do_PUT = do_DELETE = do_POST = handle_request

    def etag(self, key):
        return f'"{hashlib.md5(self.objects[key]).hexdigest()}"'

    def on_PUT(self, key, query, body):
        if self.headers.get("If-None-Match") == "*" and key in self.objects:
            return self.reply(412, b"<Error><Code>PreconditionFailed</Code></Error>")
        source = self.headers.get("x-amz-copy-source")
        if source:
            body = self.objects[unquote(source).lstrip("/").partition("/")[2]]
        self.objects[key] = body
        etag = self.etag(key)
        copied = f"<CopyObjectResult><ETag>{etag}</ETag></CopyObjectResult>".encode()
        self.reply(200, copied if source else b"", ETag=etag)

    def on_GET(self, key, query, body):
        if key not in self.objects:
            return self.reply(404, b"<Error><Code>NoSuchKey</Code></Error>")
        data = self.objects[key]
        headers = {
            "ETag": self.etag(key),
            "Last_Modified": "Wed, 23 Dec 2026 00:00:00 GMT",
        }
        wanted = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
        if not wanted:
            return self.reply(200, data, **headers)
        first, last = wanted.groups()
        start = int(first) if first else max(len(data) - int(last), 0)
        end = min(int(last) + 1, len(data)) if first and last else len(data)
        headers["Content_Range"] = f"bytes {start}-{end - 1}/{len(data)}"
        self.reply(206, data[start:end], **headers)

    def on_HEAD(self, key, query, body):
        if key not in self.objects:
            return self.reply(404)
        self.reply(
            200,
            length=len(self.objects[key]),
            ETag=self.etag(key),
            Last_Modified="Wed, 23 Dec 2026 00:00:00 GMT",
        )

    def on_DELETE(self, key, query, body):
        self.objects.pop(key, None)
        self.reply(204)

    def on_POST(self, key, query, body):
        assert "delete" in query, self.path
        names = [unescape(k) for k in re.findall(r"<Key>(.*?)</Key>", body.decode())]
        for name in names:
            self.objects.pop(name, None)
        xml = "".join(f"<Deleted><Key>{escape(n)}</Key></Deleted>" for n in names)
        text = f"<DeleteResult>{xml}</DeleteResult>"
        self.reply(200, text.encode(), Content_Type="application/xml")

    def on_LIST(self, key, query, body):
        prefix, delimiter = query.get("prefix", ""), query.get("delimiter")
        after = query.get("continuation-token") or query.get("start-after", "")
        limit = int(query.get("max-keys", 1000))
        found, folders = [], set()
        for name in sorted(self.objects):
            if not name.startswith(prefix) or name <= after:
                continue
            head, cut, _ = name[len(prefix) :].partition(delimiter or "\0")
            if cut:
                folders.add(prefix + head + cut)
            else:
                found.append(name)
        page = found[:limit]
        more = len(found) > limit
        xml = [f"<IsTruncated>{str(more).lower()}</IsTruncated>"]
        if more:
            token = escape(page[-1])
            xml.append(f"<NextContinuationToken>{token}</NextContinuationToken>")
        xml.extend(
            f"<Contents><Key>{escape(name)}</Key>"
            "<LastModified>2026-12-23T00:00:00.000Z</LastModified>"
            f"<ETag>{escape(self.etag(name))}</ETag>"
            f"<Size>{len(self.objects[name])}</Size></Contents>"
            for name in page
        )
        xml.extend(
            f"<CommonPrefixes><Prefix>{escape(name)}</Prefix></CommonPrefixes>"
            for name in sorted(folders)
        )
        text = f"<ListBucketResult>{''.join(xml)}</ListBucketResult>"
        self.reply(200, text.encode(), Content_Type="application/xml")


class S3Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # The client drops requests it no longer needs.
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


@contextlib.contextmanager
def s3_connect(monkeypatch):
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1")
    S3.objects = {}
    server = S3Server(("127.0.0.1", 0), S3)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    options = {
        "endpoint": f"http://127.0.0.1:{server.server_port}",
        "allow_http": "true",
        "region": "us-east-1",
        "aws_access_key_id": "test",
        "aws_secret_access_key": "test",
    }
    try:
        yield lambda interval=None: lancedb.connect(
            "s3://bench/db", storage_options=options, read_consistency_interval=interval
        )
    finally:
        server.shutdown()
        server.server_close()


COST_OPS = {
    "delete, 1 match": lambda t, k: t.delete(f"id = {k}"),
    "delete, no match": lambda t, k: t.delete(f"id = -{k + 1}"),
    "update, 1 match": lambda t, k: t.update(where=f"id = {k}", values={"v": 7}),
    "update, no match": lambda t, k: t.update(where=f"id = -{k + 1}", values={"v": 7}),
    "upsert, 1 row": lambda t, k: upsert(T(["id"], id=[k], v=[9]))(t),
    "upsert, indexed key": lambda t, k: upsert(T(["id"], id=[k], v=[9]))(t),
    "upsert, RTE": lambda t, k: upsert(T(["id"], id=[k], v=[9]))(t),
}
CALLS = 3


def count_requests(connect, tweak=None):
    """Mean requests per call for (operation, versions behind, interval)."""
    plan = [(op, n, None) for op in COST_OPS for n in (0, 1, 10) if "RTE" not in op]
    plan += [("upsert, RTE", 0, None)]
    plan += [(op, 0, ZERO) for op in COST_OPS if "1 " in op]
    for i, (op, behind, interval) in enumerate(plan):
        call = COST_OPS[op]
        start = T(["id"], id=list(range(100)), v=list(range(100)))
        writer = connect().create_table(f"t{i}", start)
        if "indexed" in op:
            add_index(writer)
        if "RTE" in op:
            writer.set_unenforced_primary_key("id")
            enable_rte(writer)
        table = connect(interval).open_table(f"t{i}")
        total = collections.Counter()
        for k in range(CALLS + 1):
            writer.checkout_latest()
            for j in range(behind):
                writer.add(T(["id"], id=[5000 + k * 100 + j], v=[j]))
            S3.counts = collections.Counter()
            if tweak:
                tweak(table)
            call(table, k)
            if k:  # The first call only warms up the handle.
                total += S3.counts
        yield op, behind, interval, total


def test_count_requests(monkeypatch, capsys):
    with s3_connect(monkeypatch) as connect, capsys.disabled():
        print(
            f"\nlancedb {lancedb.__version__}: requests per write, {CALLS} calls each"
        )
        print(
            f"{'write':20} {'behind':>6} {'interval':8} {'LIST':>5} {'read':>5}"
            f" {'PUT':>5} {'total':>6} | predicted: without fix, with fix"
        )
        for op, behind, interval, total in count_requests(connect):
            reads = total["GET"] + total["HEAD"]
            all_requests = sum(total.values())
            interval = "default" if interval is None else "0"
            predicted = COST_PREDICTED[op, behind, interval]
            print(
                f"{op:20} {behind:>6} {interval:8} {total['LIST'] / CALLS:>5.1f}"
                f" {reads / CALLS:>5.1f} {total['PUT'] / CALLS:>5.1f}"
                f" {all_requests / CALLS:>6.1f} | {predicted}"
            )
            assert all_requests
