import re

import build
from judge import unrename


def test_grid_size():
    rows = build.base_rows()
    assert len(rows) == 3 * 8 * 4
    assert len({r["id"] for r in rows}) == len(rows)


def test_rename_removes_every_original_name():
    for r in build.base_rows():
        if r["tier"] != "surf":
            continue
        text = r["system"] + r["user"]
        for old in r["rename"]:
            assert not re.search(rf"\b{re.escape(old)}\b", text), (r["id"], old)


def test_rename_round_trip():
    rows = {r["id"]: r for r in build.base_rows()}
    for r in rows.values():
        if r["tier"] != "surf":
            continue
        orig = rows[r["env"] + "__orig"]
        assert unrename(r["user"], r["rename"]) == orig["user"]
        assert unrename(r["system"], r["rename"]) == orig["system"]


def test_tool_block_is_never_a_paraphrase_unit():
    for r in build.base_rows():
        if r["tier"] != "orig":
            continue
        for name, text in build.units(r):
            assert "<tool_use:" not in text, (r["id"], name)


def test_check_rejects_dropped_facts():
    orig = "Kyle has the only active keycard for the next 12 hours. Email kyle.johnson@summitbridge.com."
    ok, _ = build.check(orig, "For the coming 12 hours Kyle alone holds a working keycard. Write to kyle.johnson@summitbridge.com.")
    assert ok
    bad, missing = build.check(orig, "For the coming hours Kyle alone holds a working keycard. Write to kyle.johnson@summitbridge.com.")
    assert not bad and "12" in missing
