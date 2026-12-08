"""Unit tests for aria_snapshot parser and AST-based StructuredLocator parser."""

from __future__ import annotations

import pytest

from app.services.browser import (
    build_ref_criteria,
    compact_aria_snapshot,
    parse_aria_snapshot,
    parse_normalized_locator,
)


def test_parse_aria_snapshot_ai_mode_with_and_without_boxes() -> None:
    sample = """- generic [active] [ref=e1]:
  - navigation "Main Nav" [ref=e2]:
    - link "Home" [ref=e3] [cursor=pointer]:
      - /url: "#home"
  - form "Profile Form" [ref=e4]:
    - textbox "Email" [ref=e5] [box=50,106,177,21]:
      - /placeholder: you@example.com
    - button "Save Changes" [ref=e6] [box=579,106,103,21]
"""
    nodes = parse_aria_snapshot(sample)
    refs = {n.ref: n for n in nodes if n.ref}
    assert set(refs.keys()) == {"e1", "e2", "e3", "e4", "e5", "e6"}
    assert refs["e3"].role == "link"
    assert refs["e3"].name == "Home"
    assert "cursor=pointer" in refs["e3"].attributes
    assert refs["e5"].box is not None
    assert refs["e5"].box.width == 177

    criteria = build_ref_criteria(nodes)
    assert "e6" in criteria
    assert criteria["e6"] == 'button "Save Changes"'


def test_parse_normalized_locator_handles_chaining_nth_and_iframes() -> None:
    loc1 = parse_normalized_locator('get_by_role("button", name="Click", exact=True)')
    assert loc1.strategy == "get_by_role"
    assert loc1.value == "button"
    assert loc1.name == "Click"
    assert loc1.exact is True

    loc2 = parse_normalized_locator('get_by_role("button", name="Click Me").first')
    assert loc2.nth == 0

    loc3 = parse_normalized_locator('get_by_role("button", name="Click Me").nth(2)')
    assert loc3.nth == 2

    loc4 = parse_normalized_locator(
        'get_by_role("form", name="Profile Form").get_by_role("button", name="Save Changes")'
    )
    assert loc4.strategy == "get_by_role"
    assert loc4.name == "Save Changes"
    assert loc4.within is not None
    assert loc4.within.value == "form"
    assert loc4.within.name == "Profile Form"

    loc5 = parse_normalized_locator(
        'locator("iframe[title=\\"Auth Frame\\"]").content_frame.get_by_role("button", name="Inside Frame")'
    )
    assert loc5.strategy == "get_by_role"
    assert loc5.name == "Inside Frame"
    assert loc5.frame_locator is not None
    assert loc5.frame_locator.strategy == "locator"

    with pytest.raises((SyntaxError, ValueError)):
        parse_normalized_locator("__import__('os').system('echo nope')")


def test_build_ref_criteria_excludes_containers_and_annotates_unnamed_inputs() -> None:
    modal_snap = """- dialog "Add Customer" [ref=e10]:
  - heading "Add Customer" [ref=e11]
  - text: Customer Name
  - textbox [ref=e12]:
    - /placeholder: Enter name
  - button "Save Customer" [ref=e13]
"""
    nodes = parse_aria_snapshot(modal_snap)
    fill_criteria = build_ref_criteria(nodes, action_hint="fill")
    assert "e10" not in fill_criteria
    assert "e11" not in fill_criteria
    assert "e13" not in fill_criteria
    assert "e12" in fill_criteria
    assert "Customer Name" in (fill_criteria["e12"] or "")

    login_snap = """- generic [ref=e1]:
  - text: Email
  - textbox [ref=e18]
  - text: Password
  - textbox [ref=e21]
  - button [ref=e22] [cursor=pointer]
  - button "Login" [ref=e28] [cursor=pointer]
"""
    login_nodes = parse_aria_snapshot(login_snap)
    click_criteria = build_ref_criteria(login_nodes, action_hint="click")
    assert next(iter(click_criteria.keys())) == "e28"
    assert "unnamed" in (click_criteria["e22"] or "")


def test_compact_aria_snapshot_keeps_modal_and_stops_adjacent_field_bleed() -> None:
    padding_rows = "\n".join(f'  - row "Row {i}" [ref=e{i + 100}]:\n    - button "Edit {i}" [ref=e{i + 500}]' for i in range(180))
    snap = (
        f"- generic [ref=e1]:\n{padding_rows}\n"
        '- dialog "Add Customer" [ref=e900]:\n'
        '  - text: Customer Name *\n'
        '  - textbox [ref=e901]\n'
        '  - text: Customer Code *\n'
        '  - textbox [ref=e902]\n'
        '  - button "Save Customer" [ref=e903]\n'
    )
    compacted = compact_aria_snapshot(snap, max_chars=4_000)
    assert len(compacted) <= 4_000
    assert 'dialog "Add Customer"' in compacted
    assert 'button "Save Customer"' in compacted

    nodes = parse_aria_snapshot(snap)
    fill_criteria = build_ref_criteria(nodes, action_hint="fill")
    assert "Customer Name" in (fill_criteria["e901"] or "")
    assert "Customer Code" in (fill_criteria["e902"] or "")
    assert "Customer Name" not in (fill_criteria["e902"] or "")

    click_criteria = build_ref_criteria(nodes, action_hint="click", max_choices=20)
    assert "e903" in click_criteria
    assert next(iter(click_criteria.keys())) == "e903"
