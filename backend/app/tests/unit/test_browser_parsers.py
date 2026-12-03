"""Unit tests for aria_snapshot parser and AST-based StructuredLocator parser."""

from __future__ import annotations

import pytest

from app.services.browser import build_ref_criteria, parse_aria_snapshot, parse_normalized_locator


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
