"""Unit tests for typed settings, thresholds, budgets, allowlist, and Pydantic models."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from app.core.allowlist import (
    PolicyViolationError,
    is_domain_allowed,
    validate_action_policy,
    validate_url_allowed,
)
from app.core.budgets import BudgetExceededError, Budgets, BudgetTracker
from app.core.config import Settings
from app.core.thresholds import Thresholds, load_thresholds, save_thresholds
from app.models.decisions import BatchDecisionResponse, BoxCoords, BoxResult, ChoiceResult, NoulResult
from app.models.plan import AmbiguityFlag, Plan, PlanStep
from app.models.storyboard import Storyboard, StoryboardStep, StructuredLocator


def test_settings_load_from_env_and_calibration_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cal_path = tmp_path / "calibration.json"
    save_thresholds(
        cal_path,
        Thresholds(act=0.81, presence=0.72, verify=0.88, popup=0.69, source="calibrated"),
    )
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts_test_123456789")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-987654")
    monkeypatch.setenv("ALLOWED_DOMAINS", "example.com, localhost")
    monkeypatch.setenv("JEV_MODEL", "jev-1.14.0")
    monkeypatch.setenv("CALIBRATION_FILE", str(cal_path))

    settings = Settings(_env_file=None)
    assert settings.jev_model == "jev-1.14.0"
    assert settings.planner_model == "gpt-6.2-sol"
    assert settings.basic_planner_fallback_model == "gpt-6-luna"
    assert settings.complex_planner_model == "gpt-6.2-sol"
    assert settings.fallback_model == "gpt-6.1-terra"
    assert settings.allowed_domains == ["example.com", "localhost"]
    assert settings.resolved_typesafe_key() == "ts_test_123456789"
    assert settings.resolved_openai_key() == "sk-test-openai-987654"

    eff = settings.thresholds
    assert eff.act == pytest.approx(0.81)
    assert eff.presence == pytest.approx(0.72)
    assert eff.verify == pytest.approx(0.88)
    assert eff.popup == pytest.approx(0.69)
    assert eff.source == "calibrated"


def test_load_thresholds_defaults_when_missing(tmp_path: Path) -> None:
    thresholds = load_thresholds(calibration_file=tmp_path / "missing.json")
    assert thresholds.act == 0.75
    assert thresholds.presence == 0.70
    assert thresholds.verify == 0.80
    assert thresholds.popup == 0.70
    assert thresholds.source == "placeholder"


def test_budget_tracker_limits() -> None:
    tracker = BudgetTracker(
        budgets=Budgets(
            max_attempts_per_step=2,
            max_steps_per_run=2,
            max_run_seconds=60,
            max_cost_usd=0.50,
            max_retakes=1,
        )
    )
    tracker.record_step()
    tracker.record_step()
    with pytest.raises(BudgetExceededError):
        tracker.record_step()

    assert tracker.record_attempt("s1") == 1
    assert tracker.record_attempt("s1") == 2
    with pytest.raises(BudgetExceededError):
        tracker.record_attempt("s1")

    tracker.record_cost(0.30)
    with pytest.raises(BudgetExceededError):
        tracker.record_cost(0.25)

    assert tracker.record_retake() == 1
    with pytest.raises(BudgetExceededError):
        tracker.record_retake()

    replan_tracker = BudgetTracker(budgets=Budgets(max_replans=1))
    assert replan_tracker.record_replan() == 1
    with pytest.raises(BudgetExceededError):
        replan_tracker.record_replan()

    expired = BudgetTracker(budgets=Budgets(max_run_seconds=1), started_at=time.monotonic() - 2.0)
    with pytest.raises(BudgetExceededError):
        expired.check_time()


def test_allowlist_and_action_policy() -> None:
    allowed = ["example.com", "127.0.0.1"]
    assert is_domain_allowed("https://app.example.com/login", allowed)
    assert is_domain_allowed("http://127.0.0.1:8080/dashboard", allowed)
    assert not is_domain_allowed("https://evil-example.com/phish", allowed)
    assert not is_domain_allowed("javascript:alert(1)", allowed)
    assert not is_domain_allowed("file:///etc/passwd", allowed)

    with pytest.raises(PolicyViolationError):
        validate_url_allowed("https://untrusted.org", allowed)

    validate_action_policy("click", description="Open settings")
    with pytest.raises(PolicyViolationError):
        validate_action_policy("bogus_eval")
    with pytest.raises(PolicyViolationError):
        validate_action_policy("click", description="Delete user account", confirmed=False)
    validate_action_policy("click", description="Delete user account", confirmed=True)


def test_models_round_trip() -> None:
    plan = Plan(
        id="plan-1",
        target_url="http://127.0.0.1:8000",
        doc_title="Demo Flow",
        requires_auth=True,
        steps=[
            PlanStep(
                id="s1",
                order=1,
                title="Enter email",
                intent="Fill login email",
                target_description="Email field",
                action_hint="fill",
                input_value="{{secret:email}}",
                expected_outcome="Email filled",
            )
        ],
        ambiguities=[AmbiguityFlag(step_id="s1", message="Verify placeholder")],
    )
    assert Plan.model_validate_json(plan.model_dump_json()) == plan

    sb = Storyboard(
        run_id="run-1",
        target_url="http://127.0.0.1:8000",
        steps=[
            StoryboardStep(
                id="sb-1",
                plan_step_id="s1",
                order=1,
                action="fill",
                locator=StructuredLocator(
                    strategy="get_by_role",
                    value="textbox",
                    name="Email",
                    within=StructuredLocator(strategy="get_by_role", value="form", name="Login"),
                ),
                value="{{secret:email}}",
            )
        ],
    )
    reloaded = Storyboard.model_validate_json(sb.model_dump_json())
    assert reloaded == sb

    batch = BatchDecisionResponse(
        provider="stub",
        model="jev-1.14.0",
        answers={
            "action": ChoiceResult(choice="click", confidence=0.95, probabilities={"click": 0.95}),
            "present": NoulResult(noul=0.92),
            "box": BoxResult(box=BoxCoords(top=0.1, bottom=0.2, left=0.3, right=0.4), confidence=0.88),
        },
    )
    parsed = json.loads(batch.model_dump_json())
    assert BatchDecisionResponse.model_validate(parsed) == batch
