"""Calibration CLI: benchmark Jev & OpenAI Decisions on evals/, check 1080p screencast, and write thresholds."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.core.thresholds import Thresholds, save_thresholds
from app.models.decisions import (
    ChoiceQuestion,
    ChoiceResult,
    DecisionQuestion,
    NoulQuestion,
    NoulResult,
)
from app.services.browser import BrowserService, build_ref_criteria, parse_aria_snapshot
from app.services.decision_client import DecisionClient, StubDecisionClient
from app.services.jev_client import JevClient
from app.services.openai_client import OpenAIDecisionsClient
from app.tests.integration.fixture_server import run_fixture_server

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EVAL_FILE = REPO_ROOT / "evals" / "labeled_steps.json"


@dataclass
class ProviderEvalReport:
    """Accuracy and latency summary for one DecisionClient provider."""

    provider: str
    model: str
    total_cases: int
    action_accuracy: float
    ref_accuracy: float
    presence_accuracy: float
    popup_accuracy: float
    verify_accuracy: float
    p50_latency_ms: float
    p95_latency_ms: float
    recommended_thresholds: Thresholds

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "total_cases": self.total_cases,
            "action_accuracy": round(self.action_accuracy, 4),
            "ref_accuracy": round(self.ref_accuracy, 4),
            "presence_accuracy": round(self.presence_accuracy, 4),
            "popup_accuracy": round(self.popup_accuracy, 4),
            "verify_accuracy": round(self.verify_accuracy, 4),
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
        }


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) over `values`."""
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def _calibrate_cutoff(correct_scores: list[float], wrong_scores: list[float], default: float) -> float:
    if not correct_scores:
        return default
    floor_correct = min(correct_scores)
    if wrong_scores:
        ceil_wrong = max(wrong_scores)
        midpoint = (floor_correct + ceil_wrong) / 2.0
        return round(min(0.95, max(0.55, midpoint)), 2)
    return round(min(0.95, max(0.55, floor_correct - 0.05)), 2)


async def evaluate_provider(client: DecisionClient, cases: list[dict[str, Any]]) -> ProviderEvalReport:
    """Run `client` across all labeled cases in `evals/labeled_steps.json`."""
    latencies: list[float] = []
    action_hits = 0
    ref_hits = 0
    ref_total = 0
    presence_hits = 0
    popup_hits = 0
    verify_hits = 0

    act_correct_conf: list[float] = []
    act_wrong_conf: list[float] = []
    pres_pos_scores: list[float] = []
    pres_neg_scores: list[float] = []
    pop_pos_scores: list[float] = []
    pop_neg_scores: list[float] = []
    ver_pos_scores: list[float] = []
    ver_neg_scores: list[float] = []

    for case in cases:
        snapshot = str(case["aria_snapshot"])
        nodes = parse_aria_snapshot(snapshot)
        criteria = build_ref_criteria(nodes)

        state = {
            "url": case.get("url", "http://127.0.0.1:8000"),
            "target_description": case["target_description"],
            "action_hint": case["action_hint"],
            "expected_outcome": case["expected_outcome"],
            "aria_snapshot": snapshot,
            "page_text": case.get("page_text", ""),
        }
        questions: dict[str, DecisionQuestion] = {
            "action": ChoiceQuestion(
                instructions="Select next UI action.",
                criteria={"click": "Click", "fill": "Fill", "select": "Select", "press": "Press"},
            ),
            "popup_present": NoulQuestion(instructions="Is a popup or cookie banner blocking interaction?"),
            "target_present": NoulQuestion(instructions="Is the target element present on screen?"),
            "step_done": NoulQuestion(instructions="Has the expected outcome already occurred?"),
        }
        if criteria:
            questions["ref"] = ChoiceQuestion(instructions="Select matching element ref.", criteria=criteria)

        t0 = time.perf_counter()
        batch = await client.decide(state, questions)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        act_ans = batch.answers.get("action")
        if isinstance(act_ans, ChoiceResult):
            if act_ans.choice == case["expected_action"]:
                action_hits += 1
                act_correct_conf.append(act_ans.confidence)
            else:
                act_wrong_conf.append(act_ans.confidence)

        expected_ref = case.get("expected_ref")
        ref_ans = batch.answers.get("ref")
        if expected_ref is not None and isinstance(ref_ans, ChoiceResult):
            ref_total += 1
            if ref_ans.choice == expected_ref:
                ref_hits += 1
                act_correct_conf.append(ref_ans.confidence)
            else:
                act_wrong_conf.append(ref_ans.confidence)

        pres_ans = batch.answers.get("target_present")
        if isinstance(pres_ans, NoulResult):
            expected_pres = bool(case["expected_target_present"])
            if (pres_ans.noul >= 0.5) == expected_pres:
                presence_hits += 1
            if expected_pres:
                pres_pos_scores.append(pres_ans.noul)
            else:
                pres_neg_scores.append(pres_ans.noul)

        pop_ans = batch.answers.get("popup_present")
        if isinstance(pop_ans, NoulResult):
            expected_pop = bool(case["expected_popup_present"])
            if (pop_ans.noul >= 0.5) == expected_pop:
                popup_hits += 1
            if expected_pop:
                pop_pos_scores.append(pop_ans.noul)
            else:
                pop_neg_scores.append(pop_ans.noul)

        ver_ans = batch.answers.get("step_done")
        if isinstance(ver_ans, NoulResult):
            expected_done = bool(case["expected_step_done"])
            if (ver_ans.noul >= 0.5) == expected_done:
                verify_hits += 1
            if expected_done:
                ver_pos_scores.append(ver_ans.noul)
            else:
                ver_neg_scores.append(ver_ans.noul)

    total = max(1, len(cases))
    recommended = Thresholds(
        act=_calibrate_cutoff(act_correct_conf, act_wrong_conf, 0.75),
        presence=_calibrate_cutoff(pres_pos_scores, pres_neg_scores, 0.70),
        verify=_calibrate_cutoff(ver_pos_scores, ver_neg_scores, 0.80),
        popup=_calibrate_cutoff(pop_pos_scores, pop_neg_scores, 0.70),
        source="offline_fixture" if client.provider_name == "stub" else "calibrated",
        calibrated_at=datetime.now(UTC),
    )

    return ProviderEvalReport(
        provider=client.provider_name,
        model=client.model_name,
        total_cases=len(cases),
        action_accuracy=action_hits / total,
        ref_accuracy=ref_hits / max(1, ref_total),
        presence_accuracy=presence_hits / total,
        popup_accuracy=popup_hits / total,
        verify_accuracy=verify_hits / total,
        p50_latency_ms=percentile(latencies, 50.0),
        p95_latency_ms=percentile(latencies, 95.0),
        recommended_thresholds=recommended,
    )


async def run_screencast_benchmark() -> dict[str, Any]:
    """Verify 1080p screencast capture at both 30 fps and 60 fps against the local fixture site."""
    results: dict[str, Any] = {}
    with run_fixture_server() as server, tempfile.TemporaryDirectory() as tmp:
        async with BrowserService(viewport_width=1920, viewport_height=1080, headless=True) as browser_svc:
            for fps in (30, 60):
                out_file = Path(tmp) / f"bench_{fps}fps.webm"
                ctx = await browser_svc.new_context()
                t0 = time.perf_counter()
                try:
                    page = await ctx.new_page()
                    await page.goto(f"{server.base_url}/settings", wait_until="domcontentloaded")
                    await page.screencast.start(
                        path=out_file,
                        size={"width": 1920, "height": 1080},
                        fps=fps,
                    )
                    await page.screencast.show_actions(cursor="pointer", duration=300)
                    await page.screencast.show_chapter(f"Check {fps}fps", duration=250)
                    await page.get_by_label("Display Name").fill(f"Calibration {fps}fps")
                    await page.get_by_role("button", name="Save Settings").click()
                    await page.wait_for_timeout(200)
                    await page.screencast.stop()
                finally:
                    await ctx.close()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                results[f"{fps}fps"] = {
                    "ok": out_file.exists() and out_file.stat().st_size > 0,
                    "size_bytes": out_file.stat().st_size if out_file.exists() else 0,
                    "duration_ms": round(elapsed_ms, 2),
                }
    return results


async def run_calibration(
    *,
    settings: Settings | None = None,
    eval_file: Path = DEFAULT_EVAL_FILE,
    output_file: Path | None = None,
    provider: str = "auto",
    skip_screencast: bool = False,
) -> Thresholds:
    """Run calibration over labeled evals + screencast check and write calibration JSON."""
    cfg = settings or get_settings()
    cases: list[dict[str, Any]] = json.loads(eval_file.read_text(encoding="utf-8"))
    target_out = output_file or cfg.calibration_file

    clients: list[DecisionClient] = []
    ts_key = cfg.resolved_typesafe_key()
    oa_key = cfg.resolved_openai_key()

    if provider in {"auto", "both", "jev"} and ts_key:
        clients.append(JevClient(api_key=ts_key, base_url=cfg.typesafe_base_url, model=cfg.jev_model))
    if provider in {"auto", "both", "openai"} and oa_key:
        clients.append(OpenAIDecisionsClient(api_key=oa_key, model=cfg.decisions_model))
    if not clients or provider == "stub":
        clients.append(StubDecisionClient())

    reports: list[ProviderEvalReport] = []
    try:
        for client in clients:
            reports.append(await evaluate_provider(client, cases))
    finally:
        for client in clients:
            await client.aclose()

    screencast_metrics = {} if skip_screencast else await run_screencast_benchmark()
    primary = reports[0]
    final_thresholds = primary.recommended_thresholds.model_copy(
        update={
            "metrics": {
                "providers": [r.to_dict() for r in reports],
                "screencast_1080p": screencast_metrics,
            }
        }
    )
    save_thresholds(target_out, final_thresholds)
    return final_thresholds


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate doc2video decision thresholds and screencast fps.")
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_FILE)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--provider", choices=["auto", "both", "jev", "openai", "stub"], default="auto")
    parser.add_argument("--skip-screencast", action="store_true")
    args = parser.parse_args()

    result = asyncio.run(
        run_calibration(
            eval_file=args.eval_file,
            output_file=args.output,
            provider=args.provider,
            skip_screencast=args.skip_screencast,
        )
    )
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
