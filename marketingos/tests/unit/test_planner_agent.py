"""Tests for :class:`PlannerAgent` output repair.

The small local model (phi3:mini) reliably produces the plan's structure but
routinely omits or paraphrases the required ``content_pillar`` field. These
tests cover :meth:`PlannerAgent._repair_pillars`, which snaps that field to a
real strategy pillar so a valid plan survives without a multi-minute
regeneration. The method is pure, so no language model is exercised here.
"""

from __future__ import annotations

from datetime import UTC, datetime

from marketingos.agents.planner import (
    PlannerAgent,
    WeekPlan,
)
from marketingos.agents.strategist import (
    ContentPillar,
    MarketingGoal,
    Strategy,
    SuccessMetric,
    TargetAudience,
)


def _strategy() -> Strategy:
    return Strategy(
        run_id="strategy-run-1",
        source_context_run_id="context-run-1",
        subject="Acme Coffee",
        goals=(MarketingGoal(statement="Grow awareness", grounded_in=("F1",)),),
        target_audience=TargetAudience(
            description="Downtown professionals", grounded_in=("F1",)
        ),
        positioning="The cozy downtown specialty coffee spot",
        key_messages=("Freshly roasted daily",),
        content_pillars=(
            ContentPillar(
                name="Craft & Quality", description="Coffee craft", grounded_in=("F1",)
            ),
            ContentPillar(
                name="Community", description="Local vibe", grounded_in=("F1",)
            ),
        ),
        success_metrics=(
            SuccessMetric(name="Followers", target="+20%", measurement="IG insights"),
        ),
        created_at=datetime.now(UTC),
    )


def _bare_items() -> list[dict]:
    """Seven structurally valid items with the pillar field omitted."""
    formats = ["post"] * 5 + ["short_form_video"] * 2
    return [
        {
            "id": f"C{day}",
            "day": day,
            "publish_time": "09:00",
            "format": fmt,
            "platform": "instagram",
            "topic": f"topic {day}",
            "objective": f"objective {day}",
            "call_to_action": "Learn more",
        }
        for day, fmt in enumerate(formats, start=1)
    ]


def _validates(items: object, strategy: Strategy) -> WeekPlan:
    plan = WeekPlan.model_validate(
        {
            "run_id": "plan-run-1",
            "source_strategy_run_id": strategy.run_id,
            "subject": strategy.subject,
            "items": items,
            "created_at": datetime.now(UTC),
        }
    )
    PlannerAgent._check_pillars(plan, strategy)
    return plan


def test_repair_fills_missing_pillar_round_robin() -> None:
    strategy = _strategy()
    pillar_names = {p.name for p in strategy.content_pillars}

    repaired = PlannerAgent._repair_items(_bare_items(), strategy)

    # Every item now carries a real pillar, and the plan validates end to end.
    assert all(item["content_pillar"] in pillar_names for item in repaired)
    plan = _validates(repaired, strategy)
    assert len(plan.items) == 7
    # Round-robin means both pillars get used, not just the first.
    assert {item.content_pillar for item in plan.items} == pillar_names


def test_repair_snaps_paraphrased_and_miscased_pillars() -> None:
    strategy = _strategy()
    items = _bare_items()
    items[0]["content_pillar"] = "community"  # case mismatch
    items[1]["content_pillar"] = "Craft and Quality pillar"  # paraphrase/substring

    repaired = PlannerAgent._repair_items(items, strategy)

    assert repaired[0]["content_pillar"] == "Community"
    assert repaired[1]["content_pillar"] == "Craft & Quality"
    _validates(repaired, strategy)


def test_repair_preserves_exact_pillar_names() -> None:
    strategy = _strategy()
    items = _bare_items()
    for item in items:
        item["content_pillar"] = "Craft & Quality"

    repaired = PlannerAgent._repair_items(items, strategy)

    assert all(item["content_pillar"] == "Craft & Quality" for item in repaired)


def test_repair_fills_dropped_required_fields() -> None:
    """The dominant real failure: items drop id / call_to_action / etc."""
    strategy = _strategy()
    items = _bare_items()
    del items[4]["id"]  # C5 drops its id
    del items[1]["call_to_action"]  # C2 drops its CTA
    items[2]["platform"] = "myspace"  # invalid platform enum

    repaired = PlannerAgent._repair_items(items, strategy)

    assert repaired[4]["id"] == "C5"
    assert repaired[1]["call_to_action"].strip()
    assert repaired[2]["platform"] == "instagram"
    # A plan with dropped fields is now recoverable into a valid WeekPlan.
    _validates(repaired, strategy)


def test_repair_assigns_missing_formats_to_required_mix() -> None:
    strategy = _strategy()
    items = _bare_items()
    for item in items:  # strip every format; repair must reconstruct 5 + 2
        del item["format"]

    repaired = PlannerAgent._repair_items(items, strategy)

    formats = [item["format"] for item in repaired]
    assert formats.count("post") == 5
    assert formats.count("short_form_video") == 2
    _validates(repaired, strategy)


def test_repair_rebalances_wrong_format_mix() -> None:
    """The top remaining failure: 7 items, but the wrong post/video split."""
    strategy = _strategy()
    items = _bare_items()
    # Model picked 4 posts + 3 videos instead of 5 + 2.
    items[2]["format"] = "short_form_video"
    items[3]["format"] = "short_form_video"
    items[4]["format"] = "short_form_video"
    for item in items:  # keep them anchored so only the mix is wrong
        item["content_pillar"] = "Community"

    repaired = PlannerAgent._repair_items(items, strategy)

    formats = [item["format"] for item in repaired]
    assert formats.count("post") == 5
    assert formats.count("short_form_video") == 2
    _validates(repaired, strategy)


def test_repair_fixes_duplicate_days() -> None:
    """7 items but duplicate days -> a valid one-per-day schedule is imposed."""
    strategy = _strategy()
    items = _bare_items()
    items[5]["day"] = 3  # collide with day 3, leaving day 6 uncovered
    for item in items:
        item["content_pillar"] = "Community"

    repaired = PlannerAgent._repair_items(items, strategy)

    assert sorted(item["day"] for item in repaired) == [1, 2, 3, 4, 5, 6, 7]
    _validates(repaired, strategy)


def test_repair_preserves_valid_schedule_and_ids() -> None:
    """A correctly scheduled plan is not renumbered, preserving model choices."""
    strategy = _strategy()
    items = _bare_items()
    for item in items:
        item["content_pillar"] = "Community"
    original_days = [item["day"] for item in items]
    original_ids = [item["id"] for item in items]

    repaired = PlannerAgent._repair_items(items, strategy)

    assert [item["day"] for item in repaired] == original_days
    assert [item["id"] for item in repaired] == original_ids


def test_repair_ignores_non_list_items() -> None:
    strategy = _strategy()
    assert PlannerAgent._repair_items(None, strategy) is None
