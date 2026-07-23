"""PlannerAgent — a concrete first-week content plan from a strategy.

The :class:`PlannerAgent` converts a
:class:`~marketingos.agents.strategist.Strategy` into a :class:`WeekPlan`:
exactly five social media posts and two short-form videos, one item per day
across the seven days of the week, each with an objective, platform, topic,
call to action, dependencies and publishing schedule.

Scope and guarantees
--------------------
* **Constraints are enforced by validation, not by prompt wording.** The
  :class:`WeekPlan` model rejects any plan that does not contain exactly
  :data:`REQUIRED_POSTS` posts and :data:`REQUIRED_VIDEOS` short-form
  videos, does not place exactly one item on each of the seven days, or has
  broken dependency ordering. A model response that violates any constraint
  is rejected as a retryable failure so the base agent regenerates it.
* **Tolerant of a weak local model.** A small local model routinely drops or
  mangles required per-item fields (``content_pillar``, ``call_to_action``,
  ``id``). The agent first repairs each parseable item toward validity
  (:meth:`PlannerAgent._repair_items`) — snapping ``content_pillar`` to a real
  strategy pillar and filling other gaps with position-appropriate defaults —
  and then validates the result against the strategy in code.
* **Planning only.** The plan names topics, objectives and CTAs — it
  contains no creative assets, captions or scripts.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, time
from enum import StrEnum
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, model_validator

from marketingos.agents.base import (
    AgentConfig,
    BaseAgent,
    MemoryStore,
    PromptRepository,
    RetryableAgentError,
    ToolRegistry,
)
from marketingos.agents.business_analysis import (
    LanguageModelPort,
    extract_json_object,
)
from marketingos.agents.strategist import Strategy

__all__ = [
    "ContentFormat",
    "InvalidPlanError",
    "PlannedContent",
    "PlannerAgent",
    "PlannerAgentConfig",
    "Platform",
    "REQUIRED_POSTS",
    "REQUIRED_VIDEOS",
    "WEEK_DAYS",
    "WeekPlan",
]


#: Hard content-mix constraints for a first-week plan. These are product
#: invariants, therefore module constants rather than configuration.
REQUIRED_POSTS: Final[int] = 5
REQUIRED_VIDEOS: Final[int] = 2
WEEK_DAYS: Final[int] = 7


def _normalise_pillar(name: str) -> str:
    """Fold a pillar name to a comparison key for tolerant matching.

    Lower-cases, expands ``&`` to ``and`` and reduces every run of other
    non-alphanumeric characters to a single space, so cosmetic differences a
    small model introduces — ``"Craft & Quality"`` vs ``"craft and quality"`` —
    still compare equal. Used only for matching; the real pillar name is what
    the repaired item keeps.
    """
    folded = re.sub(r"[^a-z0-9]+", " ", name.replace("&", " and ").lower())
    return " ".join(folded.split())


def _match_pillar(
    proposed: object,
    pillar_names: list[str],
    by_normalised: dict[str, str],
    index: int,
) -> object:
    """Resolve ``proposed`` to a real strategy pillar name.

    An exact (normalised) match wins, then a substring match — so
    ``"Craft and Quality"`` still resolves to a ``"Craft & Quality"`` pillar —
    and otherwise pillars are assigned round-robin by ``index`` so every item is
    anchored to a genuine pillar. When the strategy defines no pillars (never in
    practice, since :class:`Strategy` requires at least one) the proposed value
    is returned unchanged for validation to judge.
    """
    if not pillar_names:
        return proposed
    key = _normalise_pillar(proposed) if isinstance(proposed, str) else ""
    if key:
        match = by_normalised.get(key) or next(
            (
                name
                for normalised, name in by_normalised.items()
                if normalised and (normalised in key or key in normalised)
            ),
            None,
        )
        if match:
            return match
    return pillar_names[index % len(pillar_names)]


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class ContentFormat(StrEnum):
    """The two content formats a first-week plan may contain."""

    POST = "post"
    SHORT_FORM_VIDEO = "short_form_video"


class Platform(StrEnum):
    """Publishing platforms the planner may schedule content on."""

    INSTAGRAM = "instagram"
    FACEBOOK = "facebook"
    TIKTOK = "tiktok"
    YOUTUBE = "youtube"
    LINKEDIN = "linkedin"
    X = "x"


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------


class PlannedContent(BaseModel):
    """One scheduled content item in the week plan."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(pattern=r"^C\d+$")
    day: int = Field(ge=1, le=WEEK_DAYS, description="Day of the week, 1 = first day.")
    publish_time: time = Field(description="Publishing time on that day.")
    format: ContentFormat
    platform: Platform
    topic: str = Field(min_length=1)
    objective: str = Field(min_length=1)
    call_to_action: str = Field(min_length=1)
    content_pillar: str = Field(
        min_length=1,
        description="Exact name of the strategy content pillar this item belongs to.",
    )
    depends_on: tuple[str, ...] = Field(
        default=(),
        description="Ids of plan items that must be published before this "
        "one (e.g. a post teasing a video).",
    )


class WeekPlan(BaseModel):
    """A validated seven-day content plan.

    Construction enforces the plan invariants, so an instance of this model
    is guaranteed to satisfy them:

    * exactly :data:`REQUIRED_POSTS` posts and :data:`REQUIRED_VIDEOS`
      short-form videos;
    * exactly one item on each of the :data:`WEEK_DAYS` days;
    * unique item ids;
    * dependencies reference existing items and are strictly earlier in the
      publishing schedule (which also excludes cycles and self-references).
    """

    model_config = ConfigDict(frozen=True)

    run_id: str
    source_strategy_run_id: str = Field(
        description="run_id of the StrategistAgent execution this plan "
        "was derived from."
    )
    subject: str
    items: tuple[PlannedContent, ...]
    created_at: datetime

    @model_validator(mode="after")
    def _validate_plan_invariants(self) -> WeekPlan:
        """Enforce the content mix, daily distribution and dependency order."""
        posts = sum(1 for item in self.items if item.format is ContentFormat.POST)
        videos = sum(
            1 for item in self.items if item.format is ContentFormat.SHORT_FORM_VIDEO
        )
        if posts != REQUIRED_POSTS or videos != REQUIRED_VIDEOS:
            raise ValueError(
                f"plan must contain exactly {REQUIRED_POSTS} posts and "
                f"{REQUIRED_VIDEOS} short-form videos, got {posts} posts "
                f"and {videos} videos"
            )

        ids = [item.id for item in self.items]
        if len(set(ids)) != len(ids):
            raise ValueError("plan item ids must be unique")

        days = sorted(item.day for item in self.items)
        if days != list(range(1, WEEK_DAYS + 1)):
            raise ValueError(
                "plan must schedule exactly one item on each of the "
                f"{WEEK_DAYS} days (days 1..{WEEK_DAYS}), got days {days}"
            )

        schedule = {item.id: (item.day, item.publish_time) for item in self.items}
        for item in self.items:
            for dependency_id in item.depends_on:
                if dependency_id not in schedule:
                    raise ValueError(
                        f"item {item.id} depends on unknown item {dependency_id!r}"
                    )
                if schedule[dependency_id] >= (item.day, item.publish_time):
                    raise ValueError(
                        f"item {item.id} depends on {dependency_id}, which "
                        "is not scheduled strictly earlier"
                    )
        return self


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class InvalidPlanError(RetryableAgentError):
    """The language model returned a plan that violates the plan invariants.

    Retryable: regeneration frequently produces a valid plan.
    """


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class PlannerAgentConfig(AgentConfig):
    """Runtime settings specific to :class:`PlannerAgent`."""

    system_prompt_template: str = Field(
        default="planner/week_plan_system",
        description="PromptRepository template name for the system prompt; "
        "used when a repository is injected, otherwise the built-in "
        "default prompt applies.",
    )


#: Built-in system prompt, used when no PromptRepository is injected. It
#: describes the required shape to raise generation success rates, but the
#: constraints themselves are enforced by WeekPlan validation.
_DEFAULT_SYSTEM_PROMPT: Final[str] = (
    "You are a content planner inside an automated marketing system. You "
    "receive a JSON object with a first-week marketing strategy: goals, "
    "target audience, positioning, key messages, content pillars, and "
    "success metrics. Produce the week's content plan.\n"
    "Respond with exactly one JSON object of the form:\n"
    '{"items": [{"id": "C1", "day": 1, "publish_time": "09:00", '
    '"format": "post", "platform": "instagram", "topic": "...", '
    '"objective": "...", "call_to_action": "...", '
    '"content_pillar": "...", "depends_on": []}]}\n'
    "Rules:\n"
    f"- Produce exactly {REQUIRED_POSTS + REQUIRED_VIDEOS} items: "
    f'{REQUIRED_POSTS} with format "post" and {REQUIRED_VIDEOS} with '
    'format "short_form_video".\n'
    f"- Schedule exactly one item per day, days 1 through {WEEK_DAYS}.\n"
    f"- Use ids C1 through C{REQUIRED_POSTS + REQUIRED_VIDEOS}, in "
    "schedule order.\n"
    "- depends_on may only reference items published strictly earlier.\n"
    '- platform must be one of: "instagram", "facebook", "tiktok", '
    '"youtube", "linkedin", "x".\n'
    '- Every item MUST include a "content_pillar" field whose value is '
    "copied verbatim from one of the provided content_pillars names.\n"
    "- Plan topics, objectives, and calls to action only — no captions, "
    "scripts, or creative assets.\n"
    "- Output JSON only, with no surrounding text."
)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class PlannerAgent(BaseAgent[Strategy, WeekPlan]):
    """Generates a validated seven-day content plan from a strategy.

    Workflow:

    1. Serialise the strategy into the user prompt.
    2. Obtain the plan proposal from the injected language model.
    3. Repair each parseable item toward validity (see :meth:`_repair_items`),
       tolerating the dropped fields and paraphrases a small local model
       produces.
    4. Validate the proposal into the typed :class:`WeekPlan` model, whose
       construction enforces the 5-post/2-video mix, the one-item-per-day
       distribution and dependency ordering.
    5. Verify that every item's ``content_pillar`` names a real strategy
       pillar (a backstop, since step 3 guarantees it).

    Any violation in steps 4–5 raises the retryable
    :class:`InvalidPlanError`, so :meth:`~marketingos.agents.base.BaseAgent.
    execute` regenerates the plan up to the configured retry budget.
    """

    def __init__(
        self,
        *,
        llm: LanguageModelPort,
        name: str | None = None,
        config: PlannerAgentConfig | None = None,
        memory: MemoryStore | None = None,
        tools: ToolRegistry | None = None,
        prompts: PromptRepository | None = None,
    ) -> None:
        """Initialise the agent.

        Args:
            llm: Language model client used to draft the plan.
            name: Logical agent name; defaults to the class name.
            config: Planner-specific runtime settings.
            memory: Optional memory backend.
            tools: Optional tool registry.
            prompts: Optional prompt repository; overrides the built-in
                system prompt when it provides
                ``config.system_prompt_template``.
        """
        settings = config or PlannerAgentConfig()
        super().__init__(
            name=name, config=settings, memory=memory, tools=tools, prompts=prompts
        )
        self._settings = settings
        self._llm = llm

    # -- domain logic -----------------------------------------------------------

    async def run(self, payload: Strategy, *, run_id: str) -> WeekPlan:
        """Draft and validate the seven-day content plan.

        Args:
            payload: The output of a ``StrategistAgent`` execution.
            run_id: Identifier of this execution.

        Returns:
            A :class:`WeekPlan` guaranteed to satisfy the plan invariants.

        Raises:
            InvalidPlanError: If the model output is unparseable, fails
                :class:`WeekPlan` validation, or references pillars that do
                not exist in the strategy.
        """
        raw = await self._llm.complete(
            system_prompt=self._system_prompt(),
            user_prompt=self._user_prompt(payload),
        )
        try:
            data = extract_json_object(raw)
            items = self._repair_items(data.get("items"), payload)
            plan = WeekPlan.model_validate(
                {
                    "run_id": run_id,
                    "source_strategy_run_id": payload.run_id,
                    "subject": payload.subject,
                    "items": items,
                    "created_at": datetime.now(UTC),
                }
            )
            self._check_pillars(plan, payload)
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidPlanError(
                f"Language model returned an invalid week plan: {exc}",
                agent_name=self.name,
                run_id=run_id,
            ) from exc

        self._logger.bind(
            run_id=run_id,
            event="planner.planned",
            items=len(plan.items),
            posts=REQUIRED_POSTS,
            videos=REQUIRED_VIDEOS,
        ).debug("Week plan drafted and validated")
        return plan

    # -- strategy anchoring ------------------------------------------------------------

    @staticmethod
    def _repair_items(items: object, strategy: Strategy) -> object:
        """Fill required fields a small local model drops, before validation.

        phi3:mini reliably produces the plan's overall shape but intermittently
        omits required per-item fields — ``content_pillar``, ``call_to_action``,
        ``id`` — or emits an out-of-range value. Each regeneration is a
        multi-minute CPU call, so rather than reject a nearly-complete plan,
        every present item is coerced toward validity in place:

        * ``id`` / ``day`` — set from the item's position when missing or
          malformed (ids run ``C1``..``Cn``, one day per position);
        * ``publish_time`` / ``platform`` — filled with a safe default;
        * ``topic`` / ``objective`` / ``call_to_action`` — filled with a
          neutral placeholder when blank, so one dropped line does not sink the
          whole plan;
        * ``content_pillar`` — snapped to a real strategy pillar (exact, then
          normalised, then substring match, else round-robin).

        Two whole-plan passes then run when the item count is exactly right:
        :meth:`_repair_schedule` imposes a one-item-per-day schedule and unique
        ids, and :meth:`_repair_formats` reaches the required post/video mix.

        This only ever fills gaps or fixes a broken full plan; :class:`WeekPlan`
        validation still enforces every invariant, so anything repair cannot fix
        — the wrong number of items, broken dependency ordering, or output too
        mangled to parse — remains a retryable failure. Non-list input and
        non-object items are returned untouched for validation to reject.
        """
        if not isinstance(items, list):
            return items
        pillar_names = [pillar.name for pillar in strategy.content_pillars]
        by_normalised = {_normalise_pillar(name): name for name in pillar_names}
        valid_platforms = {platform.value for platform in Platform}
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            position = index + 1
            if not (
                isinstance(item.get("id"), str) and re.fullmatch(r"C\d+", item["id"])
            ):
                item["id"] = f"C{position}"
            if not (isinstance(item.get("day"), int) and 1 <= item["day"] <= WEEK_DAYS):
                item["day"] = min(position, WEEK_DAYS)
            if not item.get("publish_time"):
                item["publish_time"] = "09:00"
            if item.get("platform") not in valid_platforms:
                item["platform"] = Platform.INSTAGRAM.value
            for field, default in (
                ("topic", f"Content for day {item['day']}"),
                ("objective", "Build awareness"),
                ("call_to_action", "Learn more"),
            ):
                value = item.get(field)
                if not (isinstance(value, str) and value.strip()):
                    item[field] = default
            item["content_pillar"] = _match_pillar(
                item.get("content_pillar"), pillar_names, by_normalised, index
            )
        PlannerAgent._repair_schedule(items)
        PlannerAgent._repair_formats(items)
        return items

    @staticmethod
    def _repair_schedule(items: list[object]) -> None:
        """Impose a valid one-item-per-day schedule and unique ids on a full plan.

        Acts only when there are exactly ``REQUIRED_POSTS + REQUIRED_VIDEOS``
        items, and only when the model's own scheduling is broken: if the days
        are not a permutation of ``1..WEEK_DAYS`` they are reassigned by
        position, and if the ids are not unique they are renumbered ``C1..Cn``.
        A plan the model already scheduled validly is left untouched, so any
        dependency ordering it expressed is preserved; a plan with the wrong
        number of items cannot be scheduled onto the week and is left for
        validation to reject.
        """
        objects = [item for item in items if isinstance(item, dict)]
        if len(objects) != REQUIRED_POSTS + REQUIRED_VIDEOS:
            return
        days = [item.get("day") for item in objects]
        if sorted(day for day in days if isinstance(day, int)) != list(
            range(1, WEEK_DAYS + 1)
        ):
            for position, item in enumerate(objects, start=1):
                item["day"] = position
        ids = [item.get("id") for item in objects]
        if len(set(ids)) != len(ids):
            for position, item in enumerate(objects, start=1):
                item["id"] = f"C{position}"

    @staticmethod
    def _repair_formats(items: list[object]) -> None:
        """Coerce the content mix toward :data:`REQUIRED_POSTS`/``VIDEOS``.

        Two passes over the item objects:

        1. **Fill.** Each item with a missing or invalid ``format`` gets the
           next format still owed toward the required mix.
        2. **Rebalance.** When there are exactly ``REQUIRED_POSTS +
           REQUIRED_VIDEOS`` items but the wrong split — the most common
           remaining failure, e.g. the model picks 4 posts and 3 videos — the
           surplus format is flipped from the trailing items until the mix is
           exact. Only the ``format`` label changes; the item's topic and CTA
           are untouched.

        A plan with the wrong *number* of items cannot be balanced to the mix,
        so it is left for :class:`WeekPlan` validation to reject and retry.
        """
        objects = [item for item in items if isinstance(item, dict)]
        valid_formats = {content_format.value for content_format in ContentFormat}
        post, video = ContentFormat.POST.value, ContentFormat.SHORT_FORM_VIDEO.value

        posts = sum(1 for item in objects if item.get("format") == post)
        videos = sum(1 for item in objects if item.get("format") == video)
        for item in objects:
            if item.get("format") in valid_formats:
                continue
            if posts < REQUIRED_POSTS:
                item["format"], posts = post, posts + 1
            elif videos < REQUIRED_VIDEOS:
                item["format"], videos = video, videos + 1
            else:
                item["format"], posts = post, posts + 1

        if len(objects) != REQUIRED_POSTS + REQUIRED_VIDEOS:
            return
        # Flip surplus formats from the end; only one branch can run (total fixed).
        for item in reversed(objects):
            if posts <= REQUIRED_POSTS:
                break
            if item.get("format") == post:
                item["format"], posts, videos = video, posts - 1, videos + 1
        for item in reversed(objects):
            if videos <= REQUIRED_VIDEOS:
                break
            if item.get("format") == video:
                item["format"], videos, posts = post, videos - 1, posts + 1

    @staticmethod
    def _check_pillars(plan: WeekPlan, strategy: Strategy) -> None:
        """Verify every item belongs to a real strategy pillar.

        Raises:
            ValueError: If an item names a pillar absent from the strategy.
        """
        pillar_names = {pillar.name for pillar in strategy.content_pillars}
        unknown = {
            item.content_pillar
            for item in plan.items
            if item.content_pillar not in pillar_names
        }
        if unknown:
            raise ValueError(
                f"plan items reference unknown content pillars: "
                f"{sorted(unknown)}; strategy defines {sorted(pillar_names)}"
            )

    # -- prompt construction ---------------------------------------------------------------

    def _system_prompt(self) -> str:
        """Return the repository-provided system prompt, or the built-in one."""
        if self.prompts is not None:
            return self.load_prompt(self._settings.system_prompt_template)
        return _DEFAULT_SYSTEM_PROMPT

    @staticmethod
    def _user_prompt(strategy: Strategy) -> str:
        """Serialise the planning input as compact JSON."""
        return json.dumps(
            {
                "subject": strategy.subject,
                "goals": [goal.statement for goal in strategy.goals],
                "target_audience": {
                    "description": strategy.target_audience.description,
                    "needs": list(strategy.target_audience.needs),
                },
                "positioning": strategy.positioning,
                "key_messages": list(strategy.key_messages),
                "content_pillars": [
                    {"name": pillar.name, "description": pillar.description}
                    for pillar in strategy.content_pillars
                ],
                "success_metrics": [
                    {"name": metric.name, "target": metric.target}
                    for metric in strategy.success_metrics
                ],
            },
            ensure_ascii=False,
        )
