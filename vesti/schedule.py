"""Recurring work.

Background tasks made Vesti able to work while you are away; schedules make it
start on its own. "Every weekday at 8, summarise anything new in my notes."
"Check that page hourly and tell me if it changed."

Schedules are stored in SQLite and feed the existing task queue, so a scheduled
run is an ordinary background task: same tools, same notifications, same place
in the task list.

The spec parser takes ordinary phrasing as well as cron, because writing
`0 8 * * 1-5` from memory is a small tax on a thing you should be able to just
ask for.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import logging
import re
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("vesti.schedule")

WEEKDAYS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2, "thursday": 3, "thu": 3, "thurs": 3,
    "friday": 4, "fri": 4, "saturday": 5, "sat": 5, "sunday": 6, "sun": 6,
}


class ScheduleError(ValueError):
    """The schedule spec could not be understood."""


@dataclass
class Schedule:
    """A parsed recurrence rule.

    Cron-shaped, but only the fields we need: minute, hour, and day-of-week.
    Everything the parser accepts reduces to this.
    """

    minute: int = 0
    hour: int = 0
    days: frozenset[int] | None = None      # None means every day
    every_minutes: int | None = None        # for plain intervals
    spec: str = ""

    def next_after(self, moment: dt.datetime) -> dt.datetime:
        """The first firing strictly after `moment`."""
        if self.every_minutes:
            return moment + dt.timedelta(minutes=self.every_minutes)

        candidate = moment.replace(
            hour=self.hour, minute=self.minute, second=0, microsecond=0
        )
        if candidate <= moment:
            candidate += dt.timedelta(days=1)
        # Walk forward to an allowed weekday. A week of candidates is always
        # enough, because `days` is non-empty when it is set.
        for _ in range(8):
            if self.days is None or candidate.weekday() in self.days:
                return candidate
            candidate += dt.timedelta(days=1)
        raise ScheduleError(f"no valid firing time for {self.spec!r}")

    def describe(self) -> str:
        if self.every_minutes:
            if self.every_minutes % 1440 == 0:
                return f"every {self.every_minutes // 1440} day(s)"
            if self.every_minutes % 60 == 0:
                return f"every {self.every_minutes // 60} hour(s)"
            return f"every {self.every_minutes} minute(s)"
        when = f"{self.hour:02d}:{self.minute:02d}"
        if self.days is None:
            return f"daily at {when}"
        if self.days == frozenset(range(5)):
            return f"weekdays at {when}"
        if self.days == frozenset({5, 6}):
            return f"weekends at {when}"
        names = [
            name for name, index in
            (("Mon", 0), ("Tue", 1), ("Wed", 2), ("Thu", 3), ("Fri", 4), ("Sat", 5), ("Sun", 6))
            if index in self.days
        ]
        return f"{', '.join(names)} at {when}"


_INTERVAL = re.compile(
    r"^\s*(?:every\s+)?(\d+)\s*(m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)\s*$",
    re.IGNORECASE,
)
_TIME = re.compile(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", re.IGNORECASE)


def parse(spec: str) -> Schedule:
    """Understand a schedule spec.

    Accepts:
      "*/15 * * * *" or "0 8 * * 1-5"    -- cron (minute hour dom month dow)
      "every 30m", "every 2 hours"       -- plain intervals
      "daily at 8am", "every day at 07:30"
      "weekdays at 9", "weekends at 10:30"
      "mondays at 6pm", "mon,wed,fri at 18:00"
    """
    text = spec.strip()
    if not text:
        raise ScheduleError("empty schedule")

    if len(text.split()) == 5 and any(ch in text for ch in "*/,-0123456789"):
        return _parse_cron(text)

    interval = _INTERVAL.match(text)
    if interval:
        amount, unit = int(interval.group(1)), interval.group(2).lower()
        if amount <= 0:
            raise ScheduleError("interval must be positive")
        factor = 1 if unit.startswith("m") else 60 if unit.startswith("h") else 1440
        return Schedule(every_minutes=amount * factor, spec=spec)

    return _parse_phrase(text, spec)


def _parse_cron(text: str) -> Schedule:
    minute_field, hour_field, _dom, _month, dow_field = text.split()

    if minute_field.startswith("*/"):
        step = _int(minute_field[2:], "minute step")
        if hour_field != "*":
            raise ScheduleError("a minute step with a fixed hour is not supported")
        return Schedule(every_minutes=step, spec=text)
    if hour_field.startswith("*/"):
        step = _int(hour_field[2:], "hour step")
        return Schedule(every_minutes=step * 60, spec=text)
    if minute_field == "*":
        return Schedule(every_minutes=1, spec=text)

    minute = _int(minute_field, "minute")
    hour = 0 if hour_field == "*" else _int(hour_field, "hour")
    if not 0 <= minute < 60 or not 0 <= hour < 24:
        raise ScheduleError(f"time out of range in {text!r}")
    return Schedule(minute=minute, hour=hour, days=_parse_dow(dow_field), spec=text)


def _parse_dow(field: str) -> frozenset[int] | None:
    if field in {"*", "?"}:
        return None
    days: set[int] = set()
    for part in field.split(","):
        part = part.strip().lower()
        if "-" in part:
            start, _, end = part.partition("-")
            first, last = _day_number(start), _day_number(end)
            days.update(
                range(first, last + 1) if first <= last
                else list(range(first, 7)) + list(range(last + 1))
            )
        else:
            days.add(_day_number(part))
    if not days:
        raise ScheduleError(f"no days in {field!r}")
    return frozenset(days)


def _day_number(token: str) -> int:
    token = token.strip().lower()
    if token in WEEKDAYS:
        return WEEKDAYS[token]
    number = _int(token, "day of week")
    # cron: 0 and 7 are both Sunday; Python's weekday() has Monday as 0.
    if number == 7:
        number = 0
    if not 0 <= number <= 6:
        raise ScheduleError(f"day of week out of range: {token!r}")
    return (number - 1) % 7


def _parse_phrase(text: str, spec: str) -> Schedule:
    lowered = text.lower()
    days: frozenset[int] | None = None

    if "weekday" in lowered:
        days = frozenset(range(5))
    elif "weekend" in lowered:
        days = frozenset({5, 6})
    elif "daily" in lowered or "every day" in lowered:
        days = None
    else:
        named = {
            index
            for name, index in WEEKDAYS.items()
            if re.search(rf"\b{name}s?\b", lowered)
        }
        if named:
            days = frozenset(named)
        elif "at" not in lowered:
            raise ScheduleError(
                f"could not understand {spec!r}. Try 'every 30m', "
                "'daily at 8am', 'weekdays at 09:00', or a cron expression."
            )

    _, _, time_part = lowered.partition(" at ")
    match = _TIME.search(time_part or lowered)
    if not match:
        raise ScheduleError(f"no time of day found in {spec!r}")

    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    meridiem = (match.group(3) or "").lower()
    if meridiem == "pm" and hour < 12:
        hour += 12
    elif meridiem == "am" and hour == 12:
        hour = 0
    if not 0 <= hour < 24 or not 0 <= minute < 60:
        raise ScheduleError(f"time out of range in {spec!r}")

    return Schedule(minute=minute, hour=hour, days=days, spec=spec)


def _int(token: str, what: str) -> int:
    try:
        return int(token)
    except ValueError as exc:
        raise ScheduleError(f"bad {what}: {token!r}") from exc


class Scheduler:
    """Fires due schedules into the task queue."""

    def __init__(self, settings: Any, store: Any, tasks: Any, poll_seconds: float = 30.0):
        self.settings = settings
        self.store = store
        self.tasks = tasks
        self.poll_seconds = poll_seconds
        self._task: asyncio.Task | None = None
        self._running = False

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None

    async def _loop(self) -> None:
        while self._running:
            try:
                self.tick()
            except Exception:
                log.exception("scheduler tick failed")
            await asyncio.sleep(self.poll_seconds)

    def tick(self, now: dt.datetime | None = None) -> list[str]:
        """Submit anything due. Returns the task ids created.

        Times are local and naive on purpose: "weekdays at 8am" means 8am
        where you are. Storing UTC would fire an hour out for half the year.
        """
        moment = now or dt.datetime.now()
        submitted = []
        for row in self.store.due_schedules(moment.timestamp()):
            try:
                schedule = parse(row["spec"])
            except ScheduleError:
                log.warning("disabling schedule %s: unparseable spec", row["id"])
                self.store.set_schedule_enabled(row["id"], False)
                continue
            task_id = self.tasks.submit(
                row["prompt"],
                origin=row["origin"] or "schedule",
                persona=row["persona"],
            )
            self.store.mark_schedule_run(
                row["id"], schedule.next_after(moment).timestamp(), moment.timestamp()
            )
            submitted.append(task_id)
            log.info("schedule %s fired -> task %s", row["id"], task_id)
        return submitted

    def add(
        self,
        prompt: str,
        spec: str,
        *,
        name: str = "",
        persona: str = "",
        origin: str = "",
        now: dt.datetime | None = None,
    ) -> dict[str, Any]:
        schedule = parse(spec)
        moment = now or dt.datetime.now()
        next_run = schedule.next_after(moment)
        schedule_id = self.store.create_schedule(
            prompt,
            spec,
            next_run.timestamp(),
            name=name or prompt[:60],
            persona=persona,
            origin=origin,
        )
        return {
            "id": schedule_id,
            "spec": spec,
            "description": schedule.describe(),
            "next_run_at": next_run.isoformat(timespec="minutes"),
        }
