"""Recurring schedules."""

import datetime as dt

import pytest

from vesti.memory import Store
from vesti.schedule import ScheduleError, Scheduler, parse

MON_8AM = dt.datetime(2026, 8, 24, 8, 0)      # a Monday
MON_NOON = dt.datetime(2026, 8, 24, 12, 0)
SAT_NOON = dt.datetime(2026, 8, 29, 12, 0)    # a Saturday


# ---- parsing ------------------------------------------------------------


def test_plain_intervals():
    assert parse("every 30m").every_minutes == 30
    assert parse("every 2 hours").every_minutes == 120
    assert parse("every 1 day").every_minutes == 1440
    assert parse("15 minutes").every_minutes == 15


def test_a_zero_interval_is_refused():
    with pytest.raises(ScheduleError):
        parse("every 0m")


def test_daily_at_a_time():
    schedule = parse("daily at 8am")
    assert (schedule.hour, schedule.minute) == (8, 0)
    assert schedule.days is None


@pytest.mark.parametrize(
    "spec,expected",
    [
        ("daily at 07:30", (7, 30)),
        ("every day at 6pm", (18, 0)),
        ("daily at 12am", (0, 0)),
        ("daily at 12pm", (12, 0)),
        ("daily at 9", (9, 0)),
    ],
)
def test_time_parsing(spec, expected):
    schedule = parse(spec)
    assert (schedule.hour, schedule.minute) == expected


def test_weekdays_and_weekends():
    assert parse("weekdays at 9").days == frozenset(range(5))
    assert parse("weekends at 10:30").days == frozenset({5, 6})


def test_named_days():
    assert parse("mondays at 6pm").days == frozenset({0})
    assert parse("saturday at 10am").days == frozenset({5})


def test_cron_expressions():
    schedule = parse("0 8 * * 1-5")
    assert (schedule.hour, schedule.minute) == (8, 0)
    assert schedule.days == frozenset(range(5))     # cron 1-5 is Mon-Fri

    assert parse("*/15 * * * *").every_minutes == 15
    assert parse("30 3 * * *").days is None


def test_cron_sunday_is_both_zero_and_seven():
    assert parse("0 9 * * 0").days == parse("0 9 * * 7").days == frozenset({6})


def test_nonsense_is_rejected_with_a_helpful_message():
    with pytest.raises(ScheduleError, match="could not understand"):
        parse("whenever I feel like it")


def test_out_of_range_time_is_rejected():
    with pytest.raises(ScheduleError):
        parse("daily at 99:00")


def test_empty_spec():
    with pytest.raises(ScheduleError):
        parse("   ")


# ---- next firing --------------------------------------------------------


def test_interval_next_firing():
    schedule = parse("every 30m")
    assert schedule.next_after(MON_NOON) == MON_NOON + dt.timedelta(minutes=30)


def test_daily_fires_later_today_if_the_time_has_not_passed():
    assert parse("daily at 6pm").next_after(MON_NOON).hour == 18
    assert parse("daily at 6pm").next_after(MON_NOON).day == MON_NOON.day


def test_daily_rolls_to_tomorrow_once_the_time_has_passed():
    nxt = parse("daily at 8am").next_after(MON_NOON)
    assert nxt.day == MON_NOON.day + 1 and nxt.hour == 8


def test_weekdays_skip_the_weekend():
    nxt = parse("weekdays at 9").next_after(SAT_NOON)
    assert nxt.weekday() == 0, "Saturday noon should roll to Monday"


def test_a_named_day_finds_the_right_weekday():
    nxt = parse("fridays at 5pm").next_after(MON_8AM)
    assert nxt.weekday() == 4 and nxt.hour == 17


def test_exactly_on_the_minute_moves_to_the_next_occurrence():
    """next_after is strictly after, so a schedule cannot fire twice."""
    schedule = parse("daily at 8am")
    assert schedule.next_after(MON_8AM).day == MON_8AM.day + 1


# ---- descriptions -------------------------------------------------------


def test_describe():
    assert parse("every 30m").describe() == "every 30 minute(s)"
    assert parse("every 2 hours").describe() == "every 2 hour(s)"
    assert parse("weekdays at 9").describe() == "weekdays at 09:00"
    assert parse("weekends at 10:30").describe() == "weekends at 10:30"
    assert parse("daily at 8am").describe() == "daily at 08:00"
    assert "Mon" in parse("mondays at 6pm").describe()


# ---- the scheduler ------------------------------------------------------


class FakeTasks:
    def __init__(self):
        self.submitted = []

    def submit(self, prompt, **kwargs):
        self.submitted.append({"prompt": prompt, **kwargs})
        return f"task{len(self.submitted)}"


@pytest.fixture
def store(settings):
    store = Store(settings.db_path)
    yield store
    store.close()


def test_adding_a_schedule(settings, store):
    tasks = FakeTasks()
    scheduler = Scheduler(settings, store, tasks)
    created = scheduler.add("summarise my notes", "weekdays at 8am", now=MON_NOON)

    assert created["description"] == "weekdays at 08:00"
    rows = store.list_schedules()
    assert len(rows) == 1 and rows[0]["prompt"] == "summarise my notes"


def test_a_bad_spec_is_refused_at_creation(settings, store):
    scheduler = Scheduler(settings, store, FakeTasks())
    with pytest.raises(ScheduleError):
        scheduler.add("do a thing", "sometimes maybe")
    assert store.list_schedules() == []


def test_nothing_fires_before_it_is_due(settings, store):
    tasks = FakeTasks()
    scheduler = Scheduler(settings, store, tasks)
    scheduler.add("morning brief", "daily at 8am", now=MON_NOON)

    assert scheduler.tick(now=MON_NOON) == []
    assert tasks.submitted == []


def test_a_due_schedule_fires_into_the_task_queue(settings, store):
    tasks = FakeTasks()
    scheduler = Scheduler(settings, store, tasks)
    scheduler.add("morning brief", "daily at 8am", persona="coder", now=MON_NOON)

    tomorrow_morning = MON_NOON + dt.timedelta(days=1) - dt.timedelta(hours=3)
    submitted = scheduler.tick(now=tomorrow_morning)

    assert len(submitted) == 1
    assert tasks.submitted[0]["prompt"] == "morning brief"
    assert tasks.submitted[0]["persona"] == "coder"


def test_a_fired_schedule_is_rescheduled_not_repeated(settings, store):
    """The bug this guards: a schedule firing every tick once its time passes."""
    tasks = FakeTasks()
    scheduler = Scheduler(settings, store, tasks)
    scheduler.add("hourly check", "every 1 hours", now=MON_NOON)

    later = MON_NOON + dt.timedelta(hours=2)
    scheduler.tick(now=later)
    scheduler.tick(now=later)
    scheduler.tick(now=later)

    assert len(tasks.submitted) == 1, "it should not re-fire until next due"

    much_later = later + dt.timedelta(hours=2)
    scheduler.tick(now=much_later)
    assert len(tasks.submitted) == 2


def test_run_count_and_timestamps_are_tracked(settings, store):
    tasks = FakeTasks()
    scheduler = Scheduler(settings, store, tasks)
    created = scheduler.add("check", "every 30m", now=MON_NOON)
    scheduler.tick(now=MON_NOON + dt.timedelta(hours=1))

    row = store.get_schedule(created["id"])
    assert row["runs"] == 1 and row["last_run_at"] is not None


def test_a_disabled_schedule_does_not_fire(settings, store):
    tasks = FakeTasks()
    scheduler = Scheduler(settings, store, tasks)
    created = scheduler.add("check", "every 30m", now=MON_NOON)
    store.set_schedule_enabled(created["id"], False)

    scheduler.tick(now=MON_NOON + dt.timedelta(hours=1))
    assert tasks.submitted == []


def test_a_schedule_whose_spec_became_unparseable_is_disabled_not_looped(
    settings, store
):
    """Corrupt data must not spin the scheduler on every tick."""
    tasks = FakeTasks()
    scheduler = Scheduler(settings, store, tasks)
    store.create_schedule("do it", "!!!nonsense!!!", MON_NOON.timestamp() - 10)

    assert scheduler.tick(now=MON_NOON) == []
    assert store.list_schedules()[0]["enabled"] == 0


def test_deleting_a_schedule(settings, store):
    scheduler = Scheduler(settings, store, FakeTasks())
    created = scheduler.add("check", "every 30m", now=MON_NOON)
    assert store.delete_schedule(created["id"]) is True
    assert store.list_schedules() == []
    assert store.delete_schedule("nope") is False
