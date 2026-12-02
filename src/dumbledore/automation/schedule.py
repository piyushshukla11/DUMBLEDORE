from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

_DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
_EVERY_RE = re.compile(
    r"^every\s+(\d{1,4})\s*(m|min|minutes?|h|hr|hours?)$", re.IGNORECASE
)
_DAILY_RE = re.compile(r"^daily@(\d{1,2}):(\d{2})$", re.IGNORECASE)
_WEEKLY_RE = re.compile(
    r"^weekly@(mon|tue|wed|thu|fri|sat|sun)\s+(\d{1,2}):(\d{2})$", re.IGNORECASE
)
MIN_INTERVAL = timedelta(minutes=1)
MAX_INTERVAL = timedelta(days=7)


class ScheduleError(ValueError):
    pass


@dataclass(frozen=True)
class Schedule:
    """When a rule runs: `every 30m`, `every 2h`, `hourly`, `daily@08:30`, `weekly@fri 17:00`."""

    text: str
    interval: timedelta | None = None
    hour: int | None = None
    minute: int | None = None
    weekday: int | None = None

    @classmethod
    def parse(cls, text: str) -> Schedule:
        raw = " ".join(text.strip().lower().split())
        if raw == "hourly":
            return cls("every 1h", interval=timedelta(hours=1))
        if raw == "daily":
            return cls("daily@09:00", hour=9, minute=0)
        if match := _EVERY_RE.match(raw):
            amount = int(match.group(1))
            unit = (
                timedelta(minutes=amount)
                if match.group(2)[0] == "m"
                else timedelta(hours=amount)
            )
            if not MIN_INTERVAL <= unit <= MAX_INTERVAL:
                raise ScheduleError("An interval must be between 1 minute and 7 days")
            return cls(f"every {match.group(1)}{match.group(2)[0]}", interval=unit)
        if match := _DAILY_RE.match(raw):
            hour, minute = int(match.group(1)), int(match.group(2))
            _check_time(hour, minute)
            return cls(f"daily@{hour:02d}:{minute:02d}", hour=hour, minute=minute)
        if match := _WEEKLY_RE.match(raw):
            hour, minute = int(match.group(2)), int(match.group(3))
            _check_time(hour, minute)
            day = _DAYS.index(match.group(1))
            return cls(
                f"weekly@{match.group(1)} {hour:02d}:{minute:02d}",
                hour=hour,
                minute=minute,
                weekday=day,
            )
        raise ScheduleError(
            "Use 'every 30m', 'every 2h', 'hourly', 'daily@08:30' or 'weekly@fri 17:00'"
        )

    def next_after(self, moment: datetime) -> datetime:
        """The first run time strictly after `moment`."""
        if self.interval is not None:
            return moment + self.interval
        assert self.hour is not None and self.minute is not None
        candidate = moment.replace(
            hour=self.hour, minute=self.minute, second=0, microsecond=0
        )
        if self.weekday is not None:
            candidate += timedelta(days=(self.weekday - candidate.weekday()) % 7)
            if candidate <= moment:
                candidate += timedelta(days=7)
            return candidate
        return candidate if candidate > moment else candidate + timedelta(days=1)

    def is_due(
        self, last_run: datetime | None, now: datetime, created: datetime
    ) -> bool:
        """A rule is due once its next run time after the last run (or creation) has passed."""
        return self.next_after(last_run or created) <= now


def _check_time(hour: int, minute: int) -> None:
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ScheduleError("That is not a valid time of day")
