from __future__ import annotations

import time
from collections.abc import Callable

from dumbledore.reminders.notify import send_notification
from dumbledore.store.commitments import Commitment, CommitmentStore

Notifier = Callable[[str, str], bool]


def check_due(
    store: CommitmentStore,
    *,
    now: float | None = None,
    notify: Notifier = send_notification,
    on_due: Callable[[Commitment], None] | None = None,
) -> list[Commitment]:
    """Notify about everything that is due and not yet announced."""
    moment = time.time() if now is None else now
    fired: list[Commitment] = []
    for item in store.due(moment):
        # Mark first: a crash must never cause the same alert to repeat forever.
        if not store.mark_notified(item.id, moment):
            continue
        notify("Reminder", item.text)
        if on_due is not None:
            on_due(item)
        fired.append(item)
    return fired


def watch(
    store: CommitmentStore,
    *,
    interval: float = 30.0,
    notify: Notifier = send_notification,
    on_due: Callable[[Commitment], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    should_stop: Callable[[], bool] = lambda: False,
) -> None:
    while not should_stop():
        check_due(store, notify=notify, on_due=on_due)
        sleep(interval)
