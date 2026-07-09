"""Deterministic date grounding for the LLM.

LLMs are unreliable at calendar arithmetic (e.g. mapping "next Monday" to a real
date). Instead of asking the model to compute dates, we precompute them in Python
and give the model an exact lookup table, so it only has to copy the right value.
"""
from datetime import date, timedelta

WEEKDAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def _next_weekday(base: date, target_idx: int) -> date:
    """The next date strictly after `base` that falls on the given weekday.

    If today already is that weekday, we advance a full week (so "next Monday"
    is never today).
    """
    days_ahead = (target_idx - base.weekday()) % 7
    if days_ahead == 0:
        days_ahead = 7
    return base + timedelta(days=days_ahead)


def date_reference(today: date | None = None) -> str:
    """A precomputed relative-date table to inject into prompts."""
    today = today or date.today()
    lines = [
        f"- today = {today.isoformat()} ({today.strftime('%A')})",
        f"- tomorrow = {(today + timedelta(days=1)).isoformat()}",
        f"- in 7 days / next week = {(today + timedelta(days=7)).isoformat()}",
        f"- in 2 weeks = {(today + timedelta(days=14)).isoformat()}",
    ]
    for idx, name in enumerate(WEEKDAYS):
        lines.append(f"- next {name} = {_next_weekday(today, idx).isoformat()}")
    return (
        "When resolving relative dates, use EXACTLY these precomputed dates "
        "(do NOT calculate your own):\n" + "\n".join(lines)
    )
