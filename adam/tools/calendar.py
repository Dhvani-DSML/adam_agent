"""Google Calendar without any OAuth setup.

* `list_calendar`: reads your calendar through its private iCal address (Google Calendar -> Settings ->
  your calendar -> "Secret address in iCal format"), so ADAM can see what is coming up and avoid clashes.
* `schedule_meeting`: opens a pre-filled "new event" page in Google Calendar (with guests, a time and an
  optional Google Meet link) and you press Save. Nothing is created without your approval.
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from .base import ToolContext, ToolRegistry

TEMPLATE_URL = "https://calendar.google.com/calendar/render"


def parse_ics(text: str, tz: ZoneInfo) -> list[dict]:
    """Minimal iCal reader: single events (recurring ones show only their first occurrence)."""
    text = re.sub(r"\r?\n[ \t]", "", text)  # unfold long lines
    events = []
    for block in re.findall(r"BEGIN:VEVENT(.*?)END:VEVENT", text, re.S):
        fields = {}
        for line in block.strip().splitlines():
            if ":" in line:
                key, _, value = line.partition(":")
                fields[key.split(";")[0].upper()] = (key, value.strip())
        if "DTSTART" not in fields:
            continue
        start = _when(*fields["DTSTART"], tz)
        end = _when(*fields["DTEND"], tz) if "DTEND" in fields else start
        events.append({"title": fields.get("SUMMARY", ("", "(no title)"))[1].replace("\\,", ","),
                       "start": start, "end": end, "location": fields.get("LOCATION", ("", ""))[1].replace("\\,", ",")})
    return events


def _when(key: str, value: str, tz: ZoneInfo) -> datetime:
    if "VALUE=DATE" in key.upper() or len(value) == 8:
        return datetime.strptime(value[:8], "%Y%m%d").replace(tzinfo=tz)
    stamp = datetime.strptime(value.rstrip("Z"), "%Y%m%dT%H%M%S")
    if value.endswith("Z"):
        return stamp.replace(tzinfo=ZoneInfo("UTC")).astimezone(tz)
    match = re.search(r"TZID=([^;:]+)", key)
    try:
        zone = ZoneInfo(match.group(1)) if match else tz
    except Exception:
        zone = tz
    return stamp.replace(tzinfo=zone).astimezone(tz)


def _parse_time(text: str, tz: ZoneInfo) -> datetime:
    try:
        parsed = datetime.fromisoformat(text.strip())
    except ValueError as exc:
        raise ValueError(f"'{text}' is not a date and time like 2026-12-04T15:30") from exc
    return parsed.replace(tzinfo=tz) if parsed.tzinfo is None else parsed.astimezone(tz)


def register(reg: ToolRegistry, ctx: ToolContext) -> None:
    local = datetime.now().astimezone().tzinfo

    def zone() -> ZoneInfo | object:
        name = os.getenv("ADAM_TIMEZONE", "")
        try:
            return ZoneInfo(name) if name else local
        except Exception:
            return local

    @reg.register("list_calendar", "List the user's upcoming Google Calendar events (needs GOOGLE_CALENDAR_ICS_URL). "
                  "Use it before scheduling, to avoid clashes.",
                  {"days": ("integer", "How many days ahead, default 7")}, required=[])
    def list_calendar(days: int = 7) -> str:
        url = os.getenv("GOOGLE_CALENDAR_ICS_URL", "")
        if not url:
            return ("ERROR: Google Calendar is not connected for reading. Ask the user to set GOOGLE_CALENDAR_ICS_URL in .env "
                    "(Google Calendar -> Settings -> their calendar -> 'Secret address in iCal format').")
        import requests

        r = requests.get(url, timeout=15)
        r.raise_for_status()
        tz = zone()
        now = datetime.now(tz)
        horizon = now + timedelta(days=max(1, min(int(days), 60)))
        upcoming = sorted((e for e in parse_ics(r.text, tz) if e["end"] >= now and e["start"] <= horizon),
                          key=lambda e: e["start"])
        if not upcoming:
            return f"No events in the next {days} days (recurring events may not be shown)."
        lines = [f"- {e['start']:%a %d %b %H:%M}-{e['end']:%H:%M}  {e['title']}" + (f" @ {e['location']}" if e["location"] else "")
                 for e in upcoming[:30]]
        return f"{len(upcoming)} event(s), times in {tz}:\n" + "\n".join(lines)

    @reg.register("schedule_meeting", "Prepare a Google Calendar meeting and open it pre-filled in the user's browser; they press Save. "
                  "Check list_calendar first for clashes. Needs the user's approval.",
                  {"title": ("string", "Meeting title"),
                   "start": ("string", "Start, local time, ISO format like 2026-12-04T15:30"),
                   "duration_minutes": ("integer", "Length, default 30"),
                   "guests": ("string", "Comma-separated guest email addresses (optional)"),
                   "description": ("string", "Agenda or notes (optional)"),
                   "location": ("string", "Place or link (optional)"),
                   "google_meet": ("boolean", "Add a Google Meet video link, default false")},
                  required=["title", "start"], risky=True)
    def schedule_meeting(title: str, start: str, duration_minutes: int = 30, guests: str = "", description: str = "",
                         location: str = "", google_meet: bool = False) -> str:
        tz = zone()
        try:
            begin = _parse_time(start, tz)
        except ValueError as exc:
            return f"ERROR: {exc}"
        finish = begin + timedelta(minutes=max(5, min(int(duration_minutes), 12 * 60)))
        stamp = "%Y%m%dT%H%M%SZ"
        utc = ZoneInfo("UTC")
        params = {"action": "TEMPLATE", "text": title,
                  "dates": f"{begin.astimezone(utc).strftime(stamp)}/{finish.astimezone(utc).strftime(stamp)}"}
        if guests.strip():
            params["add"] = ",".join(g.strip() for g in guests.split(",") if g.strip())
        if description:
            params["details"] = description
        if location:
            params["location"] = location
        if google_meet:
            params["crm"] = "AVAILABLE"
        link = f"{TEMPLATE_URL}?{urlencode(params)}"
        summary = f"'{title}' on {begin:%A %d %B %Y, %H:%M}-{finish:%H:%M} ({tz})" + (f" with {params['add']}" if "add" in params else "")
        if not ctx.interactive:
            return f"Not opened: the user is away. Event ready, link: {link}"
        import webbrowser

        opened = webbrowser.open(link)
        return (f"Opened Google Calendar with {summary}. The user must press Save there; nothing is created until they do."
                if opened else f"Could not open a browser. Give the user this link: {link}")
