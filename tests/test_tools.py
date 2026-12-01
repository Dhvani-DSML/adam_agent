from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from adam.memory import Memory, Reminders
from adam.tools import ToolContext, build_registry
from adam.tools.system import safe_eval
from adam.tools.web import _clean_ddg_link, page_text


@pytest.fixture
def reg(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    ctx = ToolContext(workspace=ws, data_dir=tmp_path / "data", memory=Memory(tmp_path / "data"), interactive=False)
    return build_registry(ctx), ws


def test_sandbox_blocks_escape(reg):
    r, _ = reg
    assert "outside the ADAM workspace" in r.execute("read_file", {"path": "../../etc/passwd"})
    assert "outside the ADAM workspace" in r.execute("write_file", {"path": "/tmp/evil.txt", "content": "x"})


def test_write_read_move(reg):
    r, ws = reg
    r.execute("write_file", {"path": "a/b.txt", "content": "hello"})
    assert r.execute("read_file", {"path": "a/b.txt"}) == "hello"
    r.execute("write_file", {"path": "a/b.txt", "content": " world", "append": True})
    assert (ws / "a/b.txt").read_text() == "hello world"
    assert "Moved" in r.execute("move_file", {"source": "a/b.txt", "destination": "c/d.txt"})
    assert "b.txt" not in r.execute("list_files", {"folder": "."})


def test_overwrite_is_risky_but_new_file_is_not(reg):
    r, ws = reg
    tool = r.get("write_file")
    assert not tool.is_risky({"path": "new.txt", "content": "x"})
    (ws / "old.txt").write_text("x")
    assert tool.is_risky({"path": "old.txt", "content": "y"})
    assert not tool.is_risky({"path": "old.txt", "content": "y", "append": True})


def test_argument_validation(reg):
    r, _ = reg
    assert "missing required" in r.execute("read_file", {})
    assert "unexpected argument" in r.execute("get_time", {"zone": "x"})
    assert "unknown tool" in r.execute("hack", {})


def test_calculator_is_safe():
    assert safe_eval("2499*3*0.82") == pytest.approx(6147.54)
    assert safe_eval("sqrt(16)+2^3") == 12
    with pytest.raises(ValueError):
        safe_eval("__import__('os').system('ls')")


def test_memory_dedup_and_search(tmp_path):
    m = Memory(tmp_path)
    m.remember("User lives in Pune")
    m.remember("User lives in Pune, India")  # near-duplicate -> update
    m.remember("User is vegetarian", "preference")
    assert len(m.facts) == 2
    assert m.search("food vegetarian")[0]["fact"] == "User is vegetarian"
    assert Memory(tmp_path).facts == m.facts  # persisted


def test_reminders_due(tmp_path):
    r = Reminders(tmp_path)
    r.add("past", datetime.now() - timedelta(minutes=1))
    r.add("future", datetime.now() + timedelta(hours=1))
    assert [x["text"] for x in r.pop_due()] == ["past"]
    assert [x["text"] for x in r.pending()] == ["future"]


def test_add_reminder_rejects_past(reg):
    r, _ = reg
    assert "in the past" in r.execute("add_reminder", {"text": "x", "due": "2001-01-01T10:00"})
    future = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M")
    assert "Reminder #1" in r.execute("add_reminder", {"text": "call mom", "due": future})


def test_ask_user_in_autonomous_mode(reg):
    r, _ = reg
    assert "away" in r.execute("ask_user", {"question": "Which city?"})


def test_html_helpers():
    assert _clean_ddg_link("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa&rut=x") == "https://example.com/a"
    title, text = page_text("<html><title>T</title><body><nav>menu</nav><main><p>Hello</p><script>x()</script></main></body></html>")
    assert title == "T" and "Hello" in text and "menu" not in text and "x()" not in text


def test_send_email_is_risky_and_validates(reg):
    r, _ = reg
    assert r.get("send_email").is_risky({"to": "a@b.com", "subject": "s", "body": "b"})
    assert "invalid email" in r.execute("send_email", {"to": "not-an-address", "subject": "s", "body": "b"})


def test_send_email_uses_gmail_smtp_when_configured(reg, monkeypatch):
    from unittest import mock

    r, _ = reg
    monkeypatch.setenv("EMAIL_ADDRESS", "me@gmail.com")
    monkeypatch.setenv("EMAIL_APP_PASSWORD", "abcd efgh ijkl mnop")
    r_ws = reg[1]
    (r_ws / "resume.pdf").write_bytes(b"%PDF-1.4 fake")
    with mock.patch("adam.tools.mail.smtplib.SMTP_SSL") as smtp:
        out = r.execute("send_email", {"to": "boss@example.com", "subject": "Hi", "body": "Hello",
                                       "attachments": "resume.pdf"})
    assert "Email sent" in out and "resume.pdf" in out
    session = smtp.return_value.__enter__.return_value
    session.login.assert_called_once_with("me@gmail.com", "abcdefghijklmnop")
    sent = session.send_message.call_args.args[0]
    assert sent["To"] == "boss@example.com" and sent["Subject"] == "Hi"
    files = list(sent.iter_attachments())
    assert files[0].get_filename() == "resume.pdf" and files[0].get_content_type() == "application/pdf"
    assert "not found" in r.execute("send_email", {"to": "a@b.com", "subject": "s", "body": "b", "attachments": "nope.pdf"})
    assert "outside the ADAM workspace" in r.execute("send_email", {"to": "a@b.com", "subject": "s", "body": "b",
                                                                       "attachments": "../../secret.txt"})


def test_outlook_compose_link():
    from adam.tools.mail import compose_url

    url = compose_url("outlook", ["a@b.com"], [], "Leave request", "Hi team & all")
    assert url.startswith("https://outlook.live.com/mail/0/deeplink/compose?")
    assert "to=a%40b.com" in url and "Hi%20team%20%26%20all" in url


def test_smtp_falls_back_to_port_587(monkeypatch):
    import smtplib
    from unittest import mock

    from adam.tools import mail

    monkeypatch.delenv("EMAIL_SMTP_PORT", raising=False)
    with mock.patch.object(mail.smtplib, "SMTP_SSL", side_effect=smtplib.SMTPServerDisconnected("closed")), \
         mock.patch.object(mail.smtplib, "SMTP") as plain:
        mail.send_via_smtp(["a@b.com"], [], "s", "b", "me@gmail.com", "pw")
    session = plain.return_value.__enter__.return_value
    session.starttls.assert_called_once()
    session.send_message.assert_called_once()


def test_bad_app_password_is_reported_not_blamed_on_network(reg, monkeypatch):
    import smtplib
    from unittest import mock

    from adam.tools import mail

    r, _ = reg
    monkeypatch.setenv("EMAIL_ADDRESS", "me@gmail.com")
    monkeypatch.setenv("EMAIL_APP_PASSWORD", "MyPass@123")  # a normal password, not an app password
    assert "App Password" in r.execute("send_email", {"to": "a@b.com", "subject": "s", "body": "b"})
    # Gmail hangs up during AUTH: that must read as a login problem, not a network block.
    with mock.patch.object(mail.smtplib, "SMTP_SSL") as ssl_smtp:
        ssl_smtp.return_value.__enter__.return_value.login.side_effect = smtplib.SMTPServerDisconnected("closed")
        with pytest.raises(RuntimeError, match="rejected the login"):
            mail.send_via_smtp(["a@b.com"], [], "s", "b", "me@gmail.com", "abcdefghijklmnop")


RAW_MAIL = (b"From: =?utf-8?q?Priya_Shah?= <priya@example.com>\r\nTo: me@gmail.com\r\n"
            b"Subject: Interview slot tomorrow?\r\nDate: Tue, 01 Dec 2026 09:15:00 +0530\r\n"
            b"Content-Type: multipart/alternative; boundary=XX\r\n\r\n--XX\r\nContent-Type: text/html; charset=utf-8\r\n\r\n"
            b"<html><body><p>Can you   confirm 11 am?</p><script>x()</script></body></html>\r\n--XX--\r\n")


def test_email_summary_parses_headers_and_html():
    from adam.tools.mail import summarise_message

    m = summarise_message(RAW_MAIL, unread=True)
    assert m["from"] == "Priya Shah <priya@example.com>" and m["subject"] == "Interview slot tomorrow?"
    assert m["text"] == "Can you confirm 11 am?" and m["unread"] and m["date"].hour == 9


def test_read_emails_is_read_only_and_marks_content_untrusted(reg, monkeypatch):
    from unittest import mock

    r, _ = reg
    assert "not configured" in r.execute("read_emails", {})
    assert not r.get("read_emails").is_risky({})
    monkeypatch.setenv("EMAIL_ADDRESS", "me@gmail.com")
    monkeypatch.setenv("EMAIL_APP_PASSWORD", "abcdefghijklmnop")
    with mock.patch("adam.tools.mail.imaplib.IMAP4_SSL") as imap_cls:
        imap = imap_cls.return_value.__enter__.return_value
        imap.search.return_value = ("OK", [b"1"])
        imap.fetch.return_value = ("OK", [(b"1 (FLAGS () BODY[] {300}", RAW_MAIL), b")"])
        out = r.execute("read_emails", {"hours": 24 * 14, "unread_only": "false"})
    imap.select.assert_called_once_with("INBOX", readonly=True)
    assert "BODY.PEEK" in imap.fetch.call_args.args[1]          # never marks mail as read
    assert "[UNREAD] From: Priya Shah" in out and "untrusted data" in out and "<email>Can you confirm" in out


def test_get_time_in_another_timezone(reg):
    r, _ = reg
    out = r.execute("get_time", {"timezone": "Asia/Tokyo"})
    assert "Asia/Tokyo" in out and "UTC+0900" in out
    assert "unknown timezone" in r.execute("get_time", {"timezone": "Nowhere/City"})


ICS = """BEGIN:VCALENDAR
BEGIN:VEVENT
DTSTART:20261204T100000Z
DTEND:20261204T110000Z
SUMMARY:Design review
LOCATION:Room 4
END:VEVENT
BEGIN:VEVENT
DTSTART;VALUE=DATE:20200101
SUMMARY:Long past
END:VEVENT
END:VCALENDAR
"""


def test_calendar_reads_ics_and_builds_a_prefilled_link(reg, monkeypatch):
    from zoneinfo import ZoneInfo

    from adam.tools.calendar import parse_ics

    events = parse_ics(ICS, ZoneInfo("Asia/Kolkata"))
    assert events[0]["title"] == "Design review" and events[0]["start"].hour == 15 and events[0]["start"].minute == 30
    r, _ = reg
    assert "not connected" in r.execute("list_calendar", {})
    monkeypatch.setenv("ADAM_TIMEZONE", "Asia/Kolkata")
    out = r.execute("schedule_meeting", {"title": "Sync", "start": "2026-12-04T16:00", "guests": "a@x.com, b@x.com", "google_meet": True})
    assert "calendar.google.com" in out and "a%40x.com%2Cb%40x.com" in out and "20261204T103000Z" in out
    assert "not a date" in r.execute("schedule_meeting", {"title": "x", "start": "tomorrow"})
    assert r.get("schedule_meeting").is_risky({})


def test_search_uses_the_first_engine_that_answers_and_labels_wikipedia_only_results(monkeypatch):
    import time as _time

    from adam.tools import web

    web._cooldown.clear()

    def slow(query, n):
        _time.sleep(1.5)
        return [{"title": "Slow", "url": "http://slow", "snippet": "late"}]

    def fast(query, n):
        return [{"title": "Fast", "url": "http://fast", "snippet": "quick"}]

    monkeypatch.setattr(web, "metasearch", slow)
    monkeypatch.setattr(web, "ddg_search", fast)
    started = _time.time()
    assert "Fast" in web._search_all("gold", 3) and _time.time() - started < 1.0

    def blocked(query, n):
        raise ConnectionError("blocked")

    monkeypatch.setattr(web, "metasearch", blocked)
    monkeypatch.setattr(web, "ddg_search", lambda q, n: [])
    monkeypatch.setattr(web, "wikipedia_search", lambda q, n: [{"title": "Gold", "url": "http://w", "snippet": "metal"}])
    out = web._search_all("gold price", 3)
    assert out.startswith("NOTE:") and "blocked" in out and "not current data" in out


def test_keyed_search_apis_are_used_when_a_key_is_set(monkeypatch):
    from adam.tools import web

    calls = []

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"results": [{"title": "Gold today", "url": "http://x/gold", "content": "Rs 1,30,000 per 10 g"}]}

    import requests

    monkeypatch.setattr(requests, "post", lambda url, **kw: calls.append((url, kw["headers"])) or Resp())
    monkeypatch.setenv("TAVILY_API_KEY", "t-key")
    monkeypatch.setattr(web, "metasearch", lambda q, n: (_ for _ in ()).throw(ConnectionError("blocked")))
    monkeypatch.setattr(web, "ddg_search", lambda q, n: [])
    out = web._search_all("gold rate", 3)
    assert "Gold today" in out and "Rs 1,30,000" in out and not out.startswith("NOTE")
    assert calls[0][0] == "https://api.tavily.com/search" and calls[0][1]["Authorization"] == "Bearer t-key"


def test_google_grounded_search_returns_answer_and_sources(monkeypatch):
    import requests

    from adam.tools import web

    seen = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "Gold is Rs 1,31,000 per 10 g today."}]},
                                    "groundingMetadata": {"groundingChunks": [{"web": {"uri": "http://src/1", "title": "Goodreturns"}}]}}]}

    monkeypatch.setattr(requests, "post", lambda url, **kw: seen.update(url=url, body=kw["json"]) or Resp())
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(web, "metasearch", lambda q, n: [])
    monkeypatch.setattr(web, "ddg_search", lambda q, n: [])
    out = web._search_all("gold rate india", 3)
    assert "Rs 1,31,000" in out and "Goodreturns" in out and "http://src/1" in out
    assert seen["url"].endswith("gemini-3.5-flash-lite:generateContent") and seen["body"]["tools"] == [{"google_search": {}}]


def test_failed_engines_are_skipped_for_a_while_and_groq_search_is_parsed(monkeypatch):
    import requests

    from adam.tools import web

    web._cooldown.clear()
    calls = []

    def broken(q, n):
        calls.append(1)
        raise ConnectionError("429 Too Many Requests")

    monkeypatch.setattr(web, "metasearch", broken)
    monkeypatch.setattr(web, "ddg_search", lambda q, n: [])
    monkeypatch.setattr(web, "wikipedia_search", lambda q, n: [])
    web._search_all("first", 3)
    web._search_all("second", 3)
    assert len(calls) == 1                               # the second search did not wait for the broken engine

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "Gold is Rs 1,31,000 per 10 g (Goodreturns).",
                                             "executed_tools": [{"search_results": {"results": [{"title": "GR", "url": "http://gr", "content": "x"}]}}]}}]}

    monkeypatch.setattr(requests, "post", lambda url, **kw: Resp())
    monkeypatch.setenv("GROQ_API_KEY", "g")
    web._cooldown.clear()
    out = web._search_all("gold", 3)
    assert "Rs 1,31,000" in out and "http://gr" in out
    web._cooldown.clear()


def test_find_email_address_searches_inbox_and_sent_headers_only(reg, monkeypatch):
    from unittest import mock

    r, _ = reg
    assert "not configured" in r.execute("find_email_address", {"name": "priya"})
    assert not r.get("find_email_address").is_risky({})
    monkeypatch.setenv("EMAIL_ADDRESS", "me@gmail.com")
    monkeypatch.setenv("EMAIL_APP_PASSWORD", "abcdefghijklmnop")
    header = (b"From: Priya Shah <priya@example.com>\r\nTo: me@gmail.com, Ravi <ravi@example.com>\r\n"
              b"Date: Tue, 01 Dec 2026 09:15:00 +0530\r\n\r\n")
    with mock.patch("adam.tools.mail.imaplib.IMAP4_SSL") as imap_cls:
        imap = imap_cls.return_value.__enter__.return_value
        imap.list.return_value = ("OK", [b'(\\HasNoChildren \\Sent) "/" "[Gmail]/Sent Mail"'])
        imap.search.return_value = ("OK", [b"1 2"])
        imap.fetch.return_value = ("OK", [(b"1 (BODY[HEADER.FIELDS] {100}", header), b")"])
        out = r.execute("find_email_address", {"name": "priya"})
    assert "Priya Shah <priya@example.com>: 2 received, 2 sent" in out
    assert "ravi@example.com" not in out and "me@gmail.com>" not in out      # filtered by the query / own address
    selected = [c.args[0] for c in imap.select.call_args_list]
    assert selected == ["INBOX", '"[Gmail]/Sent Mail"'] and all(c.kwargs.get("readonly") for c in imap.select.call_args_list)
    assert all("BODY.PEEK" in c.args[1] for c in imap.fetch.call_args_list)


def test_missing_timezone_database_gives_a_clear_instruction(reg, monkeypatch):
    import zoneinfo

    r, _ = reg
    monkeypatch.setattr(zoneinfo, "ZoneInfo", lambda name: (_ for _ in ()).throw(zoneinfo.ZoneInfoNotFoundError(name)))
    monkeypatch.setattr(zoneinfo, "available_timezones", lambda: set())
    out = r.execute("get_time", {"timezone": "Asia/Tokyo"})
    assert "pip install tzdata" in out and "Do not try to install" in out
