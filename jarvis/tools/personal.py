"""Personal-assistant tools: long-term memory, reminders, asking the user."""

from __future__ import annotations

from datetime import datetime

from ..learning import Lessons
from ..memory import Reminders
from .base import ToolContext, ToolRegistry


def register(reg: ToolRegistry, ctx: ToolContext) -> None:
    memory = ctx.memory
    reminders = Reminders(ctx.data_dir)
    lessons = Lessons(ctx.data_dir)

    @reg.register("remember", "Save a durable fact or preference about the user to long-term memory "
                  "(e.g. diet, home city, budget style, people, recurring plans). Do not store secrets or passwords.",
                  {"fact": ("string", "One self-contained sentence, e.g. 'User is vegetarian'"),
                   "category": ("string", "preference | personal | work | other")}, required=["fact"])
    def remember(fact: str, category: str = "other") -> str:
        return memory.remember(fact, category)

    @reg.register("save_lesson", "When the user corrects you, criticises a result, or says how they want things done in future, "
                  "save a short general rule so you do better next time (e.g. 'Give temperatures in Celsius', "
                  "'Keep replies under five lines'). For plain facts about the user, use `remember` instead.",
                  {"lesson": ("string", "One actionable rule, phrased as an instruction to yourself")})
    def save_lesson(lesson: str) -> str:
        item = lessons.add(lesson, "user")
        return f"Learned (lesson #{item['id']}): {item['text']}"

    @reg.register("recall", "Search long-term memory for facts about the user.",
                  {"query": ("string", "What to look for, e.g. 'food preferences'")})
    def recall(query: str) -> str:
        hits = memory.search(query)
        return "\n".join(f"- {f['fact']}" for f in hits) or "Nothing relevant in memory."

    @reg.register("forget", "Remove facts from long-term memory when the user asks you to forget something.",
                  {"text": ("string", "Words identifying the fact(s) to forget")})
    def forget(text: str) -> str:
        return memory.forget(text)

    @reg.register("add_reminder", "Schedule a reminder. JARVIS will announce it when it is due while running in watch mode.",
                  {"text": ("string", "What to remind the user about"),
                   "due": ("string", "Local date-time in ISO format, e.g. '2026-12-01T18:30'. Compute it from the current time.")})
    def add_reminder(text: str, due: str) -> str:
        when = datetime.fromisoformat(due.replace("Z", ""))
        if when.tzinfo:
            when = when.astimezone().replace(tzinfo=None)
        if when < datetime.now():
            return f"ERROR: {when:%Y-%m-%d %H:%M} is in the past; use a future time"
        item = reminders.add(text, when)
        return f"Reminder #{item['id']} set for {when:%a %d %b %H:%M}: {text}"

    @reg.register("list_reminders", "List upcoming reminders.")
    def list_reminders() -> str:
        items = reminders.pending()
        return "\n".join(f"#{r['id']} {r['due']}  {r['text']}" for r in items) or "No pending reminders."

    @reg.register("ask_user", "Ask the user a question when you genuinely cannot proceed without their input "
                  "(a missing key detail or a real choice). Prefer sensible defaults over asking.",
                  {"question": ("string", "A short, specific question")})
    def ask_user(question: str) -> str:
        if not ctx.interactive or ctx.ask_user is None:
            return "The user is away (autonomous mode). Make the most reasonable assumption, state it, and continue."
        answer = ctx.ask_user(question).strip()
        return f"User answered: {answer}" if answer else "User gave no answer. Use your best judgement."
