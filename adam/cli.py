"""Command-line entry point.

    python -m adam                      interactive session (each message is a goal)
    python -m adam "plan my weekend"    run one goal and exit
    python -m adam --watch              proactive background mode
    python -m adam --voice              speak answers / take voice input
    python -m adam --briefing           read today's emails, flag what matters, then exit
"""

from __future__ import annotations

import argparse
import os
import sys

from .agent import Agent
from .config import Settings
from .display import RichDisplay
from .learning import apply_feedback
from .llm import LLMClient, LLMError
from .mcp_client import attach_mcp
from .memory import Memory, Reminders
from .vectors import make_embedder
from .voice import Voice
from .watch import Watcher, briefing_goal, claim_daily_briefing

BANNER = r"""
 █████╗ ██████╗  █████╗ ███╗   ███╗
██╔══██╗██╔══██╗██╔══██╗████╗ ████║
███████║██║  ██║███████║██╔████╔██║
██╔══██║██║  ██║██╔══██║██║╚██╔╝██║
██║  ██║██████╔╝██║  ██║██║ ╚═╝ ██║
╚═╝  ╚═╝╚═════╝ ╚═╝  ╚═╝╚═╝     ╚═╝  Autonomous Dynamic Agentic Manager
"""

HELP = """Type a goal in plain English. Commands:
  /memory      show what ADAM remembers about you
  /reminders   show pending reminders
  /good [note] rate the last answer well (I keep what worked)
  /bad [note]  say what was wrong; I save it as a lesson for next time
  /lessons     show what I have learned from feedback
  /help        this help
  /exit        quit"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="adam", description="ADAM: an autonomous personal AI agent.")
    ap.add_argument("goal", nargs="*", help="a goal to run once, then exit")
    ap.add_argument("--watch", action="store_true", help="run proactively in the background (watch mode)")
    ap.add_argument("--briefing", action="store_true", help="morning email briefing: what is important, what needs a reply")
    ap.add_argument("--voice", action="store_true", help="speak answers and accept voice input")
    ap.add_argument("--yes", action="store_true", help="auto-approve risky tools (run_python, overwrite, delete)")
    ap.add_argument("--max-steps", type=int, help="step budget per goal")
    ap.add_argument("--quiet", action="store_true", help="hide tool observations")
    args = ap.parse_args(argv)

    settings = Settings.from_env()
    if args.max_steps:
        settings.max_steps = args.max_steps
    if args.yes:
        settings.auto_approve |= {"run_python", "write_file", "delete_file"}
    settings.voice = settings.voice or args.voice
    settings.ensure_dirs()

    display = RichDisplay(verbose=not args.quiet)
    try:
        llm = LLMClient(settings.base_url, settings.api_key, settings.model, settings.temperature,
                        fallback_models=settings.fallback_models)
    except LLMError as exc:
        display.info(str(exc), "red")
        return 1
    voice = Voice(settings.voice)
    memory = Memory(settings.data_dir)
    memory.embedder = make_embedder(settings)
    display.console.print(f"[cyan]{BANNER}[/]")
    display.info(f"model: {settings.provider}/{settings.model} · workspace: {settings.workspace.resolve()}")
    display.info(f"voice: {voice.status()}")
    display.info(f"memory: {'meaning (vector) + keyword' if memory.embedder else 'keyword'} search, stored in "
                 f"{'Redis' if os.getenv('ADAM_REDIS_URL') else 'JSON files'}")

    try:
        if args.watch:
            watch_agent = Agent(llm, settings, display, memory, interactive=False)
            watch_agent.speak = voice.say_async if settings.voice else None
            connect_mcp(watch_agent, display)
            Watcher(watch_agent, settings, display, voice).loop()
            return 0
        agent = Agent(llm, settings, display, memory, interactive=True)
        connect_mcp(agent, display)
        if settings.voice:
            agent.ctx.ask_user = make_voice_ask(voice, display)  # follow-up questions are spoken and heard too
            agent.speak = voice.say_async                         # speak the answer while it is still being written
        if args.goal or args.briefing:
            result = agent.run(briefing_goal(spoken=settings.voice) if args.briefing else " ".join(args.goal))
            voice.deliver(result.answer, result.streamed)
            return 0 if result.status == "done" else 2
        return repl(agent, display, voice, memory, settings)
    except KeyboardInterrupt:
        display.info("\nGoodbye.")
        return 0
    except LLMError as exc:
        display.info(str(exc), "red")
        return 1


def connect_mcp(agent: Agent, display: RichDisplay) -> None:
    """Register the tools of the MCP servers listed in mcp_servers.json, if any (see adam/mcp_client.py)."""
    client, added, errors = attach_mcp(agent.tools)
    if added:
        display.info(f"MCP: {len(added)} tool(s) from external servers: {', '.join(added)} (each needs your approval)")
    for name, err in errors.items():
        display.info(f"MCP: could not start '{name}': {err}", "yellow")
    agent.mcp = client


def make_voice_ask(voice: Voice, display: RichDisplay):
    """When ADAM needs to ask a follow-up question in voice mode: say it, listen, fall back to typing."""

    def ask(question: str) -> str:
        display.info(f"ADAM asks: {question}", "bold cyan")
        voice.say(question)
        heard = voice.listen()
        if heard:
            display.info(f"You (voice): {heard}", "bold cyan")
            return heard
        return display.ask("(type your answer)")

    return ask


def repl(agent: Agent, display: RichDisplay, voice: Voice, memory: Memory, settings: Settings) -> int:
    from rich.prompt import Prompt

    display.info(HELP)
    greeting = "Good to see you. What shall we get done?"
    display.console.print(f"[bold green]ADAM:[/] {greeting}")
    voice.say(greeting)
    if settings.startup_briefing and claim_daily_briefing(settings):
        display.info("First start today: preparing your daily briefing (system, reminders, calendar, mail)...")
        brief_agent = Agent(agent.llm, settings, display, memory, interactive=False)  # nobody approves anything: risky tools are denied
        brief_agent.speak = voice.say_async if settings.voice else None
        result = brief_agent.run(briefing_goal(spoken=settings.voice))
        voice.deliver(result.answer, result.streamed)
    history: list[tuple[str, str]] = []
    while True:
        heard = voice.listen() if settings.voice else None
        label = "\n[bold cyan]You[/] [dim](type, or just press Enter to talk)[/]" if settings.voice else "\n[bold cyan]You[/]"
        goal = heard or Prompt.ask(label, default="", show_default=False).strip()
        if heard:
            display.info(f"You (voice): {heard}", "bold cyan")
        if not goal:
            continue
        if goal in ("/exit", "/quit", "exit", "quit"):
            voice.say("Goodbye.")
            return 0
        if goal == "/help":
            display.info(HELP)
            continue
        if goal == "/memory":
            display.info("\n".join(f"• {f['fact']}" for f in memory.facts) or "(memory is empty)", "white")
            continue
        if goal.split()[0] in ("/good", "/bad"):
            note = goal.split(maxsplit=1)[1] if len(goal.split()) > 1 else ""
            display.info(apply_feedback(agent.lessons, agent.last_run, goal.startswith("/good"), note), "white")
            continue
        if goal == "/lessons":
            display.info("\n".join(f"• {i['text']}  [{i['source']}, score {i['score']}]" for i in agent.lessons.items)
                         or "(nothing learned yet: try /bad <what to do differently>)", "white")
            continue
        if goal == "/reminders":
            display.info("\n".join(f"• {r['due']}  {r['text']}" for r in Reminders(settings.data_dir).pending()) or "(none)", "white")
            continue
        try:
            result = agent.run(goal, history)
        except LLMError as exc:
            display.info(str(exc), "red")
            continue
        history.append((goal, result.answer))
        voice.deliver(result.answer, result.streamed)


if __name__ == "__main__":
    sys.exit(main())
