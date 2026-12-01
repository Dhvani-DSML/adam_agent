"""Terminal presentation. The agent calls these hooks; it never prints directly,
so a web UI, a voice-only UI or a silent test display can replace this class."""

from __future__ import annotations

import json
from typing import Any


def _short(value: Any, limit: int) -> str:
    """One-line, length-limited, and escaped so text like "[done]" isn't read as Rich markup."""
    from rich.markup import escape

    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = text.replace("\n", " ")
    return escape(text if len(text) <= limit else text[: limit - 1] + "…")


class Display:
    """No-op base display (used by tests and as the interface)."""

    def goal(self, goal: str) -> None: ...
    def plan(self, steps: list[dict]) -> None: ...
    def thought(self, text: str) -> None: ...
    def tool_call(self, step: int, name: str, args: dict) -> None: ...
    def observation(self, text: str) -> None: ...
    def review(self, approved: bool, feedback: str) -> None: ...
    def answer(self, text: str, stats: str, streamed: bool = False) -> None: ...
    def stream_text(self, piece: str) -> None: ...
    def stream_end(self) -> None: ...
    def info(self, text: str, style: str = "dim") -> None: ...

    def confirm(self, name: str, args: dict) -> bool:
        return False

    def ask(self, question: str) -> str:
        return ""


class RichDisplay(Display):
    def __init__(self, verbose: bool = True):
        from rich.console import Console

        self.console = Console()
        self.verbose = verbose
        self._streaming = False

    def goal(self, goal: str) -> None:
        from rich.markup import escape
        from rich.panel import Panel

        self.console.print(Panel(escape(goal), title="[bold cyan]Goal", border_style="cyan"))

    def plan(self, steps: list[dict]) -> None:
        icons = {"done": "[green]✔[/]", "in_progress": "[yellow]➜[/]", "skipped": "[dim]–[/]"}
        lines = [f"  {icons.get(s.get('status'), '[dim]○[/]')} {_short(s.get('step', ''), 200)}" for s in steps]
        self.console.print("[bold magenta]Plan[/]\n" + "\n".join(lines))

    def thought(self, text: str) -> None:
        if text.strip():
            self.console.print(f"[italic dim]💭 {_short(text, 400)}[/]")

    def tool_call(self, step: int, name: str, args: dict) -> None:
        self.console.print(f"[bold blue]#{step} ⚙ {name}[/] [dim]{_short(args, 160)}[/]")

    def observation(self, text: str) -> None:
        if self.verbose:
            style = "red" if text.startswith(("ERROR", "Denied", "User declined")) else "dim"
            self.console.print(f"   [{style}]↳ {_short(text, 220)}[/]")

    def review(self, approved: bool, feedback: str) -> None:
        mark = "[green]approved[/]" if approved else "[yellow]sent back[/]"
        self.console.print(f"[bold]🪞 Self-review:[/] {mark} [dim]{_short(feedback, 300)}[/]")

    def stream_text(self, piece: str) -> None:
        """Text arriving live from the model: print it as it comes, with no Markdown rendering."""
        if not self._streaming:
            self._streaming = True
            self.console.print("[bold green]ADAM:[/] ", end="")
        self.console.print(piece, end="", markup=False, highlight=False, soft_wrap=True)

    def stream_end(self) -> None:
        if self._streaming:
            self._streaming = False
            self.console.print()

    def answer(self, text: str, stats: str, streamed: bool = False) -> None:
        from rich.markdown import Markdown
        from rich.panel import Panel

        if streamed:  # the text was already printed live: only add the timing footer
            self.console.print(f"[dim]{_short(stats, 300)}[/]")
            return
        self.console.print(Panel(Markdown(text), title="[bold green]ADAM", subtitle=f"[dim]{_short(stats, 200)}", border_style="green"))

    def info(self, text: str, style: str = "dim") -> None:
        from rich.markup import escape

        self.console.print(f"[{style}]{escape(text)}[/]")

    def confirm(self, name: str, args: dict) -> bool:
        from rich.prompt import Confirm

        self.console.print(f"[bold red]⚠ ADAM wants to run a risky action:[/] {_short(name, 60)}")
        self.console.print(f"[dim]{_short(args, 1200)}[/]")
        return Confirm.ask("Allow it?", default=False)

    def ask(self, question: str) -> str:
        from rich.prompt import Prompt

        return Prompt.ask(f"[bold cyan]ADAM asks:[/] {_short(question, 500)}")
