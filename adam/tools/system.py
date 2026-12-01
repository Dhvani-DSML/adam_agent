"""Computer tools: time, system status, safe calculator, Python sandbox, open URL."""

from __future__ import annotations

import ast
import math
import operator
import subprocess
import sys
import tempfile
import webbrowser
from datetime import datetime
from pathlib import Path

from .base import ToolContext, ToolRegistry

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {name: getattr(math, name) for name in ("sqrt", "log", "log10", "exp", "sin", "cos", "tan", "ceil", "floor")}
_FUNCS.update(abs=abs, round=round, min=min, max=max)


def safe_eval(expr: str) -> float:
    """Evaluate arithmetic without eval(): walk the AST and allow only numbers, operators and math functions."""

    def ev(node: ast.AST):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 1000:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        if isinstance(node, ast.Name) and node.id in ("pi", "e"):
            return getattr(math, node.id)
        raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")

    return ev(ast.parse(expr.replace("^", "**"), mode="eval"))


def system_snapshot() -> dict:
    import psutil

    disk = psutil.disk_usage(str(Path.home()))
    snap = {
        "time": datetime.now().astimezone().strftime("%A %d %B %Y, %H:%M %Z"),
        "cpu_percent": psutil.cpu_percent(interval=0.5),
        "memory_percent": psutil.virtual_memory().percent,
        "disk_percent": disk.percent,
        "disk_free_gb": round(disk.free / 1e9, 1),
        "battery": None,
    }
    bat = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    if bat is not None:
        snap["battery"] = {"percent": round(bat.percent), "plugged_in": bat.power_plugged}
    top = sorted(psutil.process_iter(["name", "cpu_percent", "memory_percent"]),
                 key=lambda p: p.info.get("memory_percent") or 0, reverse=True)[:5]
    snap["top_memory_processes"] = [{"name": p.info["name"], "memory_percent": round(p.info["memory_percent"] or 0, 1)} for p in top]
    return snap


def register(reg: ToolRegistry, ctx: ToolContext) -> None:

    @reg.register("get_time", "Current date, time and weekday: local by default, or in any place via an IANA timezone "
                  "such as 'Asia/Tokyo' or 'America/New_York'. Use this for 'what time is it in <city>'; no search or maths needed.",
                  {"timezone": ("string", "Optional IANA timezone name, e.g. Asia/Tokyo; omit for local time")}, required=[])
    def get_time(timezone: str = "") -> str:
        if not timezone:
            return datetime.now().astimezone().strftime("%A %d %B %Y, %H:%M:%S %Z (UTC%z)")
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

        try:
            now = datetime.now(ZoneInfo(timezone))
        except (ZoneInfoNotFoundError, ValueError, OSError):
            from zoneinfo import available_timezones

            if not available_timezones():  # Windows has no system time-zone database; the `tzdata` package supplies it
                return ("ERROR: this computer has no time-zone database. Tell the user to run `pip install tzdata` in "
                        "ADAM's environment (or `pip install -r requirements.txt`) and restart ADAM. Do not try to "
                        "install anything yourself and do not use run_python for this.")
            return f"ERROR: unknown timezone '{timezone}'. Use an IANA name such as Asia/Tokyo or Europe/London."
        return now.strftime("%A %d %B %Y, %H:%M:%S %Z (UTC%z)") + f" in {timezone}"

    @reg.register("system_status", "Check this computer: CPU, memory, disk, battery and the heaviest processes.")
    def system_status() -> dict:
        return system_snapshot()

    @reg.register("calculator", "Evaluate an arithmetic expression exactly, e.g. '2499*3*0.82' or 'sqrt(2)*10'. Use this instead of mental math.",
                  {"expression": ("string", "Arithmetic expression")})
    def calculator(expression: str) -> str:
        return f"{expression} = {safe_eval(expression)}"

    @reg.register("run_python", "Run a short Python 3 script (data processing, analysis, file conversion) inside the workspace "
                  "folder and return its output. Use print() to show results. 30 second limit. Requires user approval.",
                  {"code": ("string", "Python source code")}, risky=True)
    def run_python(code: str) -> str:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
            fh.write(code)
            script = fh.name
        try:
            proc = subprocess.run([sys.executable, "-I", script], cwd=ctx.workspace, capture_output=True,
                                  text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return "ERROR: script timed out after 30 seconds"
        finally:
            Path(script).unlink(missing_ok=True)
        out = (proc.stdout or "")[-6000:]
        err = (proc.stderr or "")[-3000:]
        return f"exit code {proc.returncode}\nSTDOUT:\n{out or '(empty)'}" + (f"\nSTDERR:\n{err}" if err else "")

    @reg.register("open_url", "Open a URL in the user's web browser (only when the user is present).",
                  {"url": ("string", "http(s) URL")})
    def open_url(url: str) -> str:
        if not ctx.interactive:
            return "Not opened: the user is away (watch mode). Mention the link in your answer instead."
        if not url.startswith(("http://", "https://")):
            return "ERROR: only http(s) URLs can be opened"
        return "Opened in browser." if webbrowser.open(url) else "Could not open a browser on this machine."
