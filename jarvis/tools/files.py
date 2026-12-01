"""File tools, sandboxed to the JARVIS workspace folder.

Every path the model gives is resolved against the workspace and rejected if it
escapes it (`../../etc/passwd`, absolute paths, symlinks pointing outside).
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from .base import ToolContext, ToolRegistry

MAX_READ_CHARS = 12000


def safe_path(workspace: Path, rel: str) -> Path:
    root = workspace.resolve()
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        raise PermissionError(f"'{rel}' is outside the JARVIS workspace; only paths inside it are allowed")
    return target


def register(reg: ToolRegistry, ctx: ToolContext) -> None:
    ws = ctx.workspace

    @reg.register("list_files", "List files and folders inside the workspace (or a sub-folder of it), with sizes and modified times.",
                  {"folder": ("string", "Sub-folder relative to the workspace. Use '.' for the workspace root.")}, required=[])
    def list_files(folder: str = ".") -> str:
        base = safe_path(ws, folder)
        if not base.is_dir():
            return f"ERROR: '{folder}' is not a folder"
        rows = []
        for p in sorted(base.rglob("*")):
            if any(part.startswith(".") for part in p.relative_to(base).parts):
                continue
            rel = p.relative_to(ws.resolve()).as_posix()
            if p.is_dir():
                rows.append(f"[dir]  {rel}/")
            else:
                st = p.stat()
                rows.append(f"[file] {rel}  ({st.st_size} bytes, modified {datetime.fromtimestamp(st.st_mtime):%Y-%m-%d %H:%M})")
        return "\n".join(rows[:300]) or f"(folder '{folder}' is empty)"

    @reg.register("read_file", "Read a text file from the workspace.",
                  {"path": ("string", "File path relative to the workspace")})
    def read_file(path: str) -> str:
        p = safe_path(ws, path)
        if not p.is_file():
            return f"ERROR: file '{path}' does not exist"
        text = p.read_text(encoding="utf-8", errors="replace")
        if len(text) > MAX_READ_CHARS:
            return text[:MAX_READ_CHARS] + f"\n...[truncated, file has {len(text)} characters]"
        return text

    def _overwrites(args: dict) -> bool:
        try:
            return not args.get("append") and safe_path(ws, args.get("path", "")).exists()
        except PermissionError:
            return False  # the tool itself will refuse it

    @reg.register("write_file", "Create a text file in the workspace (notes, reports, plans, code). "
                  "Set append=true to add to an existing file. Overwriting an existing file requires the user's approval.",
                  {"path": ("string", "File path relative to the workspace, e.g. 'notes/trip.md'"),
                   "content": ("string", "Full text to write"),
                   "append": ("boolean", "Append instead of replacing (default false)")},
                  required=["path", "content"], risky=_overwrites)
    def write_file(path: str, content: str, append: bool = False) -> str:
        p = safe_path(ws, path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a" if append else "w", encoding="utf-8") as fh:
            fh.write(content)
        return f"{'Appended' if append else 'Wrote'} {len(content)} characters to {p.relative_to(ws.resolve()).as_posix()}"

    @reg.register("move_file", "Move or rename a file/folder inside the workspace. Refuses to overwrite.",
                  {"source": ("string", "Existing path relative to the workspace"),
                   "destination": ("string", "New path relative to the workspace (folders are created)")})
    def move_file(source: str, destination: str) -> str:
        src, dst = safe_path(ws, source), safe_path(ws, destination)
        if not src.exists():
            return f"ERROR: '{source}' does not exist"
        if dst.exists():
            return f"ERROR: '{destination}' already exists; choose another name"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        return f"Moved {source} -> {destination}"

    @reg.register("delete_file", "Delete a file from the workspace. Always requires the user's approval.",
                  {"path": ("string", "File path relative to the workspace")}, risky=True)
    def delete_file(path: str) -> str:
        p = safe_path(ws, path)
        if not p.is_file():
            return f"ERROR: '{path}' is not a file"
        p.unlink()
        return f"Deleted {path}"
