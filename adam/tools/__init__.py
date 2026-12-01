"""Builds the full tool set for one ADAM session."""

from __future__ import annotations

from . import calendar, files, mail, personal, system, web
from .base import Tool, ToolContext, ToolRegistry

__all__ = ["Tool", "ToolContext", "ToolRegistry", "build_registry"]


def build_registry(ctx: ToolContext) -> ToolRegistry:
    reg = ToolRegistry()
    for module in (system, web, files, personal, mail, calendar):
        module.register(reg, ctx)
    return reg
