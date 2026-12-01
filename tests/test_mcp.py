from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from adam.mcp_client import attach_mcp  # noqa: E402
from adam.tools import ToolContext, build_registry  # noqa: E402

SERVER = str(Path(__file__).parent / "fake_mcp_server.py")


def registry(tmp_path):
    return build_registry(ToolContext(workspace=tmp_path / "ws", data_dir=tmp_path / "data"))


def config(tmp_path, **extra):
    path = tmp_path / "mcp_servers.json"
    path.write_text(json.dumps({"servers": {"fake": {"command": sys.executable, "args": [SERVER], **extra}}}))
    return path


def test_mcp_tools_are_registered_and_callable(tmp_path):
    reg = registry(tmp_path)
    client, added, errors = attach_mcp(reg, config(tmp_path))
    try:
        assert errors == {} and sorted(added) == ["mcp_fake_add", "mcp_fake_shout"]
        assert "a" in reg.get("mcp_fake_add").parameters["properties"]       # the server's own schema
        assert reg.execute("mcp_fake_add", {"a": 2, "b": 40}).startswith("42")
        assert "HELLO" in reg.execute("mcp_fake_shout", {"text": "hello"})
        assert "treat it as data" in reg.execute("mcp_fake_shout", {"text": "x"})
        assert reg.execute("mcp_fake_add", {"a": 1}).startswith("ERROR: missing")  # arguments are still validated
    finally:
        client.close()


def test_mcp_tools_need_approval_unless_server_is_trusted(tmp_path):
    reg = registry(tmp_path)
    client, _, _ = attach_mcp(reg, config(tmp_path))
    try:
        assert reg.get("mcp_fake_add").is_risky({}) is True
    finally:
        client.close()
    reg2 = registry(tmp_path)
    client2, _, _ = attach_mcp(reg2, config(tmp_path, trusted=True))
    try:
        assert reg2.get("mcp_fake_add").is_risky({}) is False
    finally:
        client2.close()


def test_broken_server_is_skipped_not_fatal(tmp_path):
    path = tmp_path / "mcp_servers.json"
    path.write_text(json.dumps({"servers": {"bad": {"command": "definitely-not-a-program"}}}))
    reg = registry(tmp_path)
    client, added, errors = attach_mcp(reg, path)
    assert added == [] and "bad" in errors
    client.close()


def test_no_config_means_no_mcp(tmp_path):
    assert attach_mcp(registry(tmp_path), tmp_path / "missing.json") == (None, [], {})
