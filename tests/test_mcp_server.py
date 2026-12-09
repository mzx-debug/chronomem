"""Tests for the MCP server.

The protocol is tested as a protocol: request in, response out, no in-process
shortcuts. One integration test drives a real subprocess over pipes, because
framing bugs (stray prints on stdout, missing newline, an extra reply to a
notification) are exactly the class of bug that only shows up in a real
transport.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from chronomem import InMemoryStore, MemoryWriter, RuleBasedJudge
from chronomem.mcp_server import McpServer, build_from_env
from chronomem.temporal import RuleBasedResolver

T = datetime(2023, 6, 1, tzinfo=timezone.utc)


@pytest.fixture()
def server(tmp_path: Path) -> McpServer:
    store = InMemoryStore()
    return McpServer(
        store=store,
        writer=MemoryWriter(store, RuleBasedJudge()),
        extractor=None,
        state_path=tmp_path / "memory.json",
        default_budget=200,
    )


def call(server: McpServer, tool: str, arguments: dict):
    response = server.handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        }
    )
    assert "result" in response, response
    return response["result"]


def text_of(result: dict) -> str:
    return "\n".join(block["text"] for block in result["content"])


# -- handshake -----------------------------------------------------------


def test_initialize_echoes_a_supported_version(server: McpServer):
    response = server.handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {}},
        }
    )
    result = response["result"]
    assert result["protocolVersion"] == "2024-11-05"
    assert result["capabilities"]["tools"] == {"listChanged": False}
    assert result["serverInfo"]["name"] == "chronomem"


def test_unknown_protocol_version_falls_back_to_ours(server: McpServer):
    result = server.handle(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "1999"}}
    )["result"]
    assert result["protocolVersion"] == "2024-11-05"


def test_initialized_notification_gets_no_reply(server: McpServer):
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_ping_is_answered(server: McpServer):
    assert server.handle({"jsonrpc": "2.0", "id": 7, "method": "ping"})["result"] == {}


def test_tools_are_advertised_with_schemas(server: McpServer):
    tools = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    names = {tool["name"] for tool in tools}
    assert names == {"memory_write", "memory_recall", "memory_timeline", "memory_stats"}
    for tool in tools:
        assert tool["inputSchema"]["type"] == "object"
        assert tool["description"]


def test_unknown_method_is_a_protocol_error(server: McpServer):
    response = server.handle({"jsonrpc": "2.0", "id": 2, "method": "nope"})
    assert response["error"]["code"] == -32601
    assert "id" in response


def test_batch_requests_are_handled_in_order(server: McpServer):
    responses = server.handle(
        [
            {"jsonrpc": "2.0", "id": 1, "method": "ping"},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        ]
    )
    assert [r["id"] for r in responses] == [1, 2]


# -- memory_write --------------------------------------------------------


def test_write_structured_facts(server: McpServer):
    result = call(
        server,
        "memory_write",
        {
            "facts": [
                {"predicate": "residence", "value": "Guangzhou", "valid_from": T.isoformat()},
                {"predicate": "residence", "value": "Beijing",
                 "valid_from": (T + timedelta(days=120)).isoformat()},
            ]
        },
    )
    assert "insert=1" in text_of(result)
    assert not result["isError"]
    assert len(server.store.all()) == 2


def test_second_fact_closes_the_first(server: McpServer):
    call(server, "memory_write", {"facts": [{"predicate": "residence", "value": "Guangzhou",
                                             "valid_from": T.isoformat()}]})
    result = call(
        server,
        "memory_write",
        {"facts": [{"predicate": "residence", "value": "Beijing",
                    "valid_from": (T + timedelta(days=30)).isoformat()}]},
    )
    assert "supersede=1" in text_of(result)
    assert "closed" in call(server, "memory_timeline", {"slot": "user::residence"})["content"][0][
        "text"
    ]


def test_write_with_text_without_a_model_is_a_clear_error(server: McpServer):
    result = call(server, "memory_write", {"text": "I live in Guangzhou."})
    assert result["isError"] is True
    assert "no extraction model configured" in text_of(result)


def test_write_requires_text_or_facts(server: McpServer):
    result = call(server, "memory_write", {})
    assert result["isError"] is True


def test_bad_instant_is_reported_not_crashed(server: McpServer):
    result = call(server, "memory_write",
                  {"facts": [{"predicate": "residence", "value": "X", "valid_from": "soon"}]})
    assert result["isError"] is True
    assert "ISO-8601" in text_of(result)


def test_fact_without_value_is_rejected(server: McpServer):
    result = call(server, "memory_write", {"facts": [{"predicate": "residence"}]})
    assert result["isError"] is True


# -- memory_recall -------------------------------------------------------


def test_recall_resolves_the_instant_from_the_question(server: McpServer):
    call(server, "memory_write", {"facts": [
        {"predicate": "residence", "value": "Guangzhou", "valid_from": T.isoformat()},
        {"predicate": "residence", "value": "Beijing",
         "valid_from": (T + timedelta(days=120)).isoformat()},
        {"predicate": "residence", "value": "Shanghai",
         "valid_from": (T + timedelta(days=200)).isoformat()},
    ]})

    # Guangzhou covers June; Beijing starts at the end of September.
    past = call(server, "memory_recall", {"question": "Where did I live in August 2023?"})
    assert "Guangzhou" in text_of(past)
    assert "Beijing" not in text_of(past), "a later fact must not leak into a past query"

    october = call(server, "memory_recall", {"question": "Where did I live in October 2023?"})
    assert "Beijing" in text_of(october)
    assert "Shanghai" not in text_of(october)

    present = call(server, "memory_recall", {"question": "Where do I live now?"})
    assert "Shanghai" in text_of(present)


def test_recall_reports_the_resolved_instant(server: McpServer):
    text = text_of(call(server, "memory_recall", {"question": "Where did I live in August 2023?"}))
    assert "2023-08-15" in text


def test_recall_on_an_empty_store_still_answers(server: McpServer):
    result = call(server, "memory_recall", {"question": "Where do I live?"})
    assert not result["isError"]
    assert "no relevant memories" in text_of(result)


def test_recall_honours_the_budget(server: McpServer):
    for index in range(30):
        call(server, "memory_write", {"facts": [{
            "predicate": f"attribute_{index}", "value": f"value_{index}",
            "valid_from": T.isoformat(),
        }]})
    result = call(server, "memory_recall", {"question": "anything", "budget": 40})
    assert len(text_of(result)) < 400, "a strict budget must actually bound the output"


# -- timeline and stats --------------------------------------------------


def test_timeline_shows_every_interval_in_order(server: McpServer):
    call(server, "memory_write", {"facts": [
        {"predicate": "residence", "value": "Guangzhou", "valid_from": T.isoformat()},
        {"predicate": "residence", "value": "Beijing",
         "valid_from": (T + timedelta(days=120)).isoformat()},
    ]})
    text = text_of(call(server, "memory_timeline", {"slot": "user::residence"}))
    assert text.index("Guangzhou") < text.index("Beijing")


def test_timeline_without_a_slot_lists_slots(server: McpServer):
    call(server, "memory_write", {"facts": [{"predicate": "residence", "value": "X"}]})
    text = text_of(call(server, "memory_timeline", {}))
    assert "user::residence" in text


def test_stats_counts_open_and_closed(server: McpServer):
    call(server, "memory_write", {"facts": [
        {"predicate": "residence", "value": "Guangzhou", "valid_from": T.isoformat()},
        {"predicate": "residence", "value": "Beijing",
         "valid_from": (T + timedelta(days=30)).isoformat()},
    ]})
    text = text_of(call(server, "memory_stats", {}))
    assert "2 memories" in text
    assert "1 open" in text
    assert "1 closed" in text


# -- failure isolation ---------------------------------------------------


def test_unknown_tool_is_a_tool_error_not_a_protocol_error(server: McpServer):
    result = call(server, "memory_delete_everything", {})
    assert result["isError"] is True
    assert "unknown tool" in text_of(result)


def test_instrumented_failure_does_not_break_the_session(server: McpServer):
    """A tool raising anything at all must come back as an error content block."""
    def boom(_args):
        raise RuntimeError("kaboom")

    server.__dict__["_tool_stats"] = boom  # type: ignore[assignment]
    result = call(server, "memory_stats", {})
    assert result["isError"] is True
    assert "kaboom" in text_of(result)

    # The session is still usable afterwards.
    assert call(server, "memory_stats", {})["isError"] is True  # still the broken one
    assert server.handle({"jsonrpc": "2.0", "id": 9, "method": "ping"})["result"] == {}


# -- persistence ---------------------------------------------------------


def test_state_survives_a_restart(tmp_path: Path):
    store = InMemoryStore()
    first = McpServer(store=store, writer=MemoryWriter(store, RuleBasedJudge()),
                      state_path=tmp_path / "state.json")
    call(first, "memory_write", {"facts": [{"predicate": "residence", "value": "Shanghai",
                                            "valid_from": T.isoformat()}]})

    fresh_store = InMemoryStore()
    second = McpServer(store=fresh_store, writer=MemoryWriter(fresh_store, RuleBasedJudge()),
                       state_path=tmp_path / "state.json")
    second._restore()

    [memory] = fresh_store.all()
    assert memory.value == "Shanghai"
    assert memory.valid_from == T


def test_restore_rejects_a_corrupt_file_gracefully(tmp_path: Path):
    path = tmp_path / "state.json"
    path.write_text("{not json", encoding="utf-8")
    store = InMemoryStore()
    server = McpServer(store=store, writer=MemoryWriter(store, RuleBasedJudge()), state_path=path)
    with pytest.raises(json.JSONDecodeError):
        server._restore()


# -- real transport ------------------------------------------------------


def test_stdio_framing_with_a_real_subprocess():
    """Drive the actual entry point over pipes, exactly like a client would."""
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    payload = "\n".join(json.dumps(r) for r in requests) + "\n"

    environment = {
        "CHRONOMEM_STATE": str(Path(__file__).parent / "_tmp_transport_state.json"),
        "PYTHONPATH": str(Path(__file__).parent.parent / "src"),
        "PATH": "",
        "SYSTEMROOT": os_env("SYSTEMROOT"),
    }
    process = subprocess.run(
        [sys.executable, "-m", "chronomem.mcp_server"],
        input=payload,
        capture_output=True,
        text=True,
        timeout=60,
        env=environment,
    )

    assert process.returncode == 0, process.stderr
    lines = [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
    assert len(lines) == 2, "a notification must not produce a reply"
    assert [line["id"] for line in lines] == [1, 2]
    assert all(line["jsonrpc"] == "2.0" for line in lines)
    assert process.stderr == "" or "Traceback" not in process.stderr

    Path(environment["CHRONOMEM_STATE"]).unlink(missing_ok=True)


def os_env(key: str) -> str:
    import os

    return os.environ.get(key, "")


# -- environment wiring --------------------------------------------------


def test_build_from_env_without_a_key_uses_rules(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("CHRONOMEM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CHRONOMEM_DSN", raising=False)
    monkeypatch.setenv("CHRONOMEM_STATE", str(tmp_path / "state.json"))

    server = build_from_env()
    assert server.extractor is None, "no key means no extractor, not a crash at startup"
    assert isinstance(server.resolver, RuleBasedResolver)
    assert isinstance(server.writer.judge, RuleBasedJudge)
