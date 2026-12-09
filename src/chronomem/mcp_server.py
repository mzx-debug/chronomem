"""MCP server: the memory layer as tools an agent can call.

Transport is newline-delimited JSON-RPC 2.0 over stdio — the MCP stdio binding,
implemented here without an SDK. The project already keeps its only model
dependency at arm's length (``llm.py`` speaks ``/chat/completions`` with the
standard library), and pulling starlette and uvicorn in for a single-process
stdio server would be a strange exception to that.

Two rules the transport must respect:

* stdout carries protocol messages and nothing else — one JSON object per line.
  Diagnostics go to stderr, or the client's parser breaks.
* A notification (a request without ``id``) gets no reply. Sending one is a
  protocol violation that some clients treat as fatal.

Tools expose the *store*, not the internals: write, recall, timeline, stats.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence
from uuid import uuid4

from .conflict import InsertMemory, ResolutionPlan
from .context import AssembledContext, assemble
from .extract import LLMExtractor, Message
from .judge import LLMJudge, RuleBasedJudge
from .llm import OpenAICompatibleChat
from .models import CandidateFact, Memory, MemoryStatus, SourceRef, utcnow
from .retrieval import current, timeline
from .store import InMemoryStore, MemoryStore
from .temporal import LLMResolver, ReferenceResolver, RuleBasedResolver
from .writer import MemoryWriter

__all__ = ["McpServer", "build_from_env", "main", "TOOLS"]

SERVER_NAME = "chronomem"
SERVER_VERSION = "0.1.0"
PROTOCOL_VERSION = "2024-11-05"

_FACT_SCHEMA = {
    "type": "object",
    "properties": {
        "predicate": {"type": "string", "description": "Attribute, e.g. 'residence'."},
        "value": {"type": "string"},
        "subject": {"type": "string", "default": "user"},
        "valid_from": {
            "type": "string",
            "description": "ISO-8601 instant the fact became true; defaults to 'at'.",
        },
        "valid_to": {
            "type": "string",
            "description": "ISO-8601 instant it stopped being true. Omit if still true.",
        },
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["predicate", "value"],
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "memory_write",
        "description": (
            "Record what the user said or what you already know about them. Accepts a raw "
            "utterance (extracted by the configured model) or explicit facts. Existing "
            "conflicting facts in the same attribute are closed automatically."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Utterance to extract facts from."},
                "facts": {"type": "array", "items": _FACT_SCHEMA},
                "session_id": {"type": "string"},
                "at": {
                    "type": "string",
                    "description": "ISO-8601 instant the utterance was spoken; default now.",
                },
            },
            "anyOf": [{"required": ["text"]}, {"required": ["facts"]}],
        },
    },
    {
        "name": "memory_recall",
        "description": (
            "Assemble the facts that were true at the instant the question is about, within a "
            "token budget. Returns text ready to paste into a prompt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "at": {
                    "type": "string",
                    "description": "Override the resolved instant, ISO-8601.",
                },
                "budget": {"type": "integer", "minimum": 20},
                "include_history": {"type": "boolean"},
            },
            "required": ["question"],
        },
    },
    {
        "name": "memory_timeline",
        "description": "Full audit history for one attribute: every value with its interval.",
        "inputSchema": {
            "type": "object",
            "properties": {"slot": {"type": "string", "description": "e.g. 'user::residence'"}},
            "required": ["slot"],
        },
    },
    {
        "name": "memory_stats",
        "description": "What is stored: attributes, row counts, open vs closed intervals.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class ToolError(Exception):
    """A tool failed for a reason the caller can act on."""


def _instant(value: str | None, *, default: datetime | None = None) -> datetime | None:
    if not value:
        return default
    text = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ToolError(f"not an ISO-8601 instant: {value!r}") from exc
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _fmt(memory: Memory) -> str:
    start = memory.valid_from.date().isoformat()
    end = memory.valid_to.date().isoformat() if memory.valid_to else "open"
    mark = "" if memory.valid_to is None else " (closed)"
    return f"{memory.slot} = {memory.value!r}  [{start} .. {end}]{mark}"


@dataclass
class McpServer:
    store: MemoryStore
    writer: MemoryWriter
    extractor: LLMExtractor | None = None
    resolver: ReferenceResolver = field(default_factory=RuleBasedResolver)
    state_path: Path | None = None
    default_budget: int = 400
    turns: int = 0

    # -- protocol -------------------------------------------------------

    def handle(self, request: Any) -> Any:
        """One JSON-RPC message in, one out. ``None`` means "do not reply"."""
        if isinstance(request, list):
            responses = [r for r in (self.handle(item) for item in request) if r is not None]
            return responses or None
        if not isinstance(request, dict):
            return _error(None, -32600, "Invalid Request")

        method = request.get("method")
        request_id = request.get("id")
        params = request.get("params") or {}

        if not isinstance(method, str):
            return _error(request_id, -32600, "Invalid Request: missing method")

        if method == "initialize":
            return _ok(request_id, self._initialize(params))
        if method == "notifications/initialized" or method.startswith("notifications/"):
            return None
        if method == "ping":
            return _ok(request_id, {})
        if method == "tools/list":
            return _ok(request_id, {"tools": TOOLS})
        if method == "tools/call":
            return self._call_tool(request_id, params)

        return _error(request_id, -32601, f"Method not found: {method}")

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        requested = params.get("protocolVersion") if isinstance(params, dict) else None
        return {
            # Echo the client's version when we speak it; otherwise advertise ours.
            "protocolVersion": requested if requested in _SUPPORTED else PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": (
                "Temporal memory. Use memory_write to record facts, memory_recall before "
                "answering questions about the user's past, and memory_timeline to audit."
            ),
        }

    def _call_tool(self, request_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(params, dict):
            return _error(request_id, -32602, "Invalid params")
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            return _error(request_id, -32602, "Invalid params: arguments must be an object")

        handler = {
            "memory_write": self._tool_write,
            "memory_recall": self._tool_recall,
            "memory_timeline": self._tool_timeline,
            "memory_stats": self._tool_stats,
        }.get(name)
        if handler is None:
            return _ok(request_id, _content(f"unknown tool: {name}", is_error=True))

        try:
            text = handler(arguments)
        except ToolError as exc:
            return _ok(request_id, _content(str(exc), is_error=True))
        except Exception as exc:  # a broken tool must not kill the session
            print(f"chronomem-mcp: tool {name} failed: {exc!r}", file=sys.stderr)
            return _ok(request_id, _content(f"{name} failed: {exc}", is_error=True))
        return _ok(request_id, _content(text))

    # -- tools -----------------------------------------------------------

    def _tool_write(self, args: dict[str, Any]) -> str:
        session_id = str(args.get("session_id") or "mcp")
        at = _instant(args.get("at"), default=utcnow())
        assert at is not None

        lines: list[str] = []
        for candidate in self._candidates_from(args, session_id=session_id, at=at):
            result = self.writer.write(candidate)
            head = (
                f"{candidate.slot} = {candidate.value!r} "
                f"(insert={result.inserted}, supersede={result.superseded})"
            )
            lines.append(head)
            lines.extend(f"  note: {note}" for note in result.notes)

        if not lines:
            return "nothing to record"
        self._persist()
        return "\n".join(lines)

    def _candidates_from(
        self, args: dict[str, Any], *, session_id: str, at: datetime
    ) -> Iterable[CandidateFact]:
        facts = args.get("facts")
        if facts:
            for raw in facts:
                if not isinstance(raw, dict):
                    raise ToolError("each fact must be an object")
                try:
                    yield CandidateFact(
                        subject=str(raw.get("subject") or "user"),
                        predicate=str(raw["predicate"]),
                        value=str(raw["value"]),
                        valid_from=_instant(raw.get("valid_from"), default=at) or at,
                        valid_to=_instant(raw.get("valid_to")),
                        confidence=float(raw.get("confidence", 0.9)),
                        source=SourceRef(session_id=session_id, turn_id=f"w{uuid4().hex[:8]}"),
                    )
                except KeyError as exc:
                    raise ToolError(f"fact is missing {exc.args[0]!r}") from exc
                except (TypeError, ValueError) as exc:
                    raise ToolError(f"invalid fact: {exc}") from exc
            return

        text = args.get("text")
        if not text:
            raise ToolError("provide either 'text' or 'facts'")
        if self.extractor is None:
            raise ToolError(
                "no extraction model configured; set CHRONOMEM_API_KEY or pass 'facts'"
            )

        self.turns += 1
        yield from self.extractor.extract(
            session_id=session_id,
            turn_id=f"t{self.turns}",
            messages=[Message(role="user", content=str(text))],
            observed_at=at,
        )

    def _tool_recall(self, args: dict[str, Any]) -> str:
        question = args.get("question")
        if not question:
            raise ToolError("'question' is required")

        memories = self.store.all()
        if args.get("at"):
            at = _instant(args.get("at"))
            assert at is not None
            basis = "explicit"
        else:
            reference = self.resolver.resolve(question, now=utcnow(), anchors=memories)
            at, basis = reference.at, f"{reference.basis}, {reference.confidence:.2f}"

        # The header goes through assemble so it is counted against the budget;
        # concatenating it afterwards would make every reply exceed the limit by
        # a fixed amount.
        header = f"[resolved instant: {at.date().isoformat()} ({basis})]"
        context: AssembledContext = assemble(
            str(question),
            memories,
            at=at,
            budget=int(args.get("budget") or self.default_budget),
            include_history=bool(args.get("include_history", False)),
            header=header,
        )
        return context.text

    def _tool_timeline(self, args: dict[str, Any]) -> str:
        slot = args.get("slot")
        if not slot:
            slots = sorted({m.slot for m in self.store.all()})
            if not slots:
                return "no memories stored"
            return "known slots:\n" + "\n".join(f"- {s}" for s in slots)

        rows = timeline(self.store.all(), str(slot))
        if not rows:
            return f"no memories for slot {slot!r}"
        return "\n".join(_fmt(row) for row in rows)

    def _tool_stats(self, _args: dict[str, Any]) -> str:
        rows = self.store.all()
        if not rows:
            return "no memories stored"

        slots: dict[str, int] = {}
        for memory in rows:
            slots[memory.slot] = slots.get(memory.slot, 0) + 1
        open_rows = sum(1 for m in rows if m.valid_to is None)
        live = current(rows)

        lines = [
            f"{len(rows)} memories across {len(slots)} attributes "
            f"({open_rows} open, {len(rows) - open_rows} closed)",
            f"{len(live)} true right now",
            "",
            "attributes:",
        ]
        lines.extend(f"- {slot}: {count}" for slot, count in sorted(slots.items()))
        return "\n".join(lines)

    # -- persistence -----------------------------------------------------

    def _persist(self) -> None:
        if self.state_path is None or not isinstance(self.store, InMemoryStore):
            return
        payload = [m.model_dump(mode="json") for m in self.store.all()]
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        temporary.replace(self.state_path)

    def _restore(self) -> None:
        if self.state_path is None or not self.state_path.exists():
            return
        if not isinstance(self.store, InMemoryStore):
            return
        for raw in json.loads(self.state_path.read_text(encoding="utf-8")):
            memory = Memory.model_validate(raw)
            self.store.apply(ResolutionPlan(actions=[InsertMemory(memory=memory)]))

    # -- transport -------------------------------------------------------

    def run(self, stdin=None, stdout=None) -> int:
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        self._restore()
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError as exc:
                _emit(stdout, _error(None, -32700, f"Parse error: {exc}"))
                continue
            response = self.handle(request)
            if response is not None:
                _emit(stdout, response)
        return 0


_SUPPORTED = {"2024-11-05", "2025-06-18"}
_UNSET = object()


def _content(text: str, *, is_error: bool = False) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def _ok(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _emit(stdout, message: dict[str, Any]) -> None:
    stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
    stdout.flush()


def build_from_env() -> McpServer:
    """Wire a server from environment variables — how the host app starts it."""
    dsn = os.getenv("CHRONOMEM_DSN")
    if dsn:
        from .pg_store import PgStore

        store: MemoryStore = PgStore(dsn)
    else:
        store = InMemoryStore()

    state = os.getenv("CHRONOMEM_STATE")
    state_path = Path(state).expanduser() if state else Path.home() / ".chronomem" / "memory.json"

    key = os.getenv("CHRONOMEM_API_KEY") or os.getenv("OPENAI_API_KEY")
    chat = None
    if key:
        chat = OpenAICompatibleChat(
            os.getenv("CHRONOMEM_MODEL", "deepseek-chat"),
            base_url=os.getenv("CHRONOMEM_BASE_URL", "https://api.deepseek.com/v1"),
            api_key=key,
        )

    extractor = LLMExtractor(chat, strict=False) if chat is not None else None
    judge = LLMJudge(chat) if chat is not None else RuleBasedJudge()
    resolver: ReferenceResolver = (
        LLMResolver(chat, fallback=RuleBasedResolver()) if chat is not None else RuleBasedResolver()
    )

    return McpServer(
        store=store,
        writer=MemoryWriter(store, judge),
        extractor=extractor,
        resolver=resolver,
        state_path=None if dsn else state_path,
        default_budget=int(os.getenv("CHRONOMEM_BUDGET", "400")),
    )


def main(argv: Sequence[str] | None = None) -> int:
    server = build_from_env()
    try:
        return server.run()
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        return 130


if __name__ == "__main__":
    sys.exit(main())
