from __future__ import annotations
import time
import asyncio
import contextlib
from pathlib import Path
from itertools import count
from collections import deque
from enum import Enum
from .orm import DBManager, ImageRecord
from .utils import load_jsonl, save_jsonl
from .config import SESSION as SESSION_CONFIG
from .constants import (
    SYSTEM_TAG_START,
    SYSTEM_TAG_END,
    USER_TAG_START,
    USER_TAG_END,
    ASSISTANT_TAG_START,
    ASSISTANT_TAG_END,
    HISTORY_TAG_START,
    HISTORY_TAG_END,
    TIPS_TAG_START,
    TIPS_TAG_END,
    IMAGE_TAG,
    EXECUTE_SCRIPT,
    EXECUTE_SCRIPT_DESC,
    READ_REFERENCE,
    READ_REFERENCE_DESC,
)

from typing import TYPE_CHECKING, cast, override, overload, Never, NotRequired, Any
from typing_extensions import TypedDict
from collections.abc import Iterable, Coroutine
from .typing import Payload, AssistantMessage, SystemMessage, FunctionToolInfo
from .typing.message import MultimodalContent, TextSegment, ImageSegment, TextUserMessage

if TYPE_CHECKING:
    from .api import OpenAIAPI
    from .embedding import SentenceTransformer

type Record = tuple[TextUserMessage, AssistantMessage, float]


class SessionComplete(BaseException):
    def __init__(self, data: str | None) -> None:
        super().__init__()
        self.data = data


class Turn:
    api: OpenAIAPI
    payload: Payload

    def __init__(self, session_id: str, usage_counter: dict, extra: dict) -> None:
        self.session_id = session_id
        self.usage_counter = usage_counter
        self.extra = extra
        self.unit_prompts: list[str] = []
        self.current_input: MultimodalContent = []
        self.scripts_enum: list[str] = []
        self.references_enum: list[str] = []
        self.cursor: int | None = None
        self.pending_content: MultimodalContent

    def create_payload(self, api: OpenAIAPI, system_prompt: str | None = None):
        if self.cursor is not None:
            raise RuntimeError("Cannot build payload when session is active")
        self.api = api
        self.payload = self.api.build_payload(system_prompt)

    def input_text(self, text: str):
        x = cast(TextSegment, {"type": "text", "text": text})
        self.current_input.append(x)
        return x

    @overload
    def input_image(self, image: str) -> ImageSegment: ...
    @overload
    def input_image(self, image: Iterable[str]) -> tuple[ImageSegment]: ...

    def input_image(self, image: str | Iterable[str]):
        if isinstance(image, str):
            x = cast(ImageSegment, {"type": "image_url", "image_url": {"url": image}})
            self.current_input.append(x)
        else:
            x = cast(tuple[ImageSegment], tuple({"type": "image_url", "image_url": {"url": img}} for img in image))
            self.current_input.extend(x)
        return x

    def activate(self):
        self.pending_content = []
        self.cursor = len(self.payload["messages"])
        current_input = self.current_input.copy()
        if self.unit_prompts:
            unit_prompt = f"{SYSTEM_TAG_START}{"\n".join(x for x in self.unit_prompts if x)}{SYSTEM_TAG_END}\n"
            current_input.insert(0, {"type": "text", "text": unit_prompt})
        self.payload["messages"].append({"role": "user", "content": current_input})

    def complete_session(self, message: str | None = None) -> Never:
        self.deactivate()
        raise SessionComplete(message)

    def deactivate(self):
        # 按注入顺序删除
        if self.unit_prompts:
            self.unit_prompts.clear()
        self.current_input = []
        self.api = None  # type: ignore
        self.payload = None  # type: ignore
        self.pending_content = None  # type: ignore
        del self.api
        del self.payload
        del self.pending_content
        self.cursor = None
        self.scripts_enum.clear()
        self.references_enum.clear()

    def create_turn(self):
        """创建一个子会话"""
        return Turn(self.session_id, self.usage_counter, self.extra)

    def call_api(self, /, **kwargs):
        return self.api.call_api(self.payload, self.usage_counter, **kwargs)

    @property
    def system_message(self) -> SystemMessage | None:
        message = self.payload["messages"][0]
        if message["role"] == "system":
            return message

    def extend_tools(self, extends: Iterable[FunctionToolInfo]):
        payload = self.payload
        if "tools" not in payload:
            payload["tools"] = []
            payload["tools"].extend(extends)
        else:
            used = {tool["function"]["name"] for tool in payload["tools"]}
            payload["tools"].extend(x for x in extends if x["function"]["name"] not in used)

    def upsert_tool(self, info: FunctionToolInfo):
        payload = self.payload
        if "tools" not in payload:
            payload["tools"] = [info]
            return
        name = info["function"]["name"]
        tool = next((x for x in payload["tools"] if x["function"]["name"] == name), None)
        if tool:
            tool.update(info)
        else:
            payload["tools"].append(info)

    def extend_scripts(self, scripts: Iterable[str]):
        existing = set(self.scripts_enum)
        self.scripts_enum.extend(path for path in scripts if path not in existing)
        self.upsert_tool(
            {
                "type": "function",
                "function": {
                    "name": EXECUTE_SCRIPT,
                    "description": EXECUTE_SCRIPT_DESC,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "interpreter": {"type": "string"},
                            "path": {"type": "string", "enum": self.scripts_enum},
                            "args": {"type": "array", "items": {"type": "string"}},
                            "timeout": {"type": "number"},
                        },
                        "required": ["path"],
                    },
                },
            }
        )

    def extend_references(self, references: Iterable[str]):
        existing = set(self.references_enum)
        self.references_enum.extend(path for path in references if path not in existing)
        self.upsert_tool(
            {
                "type": "function",
                "function": {
                    "name": READ_REFERENCE,
                    "description": READ_REFERENCE_DESC,
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string", "enum": self.references_enum}},
                        "required": ["path"],
                    },
                },
            }
        )


class InputTag(Enum):
    SYSTEM = 0
    USER = 1
    ASSISTANT = 2
    HISTORY = 3
    TIPS = 4


def iter_recoder(recorder: Iterable[Record]):
    for a, b, _ in recorder:
        yield a.copy()
        yield b.copy()


def format_message(tag: InputTag | str, content: str):
    match tag:
        case InputTag.SYSTEM:
            raise ValueError("System tag is not allowed")
        case InputTag.USER:
            raise ValueError("User tag is not allowed")
        case InputTag.ASSISTANT:
            return f"{ASSISTANT_TAG_START}{content}{ASSISTANT_TAG_END}"
        case InputTag.HISTORY:
            return f"{HISTORY_TAG_START}{content}{HISTORY_TAG_END}"
        case InputTag.TIPS:
            return f"{TIPS_TAG_START}{content}{TIPS_TAG_END}"
        case str() as tag:
            return f"{USER_TAG_START.format(tag)}{content}{USER_TAG_END}"
        case _:
            # raise ValueError("Invalid tag")
            return ""


type MessageHistory = tuple[str | InputTag, str, float]


class Session(Turn):
    def __init__(
        self,
        session_id: str,
        session_dir: Path,
        sentence_model: SentenceTransformer,
        db: DBManager,
        router_size: int = SESSION_CONFIG.router_size,
        memory_size: int = SESSION_CONFIG.memory_size,
        memory_timeout: int = SESSION_CONFIG.memory_timeout,
        silence_size: int = SESSION_CONFIG.silence_size,
        silence_timeout: int = SESSION_CONFIG.silence_timeout,
        decoupler_alpha: float = SESSION_CONFIG.decoupler_alpha,
    ) -> None:
        self.extra: SessionExtra
        super().__init__(session_id, {}, {})
        self.session_dir = session_dir
        self.recorder_file = session_dir / "recorder.jsonl"
        self.history_dir = session_dir / "histories"
        # 主题分离
        from .embedding import TopicDecoupler

        self.decoupler = TopicDecoupler(sentence_model, decoupler_alpha)
        self.decouple_length = SESSION_CONFIG.decouple_length

        # 标准记录
        self.db = db
        if recorder := load_jsonl(self.recorder_file):
            self.recorder = cast(list[Record], recorder)
            self.decouple_count = sum(len(m["content"]) for m in iter_recoder(self.recorder))
        else:
            self.recorder_file.unlink(missing_ok=True)
            self.recorder = cast(list[Record], [])
            self.decouple_count = 0
        self.router_recorder: deque[Record] = deque(maxlen=router_size)
        self.memory_size = memory_size
        self.memory_timeout = memory_timeout
        self.message_history: deque[MessageHistory] = deque(maxlen=silence_size)
        self.silence_timeout = silence_timeout
        # 状态
        self.db_tasks: list[asyncio.Task] = []
        self.last_active_time = 0.0
        self.execute_lock = asyncio.Lock()
        self.aside_lock = asyncio.Lock()
        self.idle_event = asyncio.Event()
        self.idle_event.set()
        self.wakeup_context: WakeupContext | None = None
        self.current_output: str | None
        self.after_history: list[MessageHistory] = []

    async def init(self):
        async def opt():
            return await ImageRecord.filter(session_id=self.session_id).order_by("-image_id").first()

        if record := await self.db.run(opt):
            self.image_id = count(record.image_id + 1)
        else:
            self.image_id = count()

    def extend_messages(self):
        self.payload["messages"].extend(iter_recoder(self.recorder))

    @property
    def snapshot(self) -> Turn:
        if self.cursor is None:
            raise ValueError("Cannot snapshot an incomplete turn")
        turn = self.create_turn()
        turn.usage_counter = {}
        turn.api = self.api
        turn.payload = self.payload
        turn.scripts_enum.extend(self.scripts_enum)
        turn.references_enum.extend(self.references_enum)
        return turn

    def resume(self, snapshot: Turn):
        if self.cursor is not None:
            raise ValueError("Cannot resume an active session")
        self.usage_counter.clear()
        self.usage_counter.update(snapshot.usage_counter)
        self.api = snapshot.api
        self.payload = snapshot.payload
        self.scripts_enum.extend(snapshot.scripts_enum)
        self.references_enum.extend(snapshot.references_enum)

    @override
    def activate(self):
        self.idle_event.clear()
        super().activate()

    @override
    def deactivate(self):
        self.idle_event.set()
        super().deactivate()

    @property
    def messages(self):
        return tuple(iter_recoder(self.recorder))

    def record_history(
        self,
        tag: str | InputTag,
        content: str,
        timestamp: float,
        images: Iterable[str] | None = None,
        downloaded: bool = False,
    ):
        memory_cutoff = timestamp - self.memory_timeout

        async def opt_delete():
            return await ImageRecord.filter(session_id=self.session_id, timestamp__lte=memory_cutoff).delete()

        self.db_tasks.append(asyncio.create_task(self.db.run(opt_delete)))

        silence_cutoff = timestamp - self.silence_timeout
        while self.message_history and (self.message_history[0][2] <= silence_cutoff):
            self.message_history.popleft()
        if images:
            image_records = list[ImageRecord]()
            contents = [content, "\n"]
            for image in images:
                image_id = next(self.image_id)
                image_records.append(
                    ImageRecord(
                        session_id=self.session_id,
                        image_id=image_id,
                        url=image,
                        timestamp=timestamp,
                        downloaded=downloaded,
                    )
                )
                contents.append(" " + IMAGE_TAG.format(image_id=image_id))
            content = "".join(contents)

            async def opt_insert():
                await ImageRecord.bulk_create(image_records, batch_size=10)

            self.db_tasks.append(asyncio.create_task(self.db.run(opt_insert)))

        self.message_history.append((tag, content, timestamp))
        if self.after_history:
            self.message_history.extend(self.after_history)
            self.after_history.clear()

    def should_summarize(self, message: str, timestamp: float):
        if not self.recorder:
            return False
        if self.wakeup_context is not None:
            return False
        if len(self.recorder) > self.memory_size:
            return True
        timeout = timestamp - self.memory_timeout
        if self.recorder[0][2] < timeout:
            return True
        if self.decouple_count < self.decouple_length:
            return False
        return self.decoupler.step(message)

    def compact_history(self, content: str):
        self.recorder.clear()

        async def opt_delete():
            return await ImageRecord.filter(session_id=self.session_id).delete()

        self.db_tasks.append(asyncio.create_task(self.db.run(opt_delete)))
        self.image_id = count()
        self.router_recorder.clear()
        self.decouple_count = 0
        self.recorder_file.unlink(missing_ok=True)
        if self.message_history:
            timestamp = self.message_history[0][2]
        else:
            timestamp = time.time()
        self.message_history.appendleft((InputTag.HISTORY, content, timestamp))
        return timestamp

    @property
    def history_content(self):
        return "\n".join(format_message(tag, content) for tag, content, _ in self.message_history)

    def record_turn(self, turn_input: MultimodalContent, turn_output: str):
        timestamp = self.last_active_time
        contents: list[str] = []
        image_records = list[ImageRecord]()
        for seg in turn_input:
            match seg["type"]:
                case "text":
                    contents.append(seg["text"])
                case "image_url":
                    url = seg["image_url"]["url"]
                    image_id = next(self.image_id)
                    contents.append(" " + IMAGE_TAG.format(image_id=image_id))
                    image_records.append(
                        ImageRecord(
                            session_id=self.session_id,
                            image_id=image_id,
                            url=url,
                            timestamp=timestamp,
                            downloaded=True,
                        )
                    )
        if image_records:

            async def opt_insert():
                await ImageRecord.bulk_create(image_records, batch_size=10)

            self.db_tasks.append(asyncio.create_task(self.db.run(opt_insert)))

        if self.after_history:
            contents.append("\n")
            contents.append("\n".join(format_message(tag, content) for tag, content, _ in self.after_history))
            self.after_history.clear()
        record: Record = ({"role": "user", "content": "".join(contents)}, {"role": "assistant", "content": turn_output}, timestamp)
        self.router_recorder.append(record)
        self.recorder.append(record)
        self.decouple_count += len(record[0]["content"]) + len(record[1]["content"])
        self.message_history.clear()
        save_jsonl(self.recorder_file, record)

    def cleanup(self):
        with contextlib.suppress(Exception):
            if self.wakeup_context:
                for task in self.wakeup_context.tasks:
                    task.cancel()
            self.recorder_file.unlink(missing_ok=True)
        return self.extra.get("cleanup")


class WakeupContext:
    def __init__(self, turn: Turn) -> None:
        self.turn = turn
        self.tasks: list[asyncio.Task[str | None]] = []


class SessionExtra(TypedDict, extra_items=Any):
    cleanup: NotRequired[list[Coroutine]]
