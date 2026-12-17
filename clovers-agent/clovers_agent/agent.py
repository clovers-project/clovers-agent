import sys
import traceback
import contextlib
import time
import json
import inspect
import asyncio
import secrets
import httpx2 as httpx
import frontmatter
from pathlib import Path
from datetime import datetime
from collections import deque
from clovers.core import ModuleLoader
from clovers.logger import logger
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from .api import OpenAIAPI, HybridOpenAIAPI
from .core import cast_invoker, AgentTools, AgentSkills, Event, AgentTask
from .orm import DBManager, ImageRecord
from .session import iter_recoder, Turn, Session, InputTag, SessionComplete, WakeupContext
from .utils import deep_add, read_file, load_json, save_json, decode_bytes
from .config import HybridOpenAIConfig, CONFIG, PROMPTS
from .constants import (
    USER_TAG_START,
    USER_TAG_END,
    QUOTE_TAG_START,
    QUOTE_TAG_END,
    TOOLCALL_PROMPT,
    ON_CHAT,
    ON_CHAT_DESC,
    LOAD_TOOLS,
    LOAD_TOOLS_DESC,
    BUILTIN_CATEGORY,
    INTRINSIC_CATEGORY,
    ROUTER_INTRO,
    READ_IMAGE_BY_ID_INFO,
    INJECT_PROMPT_INFO,
    COMPACT_CONTEXT,
    COMPACT_CONTEXT_INFO,
    EXECUTE_SCRIPT,
    EXECUTE_SCRIPT_DEFAULT_TIMEOUT,
    EXECUTE_SCRIPT_MAX_TIMEOUT,
    EXECUTE_SCRIPT_MAX_TAIL_LEN,
    READ_REFERENCE,
    WAKEUP_TIP,
)

from typing import cast, override, TypedDict, Literal
from .typing import ToolMessage, ToolCallInfo, AssistantMessage
from .typing.json_schema import BaseJSONSchemaType


def assistant_content(message: AssistantMessage):
    content = message.get("content")
    if content:
        return content.strip()
    return ""


async def extract_quote(event: Event):
    call = event.call("flat_context")
    if not call:
        return
    try:
        flat_context = await call
    except Exception:
        return
    if not flat_context:
        return
    qoute_content = list[str | Literal[0]]()
    qoute_images = list[str]()
    for unit in flat_context:
        if unit["text"]:
            qoute_content.append(f'{unit["nickname"]}: {unit["text"]}')
        if unit["images"]:
            for image in unit["images"]:
                qoute_content.append(0)
                qoute_images.append(image)
    return qoute_content, qoute_images


def time_context(current_timestamp: float, last_timestamp: float):
    yield f"Current time: {datetime.fromtimestamp(current_timestamp).strftime("%b %d, %Y (%a) %I:%M %p")}"
    if last_timestamp > 0:
        yield f"Previous assistant reply time: {datetime.fromtimestamp(last_timestamp).strftime('%b %d, %Y (%a) %I:%M %p')}"


class ToolCallError(TypedDict):
    name: str
    args: dict
    traceback: list[str]


class CloversAgent(AgentSkills, ModuleLoader[AgentTools]):
    """OpenAI API"""

    @override
    def _load(self, package: str):
        tools = super()._load(package)
        if tools is None:
            return
        try:
            self.merge(tools)
        except Exception as e:
            logger.error('[%s][LOAD TOOLS] "%s" load failed: %s', self.name, package, e)
            return
        logger.info('[%s][LOAD TOOLS] "%s" loaded', self.name, package)

    def __init__(self, name: str, async_client: httpx.AsyncClient, scheduler: AsyncIOScheduler) -> None:
        """初始化 Agent。

        注册内置工具，初始化 API、会话和用量统计，并安排每日维护任务。

        Args:
            name (str): Agent 名称。
            async_client (httpx.AsyncClient): httpx 异步 HTTP 客户端。
            scheduler (AsyncIOScheduler): 异步任务调度器。
        """
        AgentSkills.__init__(self, CONFIG.skill_dirs)
        ModuleLoader.__init__(self, ["TOOLS"], AgentTools)
        self.name = name
        self.async_client = async_client
        # 核心
        self._api = self.create_api(CONFIG.api)
        self._apis = {name: self.create_api(api_config) for name, api_config in CONFIG.apis.items()}
        self.scheduler = scheduler
        # 文件
        path = Path(CONFIG.path)
        self.usage_dir = path / "usages"
        self.session_dir = path / "sessions"
        self.prompts_dir = path / "prompts"
        self.db = DBManager(self.session_dir / "db.sqlite3")
        # 状态
        self.today = datetime.now().strftime("%Y-%m-%d")
        self.sessions: dict[str, Session] = {}
        self.usage_counter = load_json(self.usage_file) or {}
        self.tool_failures: deque[ToolCallError] = deque(maxlen=5)
        self.extra = {}
        # 聊天配置
        self.max_call_depth = CONFIG.max_call_depth
        self.chime_in_cooldown = CONFIG.chime_in_cooldown
        self.followup_cooldown = CONFIG.followup_cooldown
        # 技能初始化
        self._category_schema: BaseJSONSchemaType = {"type": "string"}
        self.register(ON_CHAT, ON_CHAT_DESC)(on_chat)
        self.register(LOAD_TOOLS, LOAD_TOOLS_DESC, {"category": self._category_schema}, INTRINSIC_CATEGORY)(load_tools)
        self.tool_invoker[EXECUTE_SCRIPT] = execute_script
        self.tool_invoker[READ_REFERENCE] = read_reference
        self.category_decorator(READ_IMAGE_BY_ID_INFO, INTRINSIC_CATEGORY)(read_image_by_id)
        self.category_decorator(INJECT_PROMPT_INFO, BUILTIN_CATEGORY)(inject_prompt)
        self.category_decorator(COMPACT_CONTEXT_INFO, BUILTIN_CATEGORY)(compact_context)
        self.scheduler.add_job(self._daily_task, trigger="cron", hour=2, misfire_grace_time=3600)
        # 任务
        self._startup_tasks: set[asyncio.Task] = set()
        self.daily_tasks: list[AgentTask] = []

    def reload_prompts(self):
        """重新加载提示词"""
        # Prompts
        self.base_input_prompt = read_file(self.prompts_dir / "BASE_INPUT.md") or PROMPTS.base_input_prompt
        self.base_output_prompt = read_file(self.prompts_dir / "BASE_OUTPUT.md") or PROMPTS.base_output_prompt
        self.base_prompt = self.base_input_prompt + "\n" + self.base_output_prompt
        style_prompt = read_file(self.prompts_dir / "STYLE.md") or PROMPTS.style_prompt
        self.style_prompt = "\n".join(x for x in (style_prompt, self.base_prompt) if x)
        chat_prompt = read_file(self.prompts_dir / "CHAT.md") or PROMPTS.chat_prompt
        self.chat_prompt = "\n".join(x for x in (style_prompt, self.base_prompt, chat_prompt) if x)
        self.router_prompt = read_file(self.prompts_dir / "ROUTER.md") or PROMPTS.router_prompt
        self.aside_prompt = read_file(self.prompts_dir / "ASIDE.md") or PROMPTS.aside_prompt
        self.chime_in_decision_prompt = read_file(self.prompts_dir / "CHIME_IN_DECISION.md") or PROMPTS.chime_in_decision_prompt
        self.followup_decision_prompt = read_file(self.prompts_dir / "FOLLOWUP_DECISION.md") or PROMPTS.followup_decision_prompt

    async def startup(self):
        """执行 Agent 的启动初始化。"""
        await self.db.open()
        from .embedding import SentenceTransformer

        self.sentence_model = SentenceTransformer(CONFIG.sentence_model, cache_folder=CONFIG.sentence_model_cache)
        self.reload_prompts()
        self.load_from_list(CONFIG.plugins)
        self.load_from_dirs(CONFIG.plugin_dirs)
        self.reload_skills()
        self.sync_menu()
        self.validate_manifest()
        for func in self.startup_tasks:
            with contextlib.suppress(Exception):
                coro = func(self)
                if not inspect.iscoroutine(coro):
                    continue
                task = asyncio.create_task(coro)
                self._startup_tasks.add(task)
                task.add_done_callback(self._startup_tasks.discard)

    async def shutdown(self):
        """执行 Agent 的关闭清理。"""
        await self.db.close()
        for task in self._startup_tasks:
            task.cancel()
        shutdown_tasks = [*self._startup_tasks]
        with contextlib.suppress(Exception):
            shutdown_tasks.extend(asyncio.create_task(coro) for func in self.shutdown_tasks if inspect.iscoroutine((coro := func(self))))
            if not shutdown_tasks:
                return
            await asyncio.wait_for(asyncio.gather(*shutdown_tasks, return_exceptions=True), timeout=30)

    def sync_menu(self):
        """同步工具分类菜单。

        根据已注册的工具分类更新分类参数的 JSON Schema，
        包括分类描述和可选值列表。
        """
        self._category_schema["description"] = "\n".join(f"{category}: {desc}" for category, desc in self.category_descriptions.items())
        self._category_schema["enum"] = list(self.category_descriptions)

    def send(self, text: str, event: Event):
        """异步发送文本消息。

        创建异步任务，通过当前事件发送指定文本。

        Args:
            text (str): 待发送的文本。
            event (Event): 当前事件。
        """
        asyncio.create_task(event.send("text", text))

    @property
    def usage_file(self):
        """获取当前日期对应的用量统计文件路径。

        Returns:
            Path: 当前日期的用量统计文件路径。
        """
        return self.usage_dir / f"{self.today}.json"

    def update_usage(self, session: Session):
        """合并并持久化 Token 用量统计。

        将传入的用量计数器累加到 Agent 的总计数器中，
        记录本次用量，并将更新后的统计数据写入文件。
        处理完成后清空传入的计数器。

        Args:
            usage_counter (dict): 待合并的用量统计。
        """
        usage_counter = session.usage_counter
        if not usage_counter:
            return
        deep_add(self.usage_counter, usage_counter)
        usage = {k: v.get("total_tokens") for k, v in usage_counter.items()}
        usage_counter.clear()
        logger.info("[%s][%s][USAGE] %s", self.name, session.session_id, usage)
        save_json(self.usage_file, self.usage_counter)

    def create_api(self, config: HybridOpenAIConfig):
        """根据配置创建 API 客户端。

        Args:
            config (HybridOpenAIConfig): API 配置。

        Returns:
            HybridOpenAIAPI | OpenAIAPI: 创建的 API 客户端。
        """
        if config.vision:
            return HybridOpenAIAPI(self.async_client, config)
        else:
            return OpenAIAPI(self.async_client, config)

    def api(self, key: str):
        """获取指定名称的 API 客户端。

        如果指定名称未配置，则返回默认 API 客户端。

        Args:
            key (str): API 配置名称。

        Returns:
            API 客户端: 对应的 API 客户端，或默认客户端。
        """
        return self._apis.get(key, self._api)

    @staticmethod
    def session_id(event: Event) -> str:
        """根据事件生成会话标识。

        群聊事件使用群组 ID，私聊事件使用用户 ID 构建标识。

        Args:
            event (Event): 当前事件。

        Returns:
            str: 会话标识。
        """
        return event.group_id or f"private-{event.user_id}"

    def current_session(self, session_id: str):
        """获取指定会话，不存在时创建新会话。

        新会话使用对应的会话目录和句向量模型进行初始化。

        Args:
            session_id (str): 会话标识。

        Returns:
            Session: 已存在或新创建的会话。
        """
        if session_id in self.sessions:
            session = self.sessions[session_id]
        else:
            session = self.sessions[session_id] = Session(
                session_id,
                self.session_dir / session_id,
                self.sentence_model,
                self.db,
            )
            session.db_tasks.append(asyncio.create_task(session.init()))
        return session

    async def invoke_tool(self, call_info: ToolCallInfo, turn: Turn, event: Event) -> ToolMessage:
        """执行模型发起的工具调用。

        解析工具参数并调用对应的处理函数，将执行结果转换为工具消息。
        参数无效或工具执行失败时返回错误消息，并记录执行异常。

        Args:
            call_info (ToolCallInfo): 模型返回的工具调用信息。
            turn (Turn): 当前轮次。
            event (Event): 当前事件。

        Returns:
            ToolMessage: 工具执行结果
        """
        name = call_info["function"]["name"]
        tc_id = call_info["id"]
        raw_args = call_info["function"]["arguments"]
        logger.info("[%s][%s][CALL][%s]", self.name, turn.session_id, name)
        logger.debug("[%s][%s][CALL][%s][IN] %s", self.name, turn.session_id, name, raw_args)
        if name not in self.tool_invoker:
            return {"role": "tool", "tool_call_id": tc_id, "content": f"`{name}`: not found"}
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError as e:
            return {"role": "tool", "tool_call_id": tc_id, "content": f"`{name}`: bad JSON args: {e}"}
        try:
            invoker = self.tool_invoker[name](self, turn, event, **args)
        except TypeError as e:
            return {"role": "tool", "tool_call_id": tc_id, "content": f"`{name}`: invalid args: {e}"}
        try:
            content = await invoker
            logger.debug("[%s][%s][CALL][%s][OUT] %s", self.name, turn.session_id, name, content)
        except Exception as e:
            logger.exception("[%s][%s][CALL FAILED][%s][%s]", self.name, turn.session_id, name, tc_id)
            self.tool_failures.append({"name": name, "args": args, "traceback": traceback.format_exception(e)})
            return {"role": "tool", "tool_call_id": tc_id, "content": f"`{name}` failed"}
        if not isinstance(content, str):
            return {"role": "tool", "tool_call_id": tc_id, "content": f"`{name}` returned bad result"}
        return {"role": "tool", "tool_call_id": tc_id, "content": content}

    async def iter_replies(self, turn: Turn, event: Event):
        """迭代执行模型回复和工具调用链。

        循环请求模型并执行返回的工具调用，逐步产出模型的文本回复。
        模型返回最终回复时结束迭代。调用链异常时记录日志、
        保存请求载荷以供排查，并停用当前轮次。

        Args:
            turn (Turn): 当前调用链执行轮次。
            event (Event): 当前触发事件。

        Yields:
            str: 模型返回的文本内容。
        """
        try:
            turn.activate()
            for _ in range(self.max_call_depth):
                message = await turn.call_api()
                turn.payload["messages"].append(message)
                content = assistant_content(message)
                if tool_calls := message.get("tool_calls"):
                    messages = await asyncio.gather(*(self.invoke_tool(x, turn, event) for x in tool_calls))
                    turn.payload["messages"].extend(messages)
                    yield content
                    if turn.pending_content:
                        turn.payload["messages"].append({"role": "user", "content": turn.pending_content})
                        turn.pending_content = []
                    continue
                else:
                    turn.deactivate()
                    yield content
                    return

            raise TimeoutError(f"Maximum tool call chain length exceeded")
        except Exception as e:
            logger.exception("[%s][%s][TURN FAILED]", self.name, turn.session_id)
            file = f"payload_{turn.session_id} {datetime.now().strftime('%Y%m%d-%H%M%S')} {secrets.token_hex(4)}.json"
            save_json(self.session_dir / turn.session_id / file, turn.payload)
            turn.deactivate()

    async def resolve_turn(self, turn: Turn, event: Event):
        """执行一个轮调用链并获取最后一条回复。

        Args:
            turn (Turn): 当前执行轮次。
            event (Event): 当前触发事件。

        Returns:
            str | None: 最后一条回复；没有产出回复时返回 None。
        """
        reply = None
        async for reply in self.iter_replies(turn, event):
            pass
        return reply

    async def _daily_task(self):
        """执行每日维护任务。

        清理超过记忆超时时间的会话，记录当日 Token 用量，
        更新当前日期，并重置用量统计计数器。
        """
        timestamp = time.time()
        expired_session_ids = tuple(s_id for s_id, s in self.sessions.items() if s.last_active_time < timestamp - s.memory_timeout)
        cleanup_tasks = []
        for session_id in expired_session_ids:
            coros = self.sessions[session_id].cleanup()
            if coros:
                cleanup_tasks.extend(coros)
            del self.sessions[session_id]
        logger.info("[%s][SESSIONS CLEAR]", self.name)
        usage = {k: v.get("total_tokens") for k, v in self.usage_counter.items()}
        logger.info("[%s][USAGE TODAY] %s", self.name, usage)
        self.today = datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d")
        self.usage_counter.clear()
        try:
            exceptions = await asyncio.wait_for(asyncio.gather(*cleanup_tasks, return_exceptions=True), timeout=30)
        except asyncio.TimeoutError:
            logger.warning("[%s][CLEANUP TIMEOUT]", self.name)
        except Exception as e:
            logger.exception("[%s][CLEANUP FAILED]", self.name)
        else:
            for e in exceptions:
                if not isinstance(e, Exception):
                    continue
                logger.warning("[%s][CLEANUP EXCEPTION] %s: %s", self.name, type(e).__name__, e)
        if not self.daily_tasks:
            return
        with contextlib.suppress(Exception):
            tasks = tuple(coro for func in self.daily_tasks if inspect.iscoroutine((coro := func(self))))
            await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=30)

    async def _activate_intro(self, intro: str, turn: Turn, event: Event):
        """执行指定初始工具钩子。

        并发执行该分类下注册的所有钩子，并收集执行结果。

        Args:
            intro (str): 初始工具名称。
            session (Turn): 当前轮次。
            event (Event): 当前事件。
        """
        hooks = self.intro_hooks.get(intro)
        if not hooks:
            return
        intro_prompts = await asyncio.gather(*(hook(self, turn, event) for hook in hooks))
        turn.unit_prompts.extend(x for x in intro_prompts if x)

    async def _activate_category(self, category: str, turn: Turn, event: Event) -> list[str] | None:
        """执行指定工具分类的激活钩子。

        并发执行该分类下注册的所有钩子，并收集执行结果。

        Args:
            category (str): 工具分类名称。
            session (Turn): 当前轮次。
            event (Event): 当前事件。

        Returns:
            list[str] | None: 钩子返回的结果列表；没有注册钩子时返回 None。
        """
        hooks = self.category_hooks.get(category)
        if not hooks:
            return
        return await asyncio.gather(*(hook(self, turn, event) for hook in hooks))

    async def _route(self, content: str, session: Session, event: Event):
        """根据用户输入选择对应的 Intro 工具。

        Args:
            content (str): 待检测的输入内容。
            session (Session): 当前会话。
            event (Event): 当前事件。

        Returns:
            str: Intro
        """
        if session.unit_prompts:
            session.unit_prompts.clear()
        await self._activate_intro(ROUTER_INTRO, session, event)
        if len(self.intro_manifest) < 2:
            return await on_chat(self, session, event)
        turn = session.create_turn()
        turn.create_payload(self.api("router"), self.base_input_prompt)
        turn.unit_prompts.append(self.router_prompt)
        turn.payload["messages"].extend(iter_recoder(session.router_recorder))
        turn.input_text(content)
        turn.payload["tools"] = list(self.intro_manifest.values())
        turn.activate()
        try:
            message = await turn.call_api()
            if "tool_calls" not in message:
                raise ValueError(f"message must contain tool_calls, but got {message}")
            router = message["tool_calls"][0]["function"]["name"]
            # 因为 router 的模型一般很轻量，这里禁止 intro_invoker 的参数防止造成不必要的 fallback
            intro = await self.intro_invoker[router](self, session, event)
            session.api
            session.payload
            logger.info("[%s][%s][ROUTER] %s", self.name, session.session_id, router)
        except Exception as e:
            intro = await on_chat(self, session, event)
            logger.warning("[%s][%s][ROUTER FAILED] %s: %s", self.name, session.session_id, type(e).__name__, e)
        return intro

    async def _compact_context(self, session: Session, event: Event):
        """压缩上下文

        Args:
            session (Session): 当前会话。
            event (Event): 当前事件。
        """
        turn = session.create_turn()
        turn.create_payload(self.api("summary"), self.base_input_prompt)
        turn.payload["messages"].extend(session.messages)
        turn.payload["tools"] = [COMPACT_CONTEXT_INFO]
        turn.unit_prompts.append(TOOLCALL_PROMPT.format(COMPACT_CONTEXT))
        turn.activate()
        try:
            message = await turn.call_api()
            tool_calls = message.get("tool_calls")
            if not tool_calls:
                raise ValueError(f"Expected tool_calls, got {message}")
            await self.invoke_tool(tool_calls[0], turn, event)
            logger.info("[%s][%s][SUMMARY]", self.name, session.session_id)
        except Exception as e:
            logger.warning("[%s][%s][SUMMARY FAILED] %s: %s", self.name, session.session_id, type(e).__name__, e)
            return

    async def _execute_session(self, session: Session, event: Event, timestamp: float):
        """会话执行出口

        迭代模型回复并发送给用户，处理执行期间收到的旁路输入，
        记录旁路回复，并在轮次结束后保存对话历史。

        Args:
            session (Session): 当前会话。
            turn (Turn): 待执行的轮次。
            event (Event): 当前事件。
            timestamp (float): 本轮输入对应的时间戳。

        Returns:
            str | None: 本轮最后一条回复；没有回复时返回 None。
        """
        current_input = session.current_input
        session.last_active_time = timestamp
        session.current_output = reply = None
        async for reply in self.iter_replies(session, event):
            async with session.aside_lock:
                pass  # 旁支同步，如果 aside_lock 在占用则说明 aside 可能注入修改信息
            if reply:
                session.current_output = reply
                self.send(reply, event)
        if reply:
            session.record_turn(current_input, reply)

    async def _handle_aside(self, session: Session, event: Event, message: str, timestamp: float):
        """处理主任务执行期间的旁路交互。

        基于当前轮次的执行上下文创建独立轮次，并使用旁路提示词处理输入。
        模型请求注入提示词时执行对应工具，否则返回模型的文本回复。
        会话没有正在进行的执行任务时不执行处理。

        Args:
            session (Session): 当前会话。
            event (Event): 当前事件。
            message (str): 当前输入内容。
            timestamp (str): 当前输入对应时间戳。

        Returns:
            str | None: 模型的文本回复；没有文本回复或未执行处理时返回 None。
        """
        if session.aside_lock.locked() or session.idle_event.is_set():
            session.record_history(event.nickname, message, timestamp, event.image_list)
            return
        async with session.aside_lock:
            if session.cursor is None:
                session.record_history(event.nickname, message, timestamp, event.image_list)
                return
            api = self.api("aside")
            turn = session.create_turn()
            turn.create_payload(api, self.base_prompt)
            if session.cursor > 0:
                turn.payload["messages"].extend(session.payload["messages"][: session.cursor - 1])
            turn.input_text(session.history_content + "\n")
            turn.input_text(USER_TAG_START.format(event.nickname))
            turn.input_text(message)
            if image_list := event.image_list:
                image_list = await asyncio.gather(*(map(api.download_url, image_list)))
                image_list = [image for image in image_list if image]
                turn.input_image(image_list)
            turn.input_text(USER_TAG_END)
            turn.payload["tools"] = [INJECT_PROMPT_INFO]
            turn.unit_prompts.append(self.aside_prompt.format(session.current_output))
            turn.activate()
            try:
                assistant_message = await turn.call_api()
                if tool_calls := assistant_message.get("tool_calls"):
                    await self.invoke_tool(tool_calls[0], turn, event)
                elif aside_reply := assistant_content(assistant_message):
                    self.send(aside_reply, event)
                    session.after_history.append((InputTag.ASSISTANT, aside_reply, timestamp))
                    session.record_history(event.nickname, message, timestamp, image_list, True)
                logger.info("[%s][%s][ASIDE]", self.name, session.session_id)
            except Exception as e:
                logger.warning("[%s][%s][ASIDE FAILED] %s: %s", self.name, session.session_id, type(e).__name__, e)

    async def _handle_main(self, session: Session, event: Event, message: str, timestamp: float):
        async with session.execute_lock:
            compact_task = None
            if session.should_summarize(message, timestamp):
                compact_task = asyncio.create_task(self._compact_context(session, event))
            nick_tag = USER_TAG_START.format(event.nickname)
            history_content = session.history_content
            intro = await self._route(f"{history_content}\n{nick_tag}{message}{USER_TAG_END}", session, event)
            session.extend_tools(self.select_tools(INTRINSIC_CATEGORY))
            session.extend_tools(self.select_tools(intro))
            try:
                await self._activate_intro(intro, session, event)
            except Exception as e:
                logger.warning("[%s][%s][INTRO HOOK FAILED][%s] %s: %s", self.name, session.session_id, intro, type(e).__name__, e)
            if quote := await extract_quote(event):
                qoute_content, qoute_images = quote
                qoute_images = await asyncio.gather(*(map(session.api.download_url, reversed(qoute_images))))
                quote = qoute_content, qoute_images
            if image_list := event.image_list:
                images = await asyncio.gather(*(map(session.api.download_url, image_list)))
                images = tuple(image for image in images if image)
            else:
                images = None
            if compact_task:
                await compact_task
                history_content = session.history_content
            if history_content:
                session.input_text(history_content + "\n")
            if quote:
                session.input_text(QUOTE_TAG_START)
                for unit in qoute_content:
                    if unit == 0:
                        iamge = qoute_images.pop()
                        if not iamge:
                            continue
                        session.input_image(iamge)
                    else:
                        session.input_text(unit)
                session.input_text(QUOTE_TAG_END + "\n")
            session.input_text(nick_tag)
            session.input_text(message)
            if images:
                session.input_image(images)
            session.input_text(USER_TAG_END)
            if "extra_context" in event.properties:
                session.unit_prompts.extend(event.extra_context)
            session.unit_prompts.extend(time_context(timestamp, session.last_active_time))
            if compact_task:
                await compact_task
            session.extend_messages()
            await self._execute_session(session, event, timestamp)

    async def _handle_mention(self, session: Session, event: Event, message: str, timestamp: float):
        """处理会话中的输入事件。

        Args:
            session (Session): 当前会话。
            event (Event): 当前事件。
        """
        try:
            if session.execute_lock.locked():
                await self._handle_aside(session, event, message, timestamp)
            else:
                await self._handle_main(session, event, message, timestamp)
        except SessionComplete as e:
            session.record_history(event.nickname, message, timestamp, event.image_list)
            if reply := e.data:
                self.send(reply, event)

    async def _decision_followup(self, session: Session, message: str):
        """执行续问决策。

        Args:
            session (Session): 当前会话。
            message (str): 当前上下文。

        Returns:
            bool: 是否允许执行续问。
        """
        turn = session.create_turn()
        turn.create_payload(self.api("ambient_decision"), self.base_input_prompt)
        if session.recorder:
            a, b, _ = session.recorder[-1]
            turn.payload["messages"].append(a)
            turn.payload["messages"].append(b)
        turn.input_text(message)
        turn.unit_prompts.append(self.followup_decision_prompt)
        turn.activate()
        return assistant_content(await turn.call_api()).upper().startswith("YES")

    async def _decision_chime_in(self, session: Session, message: str):
        """执行插话决策。

        Args:
            session (Session): 当前会话。
            message (str): 当前上下文。

        Returns:
            bool: 是否允许执行插话。
        """
        turn = session.create_turn()
        turn.create_payload(self.api("ambient_decision"), self.base_input_prompt)
        turn.input_text(message)
        turn.unit_prompts.append(self.chime_in_decision_prompt)
        turn.activate()
        return assistant_content(await turn.call_api()).upper().startswith("YES")

    async def _handle_ambient(self, session: Session, event: Event, message: str, timestamp: float):
        """执行非 at 回复。

        使用插话专用的 API 配置和提示词，根据当前会话历史及输入内容生成回复。

        Args:
            session (Session): 当前会话。
            content (str): 用于生成插话回复的输入内容。

        Returns:
            str | None: 回复文本
        """
        if event.at:
            session.record_history(event.nickname, message, timestamp, event.image_list)
            return
        if not message and not event.image_list:
            return
        if session.execute_lock.locked() or session.aside_lock.locked():
            session.record_history(event.nickname, message, timestamp, event.image_list)
            return
        idle = timestamp - session.last_active_time
        if idle < self.followup_cooldown:
            decision = self._decision_followup
        elif idle > self.chime_in_cooldown:
            decision = self._decision_chime_in
        else:
            session.record_history(event.nickname, message, timestamp, event.image_list)
            return
        async with session.execute_lock, session.aside_lock:
            nick_tag = USER_TAG_START.format(event.nickname)
            history_content = session.history_content
            if not await decision(session, f"{history_content}\n{nick_tag}{message}{USER_TAG_END}"):
                session.record_history(event.nickname, message, timestamp, event.image_list)
                return
            api = self.api("ambient")
            turn = session.create_turn()
            turn.create_payload(api, self.chat_prompt)
            turn.payload["messages"].extend(session.messages)
            turn.input_text(history_content + "\n")
            turn.input_text(nick_tag)
            turn.input_text(message)
            if image_list := event.image_list:
                images = await asyncio.gather(*(map(api.download_url, image_list)))
                turn.input_image(image for image in images if image)
            turn.input_text(USER_TAG_END)
            current_input = turn.current_input
            turn.unit_prompts.extend(time_context(timestamp, session.last_active_time))
            turn.activate()
            try:
                reply = assistant_content(await turn.call_api())
                logger.info("[%s][%s][AMBIENT]", self.name, session.session_id)
                if reply:
                    self.send(reply, event)
                    session.last_active_time = timestamp
                    session.record_turn(current_input, reply)
            except Exception as e:
                logger.warning("[%s][%s][AMBIENT FAILED] %s: %s", self.name, session.session_id, type(e).__name__, e)

    async def on_input(self, event: Event):
        """处理外部输入事件的入口。

        Args:
            event (Event): 当前事件。
        """
        session = self.current_session(self.session_id(event))
        if db_tasks := session.db_tasks:
            await asyncio.gather(*db_tasks, return_exceptions=True)
            db_tasks.clear()
        if "nicknames" not in session.extra:
            session.extra["nicknames"] = {}
        nicknames = cast(dict[str, str], session.extra["nicknames"])
        nicknames[event.user_id] = event.nickname
        message = list[str]()
        if event.to_me:
            message.append(f"@ME")
        for user_id in event.at:
            message.append(f"@{nicknames.get(user_id, user_id)}")
        message.append(event.message)
        message = " ".join(message)
        timestamp = time.time()
        if event.to_me or "extra_context" in event.properties:
            await self._handle_mention(session, event, message, timestamp)
        else:
            await self._handle_ambient(session, event, message, timestamp)
        self.update_usage(session)

    async def _run_wakeup(self, session: Session, event: Event, action_time: float):
        """执行唤醒

        Args:
            session (Session): 注册唤醒的会话。
            event (Event): 用于执行唤醒的事件。
            action_time (float): 会话注册唤醒时的活动时间戳。
        """
        if not (wakeup_context := session.wakeup_context):
            raise RuntimeError("Cannot run wakeup without a WakeupContext")
        tasks = wakeup_context.tasks
        seen = set()
        while True:
            # 合并多个调用链的唤醒任务，触发一次醒
            # 当 session.idle_event 重新 clear 时 session 仍保有 wakeup_context
            await session.idle_event.wait()
            unseen_tasks = [t for t in tasks if t not in seen]
            if not unseen_tasks:
                break
            seen.update(unseen_tasks)
            await asyncio.gather(*unseen_tasks, return_exceptions=True)
        session.wakeup_context = None
        try:
            async with session.execute_lock:
                recorder = session.recorder
                session.resume(wakeup_context.turn)
                session.unit_prompts.append(WAKEUP_TIP)
                for task in tasks:
                    try:
                        session.unit_prompts.append(f"\n\n---\n\n{task.result()}")
                    except Exception as e:
                        logger.exception("[%s][%s][TASK FAILED] %s: %s", self.name, session.session_id, type(e).__name__, e)
                        session.unit_prompts.append("\n\n---\n\nTASK FAILED")
                session.payload["messages"].extend(iter_recoder(reversed(tuple(x for x in reversed(recorder) if x[2] > action_time))))
                session.input_text(session.history_content)
                await self._execute_session(session, event, time.time())
        except SessionComplete as e:
            if reply := e.data:
                self.send(reply, event)
        self.update_usage(session)

    def submit_turn_for_wakeup(self, turn: Turn, event: Event):
        """提交一轮唤醒调用链。

        Args:
            turn (Turn): 待提交的调用链执行轮次。
            event (Event): 用于执行调用链和唤醒的事件。
        """
        session = self.current_session(turn.session_id)
        if session.wakeup_context is None:
            if session.cursor is None:
                raise RuntimeError("Cannot create WakeupContext when the session is inactive")
            wakeup_context = session.wakeup_context = WakeupContext(session.snapshot)
            asyncio.create_task(self._run_wakeup(session, event, session.last_active_time))
        else:
            wakeup_context = session.wakeup_context
        turn.usage_counter = wakeup_context.turn.usage_counter
        wakeup_context.tasks.append(asyncio.create_task(self.resolve_turn(turn, event)))


async def on_chat(agent: CloversAgent, turn: Turn, event: Event):
    turn.create_payload(agent.api(ON_CHAT), agent.chat_prompt)
    return ON_CHAT


@cast_invoker
async def load_tools(agent: CloversAgent, turn: Turn, event: Event, category: str):
    prompts = []
    tools = agent.select_tools(category)
    if tools:
        turn.extend_tools(tools)
        prompts.append(f"Tools injected and now available: {", ".join(x["function"]["name"] for x in tools)}")
    if tips := await agent._activate_category(category, turn, event):
        prompts.extend(tips)
    if scripts_map := agent.scripts_map.get(category):
        turn.extend_scripts(scripts_map.keys())
    if references_map := agent.references_map.get(category):
        turn.extend_references(references_map.keys())
    return "\n".join(prompts)


@cast_invoker
async def read_image_by_id(agent: CloversAgent, turn: Turn, event: Event, image_id: int):
    async def opt():
        return await ImageRecord.filter(session_id=turn.session_id, image_id=image_id).first()

    record = await agent.db.run(opt)
    if not record:
        return f"Error: [image:{image_id}] is missing."
    if not record.downloaded:
        image_url = await turn.api.download_url(record.url)
        if not image_url:
            return f"Error: [image:{image_id}] is missing."
        record.downloaded = True
        record.url = image_url
        await agent.db.run(record.save)
    turn.pending_content.append({"type": "image_url", "image_url": {"url": record.url}})
    return "OK"


@cast_invoker
async def inject_prompt(agent: CloversAgent, turn: Turn, event: Event, prompt: str):
    agent.current_session(turn.session_id).pending_content.append({"type": "text", "text": prompt})
    return "OK"


@cast_invoker
async def compact_context(
    agent: CloversAgent,
    turn: Turn,
    event: Event,
    overview: str,
    keywords: list[str],
    summary: str,
):
    session = agent.current_session(turn.session_id)
    timestamp = session.compact_history(summary)
    session.history_dir.mkdir(parents=True, exist_ok=True)
    file = session.history_dir / f"{datetime.fromtimestamp(timestamp).strftime('%Y%m%d-%H%M%S')} {secrets.token_hex(4)}.md"
    post = frontmatter.Post(summary, overview=overview, keywords=[k for x in keywords if (k := x.strip())], timestamp=timestamp)
    with file.open("w", encoding="utf-8") as f:
        frontmatter.dump(post, f)
    return "OK"


async def cleanup_process(process: asyncio.subprocess.Process):
    if process.returncode is not None:
        return
    process.terminate()
    try:
        await asyncio.wait_for(process.wait(), timeout=5)
    except asyncio.TimeoutError:
        with contextlib.suppress(Exception):
            process.kill()
            await asyncio.wait_for(process.wait(), timeout=5)


async def decode_stream(reader: asyncio.StreamReader, tail_length: int):
    maxlen = tail_length + 2
    buffer = deque[str](maxlen=maxlen)
    async for line in reader:
        buffer.extend(decode_bytes(line.rstrip().rsplit(b"\r", 1)[-1]))
        buffer.append("\n")
    if len(buffer) == maxlen:
        buffer.popleft()
        buffer.popleft()
        buffer.popleft()
        buffer.extendleft("...")
    return "".join(buffer)


@cast_invoker
async def execute_script(
    agent: CloversAgent,
    turn: Turn,
    event: Event,
    interpreter: str = "",
    path: str = "",
    args: list[str] | None = None,
    timeout: int = EXECUTE_SCRIPT_DEFAULT_TIMEOUT,
):
    if not path:
        return "Error: path is missing."
    if interpreter in ("python", "python3"):
        cmd = [sys.executable]
    elif not interpreter:
        cmd = []
    else:
        cmd = [interpreter]
    cmd.append(agent.scripts_map[path.split("/", 1)[0]][path])  # path 是映射路径，路径规则 "{category}/relative_path"
    if args:
        cmd.extend(args)
    try:
        process = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    except FileNotFoundError:
        return f"ERROR: Interpreter '{interpreter}' not found."
    except PermissionError:
        return f"ERROR: Permission denied – cannot execute script."
    except Exception as e:
        return f"ERROR: Unexpected error – {e}"
    assert process.stdout is not None
    assert process.stderr is not None
    try:
        tasks = (
            decode_stream(process.stdout, EXECUTE_SCRIPT_MAX_TAIL_LEN),
            decode_stream(process.stderr, EXECUTE_SCRIPT_MAX_TAIL_LEN),
            process.wait(),
        )
        if not isinstance(timeout, (int, float)):
            timeout = EXECUTE_SCRIPT_DEFAULT_TIMEOUT
        else:
            timeout = min(timeout, EXECUTE_SCRIPT_MAX_TIMEOUT)
        out_text, err_text, returncode = await asyncio.wait_for(asyncio.gather(*tasks), timeout=timeout)
        return f"RETURN CODE: {returncode}\nOUT: {out_text}\nERR: {err_text}"
    except asyncio.TimeoutError:
        await cleanup_process(process)
        return f"ERROR: Script execution timed out after {timeout} seconds."
    except Exception as e:
        await cleanup_process(process)
        return f"ERROR: Unexpected error – {e}"


@cast_invoker
async def read_reference(agent: CloversAgent, turn: Turn, event: Event, path: str):
    file = Path(agent.references_map[path.split("/", 1)[0]][path])
    if not file.exists():
        return f"ERROR: File '{path}' does not exist."
    return decode_bytes(file.read_bytes())
