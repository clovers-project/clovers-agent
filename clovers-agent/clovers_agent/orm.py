import asyncio
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from tortoise import fields
from tortoise.context import TortoiseContext
from tortoise.models import Model

from .config import SESSION as SESSION_CONFIG


class ImageRecord(Model):
    session_id = fields.CharField(max_length=SESSION_CONFIG.id_maxlen, db_index=True)
    image_id = fields.IntField(db_index=True)
    timestamp = fields.FloatField()
    url = fields.TextField()
    downloaded = fields.BooleanField(default=False)


class DBManager:
    """在同一事件循环中复用一个 SQLite 连接。关闭前应等待数据库操作完成。"""

    def __init__(
        self,
        db_path: Path,
    ) -> None:
        self.db_path = db_path.expanduser().resolve()
        self._lifecycle_lock = asyncio.Lock()

    async def open(self) -> None:
        """在应用启动时调用。连接打开后可重复调用。"""
        config = {
            "connections": {"default": {"engine": "tortoise.backends.sqlite", "credentials": {"file_path": self.db_path.as_posix()}}},
            "apps": {"models": {"models": [DBManager.__module__], "default_connection": "default"}},
        }
        async with self._lifecycle_lock:
            if hasattr(self, "_ctx"):
                return
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            ctx = TortoiseContext()
            try:
                with ctx:
                    await ctx.init(config=config)
                    await ctx.generate_schemas(safe=True)
            except BaseException:
                await ctx.close_connections()
                raise
            self._ctx = ctx

    async def close(self) -> None:
        """等待调用方结束数据库操作后关闭连接。可重复调用。"""
        async with self._lifecycle_lock:
            if not hasattr(self, "_ctx"):
                return
            await self._ctx.close_connections()
            del self._ctx

    async def run[T](self, operation: Callable[[], Coroutine[Any, Any, T]]) -> T:
        with self._ctx:
            task = asyncio.create_task(operation())
        return await task
