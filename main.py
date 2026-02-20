from __future__ import annotations

import asyncio
import copy
import json
import time
import uuid
from collections.abc import Awaitable
from typing import Any

from astrbot.api import llm_tool, logger
from astrbot.api.event import AstrMessageEvent
from astrbot.api.star import Context, Star
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.tool import FunctionTool
from astrbot.core.astr_agent_context import AstrAgentContext
from astrbot.core.astr_agent_tool_exec import FunctionToolExecutor
from astrbot.core.message.message_event_result import MessageChain


class AsyncLLMTasksPlugin(Star):
    _DENY_TOOL_NAMES = {
        "async_tool_submit",
        "async_tool_wait",
        "async_llm_submit",
        "async_llm_wait",
    }

    def __init__(self, context: Context, config: dict | None = None) -> None:
        super().__init__(context)
        self.context = context
        self.config = config or {}

        self._lock = asyncio.Lock()
        self._tasks: dict[str, asyncio.Task] = {}
        self._task_meta: dict[str, dict[str, Any]] = {}
        self._session_last_task: dict[str, str] = {}

    async def initialize(self) -> None:
        return None

    async def terminate(self) -> None:
        async with self._lock:
            tasks = list(self._tasks.values())
            self._tasks.clear()
            self._task_meta.clear()
            self._session_last_task.clear()

        for task in tasks:
            if not task.done():
                task.cancel()

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _cfg_bool(self, key: str, default: bool) -> bool:
        raw = self.config.get(key, default)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            normalized = raw.strip().lower()
            if normalized in {"1", "true", "yes", "on"}:
                return True
            if normalized in {"0", "false", "no", "off"}:
                return False
        return bool(raw)

    def _cfg_int(
        self,
        key: str,
        default: int,
        *,
        min_value: int = 1,
        max_value: int = 3600,
    ) -> int:
        try:
            value = int(self.config.get(key, default))
        except Exception:
            value = default
        return max(min_value, min(value, max_value))

    def _is_enabled(self) -> bool:
        if "async_tool_enabled" in self.config:
            return self._cfg_bool("async_tool_enabled", True)
        # backward-compatible fallback
        return self._cfg_bool("async_llm_enabled", True)

    def _default_wait_timeout(self) -> int:
        return self._cfg_int(
            "default_wait_timeout_sec",
            60,
            min_value=1,
            max_value=3600,
        )

    def _task_retention_sec(self) -> int:
        return self._cfg_int("task_retention_sec", 1800, min_value=60, max_value=86400)

    def _max_concurrent_per_session(self) -> int:
        return self._cfg_int(
            "max_concurrent_tasks_per_session",
            3,
            min_value=1,
            max_value=100,
        )

    def _default_notify_on_finish(self) -> bool:
        return self._cfg_bool("default_notify_on_finish", False)

    def _default_tool_call_timeout_sec(self) -> int:
        return self._cfg_int(
            "default_tool_call_timeout_sec",
            300,
            min_value=1,
            max_value=3600,
        )

    async def _prune_finished_tasks(self) -> None:
        retention = self._task_retention_sec()
        now = time.time()

        async with self._lock:
            remove_ids: list[str] = []
            for task_id, meta in self._task_meta.items():
                status = str(meta.get("status", ""))
                done_at = float(meta.get("done_at") or 0)
                if status in {"completed", "failed", "cancelled"} and done_at > 0:
                    if now - done_at > retention:
                        remove_ids.append(task_id)

            if not remove_ids:
                return

            for task_id in remove_ids:
                self._tasks.pop(task_id, None)
                self._task_meta.pop(task_id, None)

            active_task_ids = set(self._task_meta.keys())
            stale_sessions = [
                umo
                for umo, last_task_id in self._session_last_task.items()
                if last_task_id not in active_task_ids
            ]
            for umo in stale_sessions:
                self._session_last_task.pop(umo, None)

    async def _notify_finish_if_needed(
        self,
        *,
        owner_umo: str,
        task_id: str,
        tool_name: str,
        success: bool,
        result_text: str,
    ) -> None:
        chain = MessageChain()
        if success:
            chain.message(
                f"[async_tool_tasks] 任务 {task_id} ({tool_name}) 已完成。\n{result_text}"
            )
        else:
            chain.message(
                f"[async_tool_tasks] 任务 {task_id} ({tool_name}) 执行失败。\n{result_text}"
            )
        try:
            await self.context.send_message(owner_umo, chain)
        except Exception as e:
            logger.warning(f"async_tool_tasks notify failed for {task_id}: {e}")

    @staticmethod
    def _extract_tool_text(result: Any) -> str:
        if result is None:
            return ""

        content = getattr(result, "content", None)
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                text = getattr(item, "text", None)
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
            return "\n".join(parts).strip()

        text = str(result).strip()
        if text.lower() == "none":
            return ""
        return text

    @staticmethod
    def _normalize_tool_args(tool_args: Any) -> dict[str, Any]:
        if tool_args is None:
            return {}

        if isinstance(tool_args, dict):
            return copy.deepcopy(tool_args)

        if isinstance(tool_args, str):
            text = tool_args.strip()
            if not text:
                return {}
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                raise ValueError("tool_args JSON must be an object")
            return parsed

        raise ValueError("tool_args must be an object or a JSON string")

    async def _run_function_tool_task(
        self,
        *,
        task_id: str,
        owner_umo: str,
        tool: FunctionTool,
        tool_name: str,
        tool_args: dict[str, Any],
        submit_event: AstrMessageEvent,
        notify_on_finish: bool,
        tool_call_timeout_sec: int,
    ) -> None:
        try:
            async with self._lock:
                meta = self._task_meta.get(task_id)
                if not meta:
                    return
                meta["status"] = "running"
                meta["started_at"] = time.time()

            run_context = ContextWrapper(
                context=AstrAgentContext(context=self.context, event=submit_event),
                tool_call_timeout=tool_call_timeout_sec,
            )

            result_parts: list[str] = []
            async for result in FunctionToolExecutor._execute_local(
                tool=tool,
                run_context=run_context,
                tool_call_timeout=tool_call_timeout_sec,
                **tool_args,
            ):
                part = self._extract_tool_text(result)
                if part:
                    result_parts.append(part)

            result_text = "\n".join(result_parts).strip()

            async with self._lock:
                meta = self._task_meta.get(task_id)
                if not meta:
                    return
                meta["status"] = "completed"
                meta["result"] = result_text
                meta["error"] = ""
                meta["done_at"] = time.time()

            if notify_on_finish:
                await self._notify_finish_if_needed(
                    owner_umo=owner_umo,
                    task_id=task_id,
                    tool_name=tool_name,
                    success=True,
                    result_text=result_text or "(空结果)",
                )
        except asyncio.CancelledError:
            async with self._lock:
                meta = self._task_meta.get(task_id)
                if meta is not None:
                    meta["status"] = "cancelled"
                    meta["error"] = "Task cancelled"
                    meta["done_at"] = time.time()
            raise
        except Exception as e:
            err = str(e)
            async with self._lock:
                meta = self._task_meta.get(task_id)
                if meta is not None:
                    meta["status"] = "failed"
                    meta["error"] = err
                    meta["done_at"] = time.time()

            if notify_on_finish:
                await self._notify_finish_if_needed(
                    owner_umo=owner_umo,
                    task_id=task_id,
                    tool_name=tool_name,
                    success=False,
                    result_text=err,
                )
        finally:
            await self._prune_finished_tasks()

    async def _get_owned_meta(
        self, task_id: str, owner_umo: str
    ) -> dict[str, Any] | None:
        async with self._lock:
            meta = self._task_meta.get(task_id)
            if not meta:
                return None
            if meta.get("owner_umo") != owner_umo:
                return None
            return meta

    async def _resolve_wait_task_id(
        self, requested_task_id: str, owner_umo: str
    ) -> str:
        task_id = (requested_task_id or "").strip()
        if task_id:
            return task_id

        async with self._lock:
            latest = self._session_last_task.get(owner_umo, "")

        return latest

    async def _count_running_for_session(self, owner_umo: str) -> int:
        async with self._lock:
            count = 0
            for meta in self._task_meta.values():
                if meta.get("owner_umo") != owner_umo:
                    continue
                if meta.get("status") in {"pending", "running"}:
                    count += 1
            return count

    @llm_tool("async_tool_submit")
    async def async_tool_submit(
        self,
        event: AstrMessageEvent,
        tool_name: str,
        tool_args: dict[str, Any] | str | None = None,
        notify_on_finish: bool = False,
        tool_call_timeout_sec: int = 0,
    ) -> str:
        """异步提交一个函数工具任务并立即返回 task_id。

        Args:
            tool_name(string): 要调用的函数工具名称。
            tool_args(object): 函数工具参数对象；也可传 JSON 字符串。
            notify_on_finish(boolean): 任务完成后是否主动通知当前会话。
            tool_call_timeout_sec(number): 本次工具调用超时秒数，<=0 使用默认值。
        """
        await self._prune_finished_tasks()

        if not self._is_enabled():
            return "async_tool_tasks is disabled."

        target_tool_name = str(tool_name or "").strip()
        if not target_tool_name:
            return "tool_name is empty."
        if target_tool_name in self._DENY_TOOL_NAMES:
            return f"tool {target_tool_name} is not allowed."

        tool = self.context.get_llm_tool_manager().get_func(target_tool_name)
        if tool is None:
            return f"tool not found: {target_tool_name}"
        if not tool.active:
            return f"tool is inactive: {target_tool_name}"

        try:
            parsed_tool_args = self._normalize_tool_args(tool_args)
        except Exception as e:
            return f"invalid tool_args: {e}"

        owner_umo = event.unified_msg_origin
        running_count = await self._count_running_for_session(owner_umo)
        max_concurrent = self._max_concurrent_per_session()
        if running_count >= max_concurrent:
            return (
                "too many running tasks in this session "
                f"({running_count}/{max_concurrent})."
            )

        task_id = uuid.uuid4().hex
        notify_flag = notify_on_finish or self._default_notify_on_finish()
        effective_timeout = (
            tool_call_timeout_sec
            if tool_call_timeout_sec > 0
            else self._default_tool_call_timeout_sec()
        )
        effective_timeout = max(1, min(effective_timeout, 3600))

        async with self._lock:
            self._task_meta[task_id] = {
                "task_id": task_id,
                "owner_umo": owner_umo,
                "tool_name": target_tool_name,
                "tool_args": parsed_tool_args,
                "status": "pending",
                "result": "",
                "error": "",
                "created_at": time.time(),
                "started_at": 0.0,
                "done_at": 0.0,
                "notify_on_finish": notify_flag,
            }

            coro: Awaitable[None] = self._run_function_tool_task(
                task_id=task_id,
                owner_umo=owner_umo,
                tool=tool,
                tool_name=target_tool_name,
                tool_args=parsed_tool_args,
                submit_event=event,
                notify_on_finish=notify_flag,
                tool_call_timeout_sec=effective_timeout,
            )
            task = asyncio.create_task(coro)
            self._tasks[task_id] = task
            self._session_last_task[owner_umo] = task_id

        return f"Submitted task_id={task_id} tool={target_tool_name}"

    @llm_tool("async_tool_wait")
    async def async_tool_wait(
        self,
        event: AstrMessageEvent,
        task_id: str = "",
        timeout_sec: int = 60,
    ) -> str:
        """等待异步工具任务完成，返回任务结果或状态。

        Args:
            task_id(string): 要等待的任务 ID；为空时等待当前会话最近任务。
            timeout_sec(number): 等待超时时间（秒）。
        """
        await self._prune_finished_tasks()

        if not self._is_enabled():
            return "async_tool_tasks is disabled."

        owner_umo = event.unified_msg_origin
        resolved_task_id = await self._resolve_wait_task_id(task_id, owner_umo)
        if not resolved_task_id:
            return "no task_id provided and no recent task found for this session."

        meta = await self._get_owned_meta(resolved_task_id, owner_umo)
        if meta is None:
            return "task not found, or task does not belong to current session."

        wait_timeout = timeout_sec
        if wait_timeout <= 0:
            wait_timeout = self._default_wait_timeout()
        wait_timeout = max(1, min(wait_timeout, 3600))

        async with self._lock:
            task = self._tasks.get(resolved_task_id)

        if task and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=wait_timeout)
            except TimeoutError:
                latest_meta = await self._get_owned_meta(resolved_task_id, owner_umo)
                curr_status = (
                    str(latest_meta.get("status", "running"))
                    if latest_meta
                    else "running"
                )
                return (
                    f"task_id={resolved_task_id} timeout after {wait_timeout}s, "
                    f"status={curr_status}."
                )

        latest_meta = await self._get_owned_meta(resolved_task_id, owner_umo)
        if latest_meta is None:
            return "task metadata not found."

        status = str(latest_meta.get("status", "unknown"))
        tool_name = str(latest_meta.get("tool_name", ""))
        if status == "completed":
            return (
                f"task_id={resolved_task_id} tool={tool_name} completed.\n"
                f"{latest_meta.get('result', '')}"
            )
        if status == "failed":
            return (
                f"task_id={resolved_task_id} tool={tool_name} failed: "
                f"{latest_meta.get('error', '')}"
            )
        if status == "cancelled":
            return f"task_id={resolved_task_id} tool={tool_name} cancelled."
        return f"task_id={resolved_task_id} tool={tool_name} status={status}."

    @llm_tool("async_llm_submit")
    async def async_llm_submit(
        self,
        event: AstrMessageEvent,
        tool_name: str,
        tool_args: dict[str, Any] | str | None = None,
        notify_on_finish: bool = False,
        tool_call_timeout_sec: int = 0,
    ) -> str:
        """兼容别名：等价于 async_tool_submit。"""
        return await self.async_tool_submit(
            event=event,
            tool_name=tool_name,
            tool_args=tool_args,
            notify_on_finish=notify_on_finish,
            tool_call_timeout_sec=tool_call_timeout_sec,
        )

    @llm_tool("async_llm_wait")
    async def async_llm_wait(
        self,
        event: AstrMessageEvent,
        task_id: str = "",
        timeout_sec: int = 60,
    ) -> str:
        """兼容别名：等价于 async_tool_wait。"""
        return await self.async_tool_wait(
            event=event,
            task_id=task_id,
            timeout_sec=timeout_sec,
        )
