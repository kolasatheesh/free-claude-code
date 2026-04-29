import sys
import httpx
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any
from core.anthropic import (
    HeuristicToolParser,
    SSEBuilder,
    ThinkTagParser,
    ContentType,
    append_request_id,
    map_stop_reason,
)
from providers.base import ProviderConfig
from providers.openai_compat import _iter_heuristic_tool_use_sse
from core.anthropic import ReasoningReplayMode, build_base_request_body
from core.anthropic.conversion import OpenAIConversionError
from providers.exceptions import InvalidRequestError
from providers.error_mapping import map_error, user_visible_message_for_mapped_provider_error


class AzureCognitiveGPTProvider:
    """Azure Cognitive Services provider using deployment-in-URL pattern.

    Endpoint: {base_url}/openai/deployments/{model}/chat/completions?api-version=2024-12-01-preview
    Requires 'stream': True in body for SSE response.
    """

    def __init__(self, config: ProviderConfig):
        import httpx
        from openai import AsyncOpenAI

        self._config = config
        self._provider_name = "AZURE_COGNITIVE_GPT"
        self._api_key = config.api_key
        self._base_url = config.base_url.rstrip("/") if config.base_url else ""

        http_client = None
        if config.proxy:
            http_client = httpx.AsyncClient(proxy=config.proxy)

        self._client = AsyncOpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            max_retries=0,
            timeout=httpx.Timeout(
                config.http_read_timeout,
                connect=config.http_connect_timeout,
                read=config.http_read_timeout,
                write=config.http_write_timeout,
            ),
            http_client=http_client,
        )

    async def cleanup(self):
        if hasattr(self, "_client"):
            await self._client.close()

    def preflight_stream(self, request: Any, *, thinking_enabled: bool | None = None) -> None:
        """Eagerly validate/build the upstream request before opening an SSE stream."""
        self._build_request_body(request, thinking_enabled=thinking_enabled)

    def _log_stream_transport_error(self, tag: str, req_tag: str, error: Exception) -> None:
        """Log streaming transport failures."""
        from loguru import logger

        if self._config.log_api_error_tracebacks:
            logger.error("{}_ERROR:{} {}", tag, req_tag, type(error).__name__, error)
            return
        response = getattr(error, "response", None)
        status_code = getattr(response, "status_code", None) if response is not None else None
        logger.error("{}_ERROR:{} exc_type={} http_status={}", tag, req_tag, type(error).__name__, status_code)

    def _is_thinking_enabled(self, request: Any, thinking_enabled: bool | None = None) -> bool:
        thinking = getattr(request, "thinking", None)
        config_enabled = self._config.enable_thinking if thinking_enabled is None else thinking_enabled
        request_enabled = True
        if thinking is not None:
            thinking_type = thinking.get("type") if isinstance(thinking, dict) else getattr(thinking, "type", None)
            if thinking_type == "disabled":
                request_enabled = False
            enabled = thinking.get("enabled") if isinstance(thinking, dict) else getattr(thinking, "enabled", None)
            if enabled is not None:
                request_enabled = bool(enabled)
        return config_enabled and request_enabled

    def _build_request_body(self, request: Any, thinking_enabled: bool | None = None) -> dict:
        """Build OpenAI-format request body from Anthropic request."""
        thinking_enabled = self._is_thinking_enabled(request, thinking_enabled)
        try:
            body = build_base_request_body(
                request,
                reasoning_replay=ReasoningReplayMode.REASONING_CONTENT
                if thinking_enabled
                else ReasoningReplayMode.DISABLED,
                vision_supported=self._config.supports_vision,
            )
        except OpenAIConversionError as exc:
            raise InvalidRequestError(str(exc)) from exc

        if "max_tokens" in body:
            body["max_completion_tokens"] = body.pop("max_tokens")

        body["stream"] = True
        return body

    async def stream_response(
        self,
        request: Any,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        thinking_enabled: bool | None = None,
    ) -> AsyncIterator[str]:
        """Stream response in Anthropic SSE format."""
        from loguru import logger
        from providers.rate_limit import GlobalRateLimiter

        with logger.contextualize(request_id=request_id):
            tag = self._provider_name
            message_id = f"msg_{uuid.uuid4()}"
            sse = SSEBuilder(
                message_id,
                request.model,
                input_tokens,
                log_raw_events=self._config.log_raw_sse_events,
            )

            body = self._build_request_body(request, thinking_enabled=thinking_enabled)
            thinking_enabled = self._is_thinking_enabled(request, thinking_enabled)
            req_tag = f" request_id={request_id}" if request_id else ""

            deployment = body.get("model", "")
            from config.settings import get_settings
            api_version = get_settings().azure_gpt_api_version
            url = f"{self._base_url}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"
            headers = {"Content-Type": "application/json", "api-key": self._api_key}

            logger.info(
                "{}_STREAM:{} model={} endpoint={} msgs={} tools={}",
                tag,
                req_tag,
                body.get("model"),
                self._base_url,
                len(body.get("messages", [])),
                len(body.get("tools", [])),
            )

            yield sse.message_start()

            think_parser = ThinkTagParser()
            heuristic_parser = HeuristicToolParser()
            finish_reason = None
            usage_info = None

            rate_limiter = GlobalRateLimiter.get_scoped_instance(
                "azure_cognitive_gpt",
                rate_limit=self._config.rate_limit,
                rate_window=self._config.rate_window,
                max_concurrency=self._config.max_concurrency,
            )

            await rate_limiter.wait_if_blocked()
            try:
                async with rate_limiter.concurrency_slot():
                    http_client = self._client._client
                    timeout = self._client.timeout
                    if not isinstance(timeout, httpx.Timeout):
                        timeout = httpx.Timeout(
                            timeout.read,
                            connect=timeout.connect,
                            write=timeout.write,
                            pool=timeout.pool,
                        )

                    async def _send_request():
                        request_obj = http_client.build_request(
                            "POST", url, json=body, headers=headers, timeout=timeout
                        )
                        resp = await http_client.send(request_obj, stream=True)
                        resp.raise_for_status()
                        return resp

                    response = await rate_limiter.execute_with_retry(
                        _send_request, max_retries=5
                    )

                    # Iterate over SSE lines
                    aiter = response.aiter_lines()
                    async for line in aiter:
                        line = line.strip()
                        if not line:
                            continue
                        if line.startswith("data: "):
                            data = line[6:].strip()
                            if data == "[DONE]":
                                break
                            try:
                                chunk_data = json.loads(data)
                            except json.JSONDecodeError:
                                continue

                            # Skip chunks with empty choices
                            if not chunk_data.get("choices"):
                                continue

                            choice_data = chunk_data["choices"][0]
                            delta = choice_data.get("delta", {})

                            if choice_data.get("finish_reason"):
                                finish_reason = choice_data["finish_reason"]

                            # Handle content
                            if delta.get("content"):
                                for part in think_parser.feed(delta["content"]):
                                    if part.type == ContentType.THINKING:
                                        if thinking_enabled:
                                            for event in sse.ensure_thinking_block():
                                                yield event
                                            yield sse.emit_thinking_delta(part.content)
                                    else:
                                        filtered_text, detected_tools = heuristic_parser.feed(part.content)
                                        if filtered_text:
                                            for event in sse.ensure_text_block():
                                                yield event
                                            yield sse.emit_text_delta(filtered_text)
                                        for tool_use in detected_tools:
                                            for event in _iter_heuristic_tool_use_sse(sse, tool_use):
                                                yield event

                            # Handle tool calls
                            if delta.get("tool_calls"):
                                for event in sse.close_content_blocks():
                                    yield event
                                for tc in delta["tool_calls"]:
                                    tc_info = {
                                        "index": tc.get("index", 0),
                                        "id": tc.get("id"),
                                        "function": tc.get("function", {}),
                                    }
                                    from providers.openai_compat import OpenAIChatTransport
                                    # Handle tool call ID and name
                                    if tc.get("id"):
                                        sse.blocks.set_stream_tool_id(tc_info["index"], tc["id"])
                                    if tc.get("function", {}).get("name"):
                                        sse.blocks.register_tool_name(tc_info["index"], tc["function"]["name"])

            except Exception as e:
                logger.error("{}_ERROR:{} {}", tag, req_tag, e)
                mapped_e = map_error(e, rate_limiter=rate_limiter)
                base_message = user_visible_message_for_mapped_provider_error(
                    mapped_e,
                    provider_name=tag,
                    read_timeout_s=self._config.http_read_timeout,
                )
                error_message = append_request_id(base_message, request_id)
                for event in sse.close_all_blocks():
                    yield event
                for event in sse.emit_error(error_message):
                    yield event
                yield sse.message_delta("end_turn", 1)
                yield sse.message_stop()
                return

            # Flush remaining content
            remaining = think_parser.flush()
            if remaining:
                if remaining.type == ContentType.THINKING:
                    if thinking_enabled:
                        for event in sse.ensure_thinking_block():
                            yield event
                        yield sse.emit_thinking_delta(remaining.content)
                if remaining and remaining.type == ContentType.TEXT:
                    for event in sse.ensure_text_block():
                        yield event
                    yield sse.emit_text_delta(remaining.content)

            has_started_tool = any(s.started for s in sse.blocks.tool_states.values())
            has_content_blocks = (
                sse.blocks.text_index != -1
                or sse.blocks.thinking_index != -1
                or has_started_tool
            )
            if not has_content_blocks:
                for event in sse.ensure_text_block():
                    yield event
                yield sse.emit_text_delta(" ")

            for event in sse.close_all_blocks():
                yield event

            output_tokens = sse.estimate_output_tokens()
            yield sse.message_delta(map_stop_reason(finish_reason), output_tokens)
            yield sse.message_stop()