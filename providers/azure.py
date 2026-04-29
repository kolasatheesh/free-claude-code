from typing import Any

from core.anthropic import ReasoningReplayMode, build_base_request_body
from providers.base import ProviderConfig
from providers.exceptions import InvalidRequestError
from providers.openai_compat import OpenAIChatTransport
from core.anthropic.conversion import OpenAIConversionError


class AzureProvider(OpenAIChatTransport):
    """Original Azure AI Foundry provider for Kimi K2.6 (working version)."""

    def __init__(self, config: ProviderConfig):
        super().__init__(
            config,
            provider_name="AZURE",
            base_url=config.base_url,
            api_key=config.api_key,
        )

    def _build_request_body(
        self, request: Any, thinking_enabled: bool | None = None
    ) -> dict:
        """Build OpenAI-format request body from Anthropic request."""
        thinking_enabled = self._is_thinking_enabled(request, thinking_enabled)
        try:
            body = build_base_request_body(
                request,
                reasoning_replay=ReasoningReplayMode.REASONING_CONTENT
                if thinking_enabled
                else ReasoningReplayMode.DISABLED,
            )
        except OpenAIConversionError as exc:
            raise InvalidRequestError(str(exc)) from exc
        return body
