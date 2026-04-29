from typing import Any
from providers.openai_compat import OpenAIChatTransport
from providers.base import ProviderConfig
from core.anthropic import ReasoningReplayMode, build_base_request_body
from core.anthropic.conversion import OpenAIConversionError
from providers.exceptions import InvalidRequestError


class AzureFoundryMinimaxProvider(OpenAIChatTransport):
    """Azure AI Foundry provider for MiniMax using standard /chat/completions endpoint."""
    
    def __init__(self, config: ProviderConfig):
        super().__init__(
            config,
            provider_name="AZURE_FOUNDRY_MINIMAX",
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
                vision_supported=self._config.supports_vision,
                provider_name="azure_foundry_minimax",
            )
        except OpenAIConversionError as exc:
            raise InvalidRequestError(str(exc)) from exc
        return body
