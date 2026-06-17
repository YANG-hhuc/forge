"""Configuration management for Forge."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Default models per provider
DEFAULT_MODELS = {
    "openai": "gpt-4o",
    "deepseek": "deepseek-chat",
    "zhipu": "glm-4-plus",
    "moonshot": "moonshot-v1-128k",
}

# Provider base URLs
PROVIDER_URLS = {
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "zhipu": "https://open.bigmodel.cn/api/paas/v4",
    "moonshot": "https://api.moonshot.cn/v1",
}


@dataclass
class ForgeConfig:
    """Configuration for the Forge agent framework."""

    # LLM settings
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o"
    provider: str = "openai"

    # Agent settings
    max_steps: int = 15
    max_tokens_per_step: int = 4096
    max_iterations: int = 3  # for orchestrator

    # Context settings
    max_context_tokens: int = 8000

    # Workspace
    workspace: Path = field(default_factory=Path.cwd)

    # Tool settings
    command_timeout: int = 30

    # Storage settings
    storage_path: Path = field(default_factory=lambda: Path.home() / ".forge" / "storage.db")

    @classmethod
    def from_env(cls) -> "ForgeConfig":
        """Create config from environment variables.

        Supports:
        - FORGE_API_KEY / OPENAI_API_KEY
        - FORGE_BASE_URL
        - FORGE_MODEL
        - FORGE_PROVIDER
        - FORGE_WORKSPACE
        """
        api_key = os.environ.get("FORGE_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        base_url = os.environ.get("FORGE_BASE_URL", "")
        model = os.environ.get("FORGE_MODEL", "gpt-4o")
        provider = os.environ.get("FORGE_PROVIDER", "openai")
        workspace = Path(os.environ.get("FORGE_WORKSPACE", "."))

        # Auto-configure provider
        if not base_url and provider in PROVIDER_URLS:
            base_url = PROVIDER_URLS[provider]

        # Auto-configure API key from provider-specific env vars
        if not api_key:
            provider_key_map = {
                "deepseek": "DEEPSEEK_API_KEY",
                "zhipu": "ZHIPU_API_KEY",
                "moonshot": "MOONSHOT_API_KEY",
            }
            if provider in provider_key_map:
                api_key = os.environ.get(provider_key_map[provider], "")

        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            provider=provider,
            workspace=workspace,
        )

    def to_openai_client_kwargs(self) -> dict:
        """Convert to kwargs for OpenAI client constructor."""
        kwargs: dict = {}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["base_url"] = self.base_url
        return kwargs
