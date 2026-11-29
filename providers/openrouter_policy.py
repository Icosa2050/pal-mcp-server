"""Opt-in OpenRouter request controls, independent of transport and routing."""

import json
import logging
import math
from pathlib import Path
from threading import Lock
from typing import Any

from .shared import ModelCapabilities


class OpenRouterPolicyError(RuntimeError):
    """A completed but unusable answer, or exhausted budget; never retry."""


class OpenRouterRequestPolicy:
    """Load and validate controls once when the provider starts."""

    EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")

    def __init__(self, path: str):
        config = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("OpenRouter policy must be a JSON object")
        self.timeout = config.get("timeout_seconds")
        self.attempts = config.get("max_attempts")
        self.output_limit = config.get("max_output_tokens")
        self.default_effort = config.get("default_thinking_mode")
        self.models = config.get("models")
        if (
            type(self.timeout) not in (int, float)
            or not math.isfinite(self.timeout)
            or not 0 < self.timeout <= 900
            or type(self.attempts) is not int
            or not 1 <= self.attempts <= 2
            or type(self.output_limit) is not int
            or self.output_limit <= 0
        ):
            raise ValueError("OpenRouter policy requires timeout <=900s, 1-2 attempts, and a positive output cap")
        if self.default_effort not in self.EFFORTS:
            raise ValueError("Invalid OpenRouter policy default_thinking_mode")
        if not isinstance(self.models, dict):
            raise ValueError("OpenRouter policy models must be an object")
        for model, policy in self.models.items():
            if not isinstance(policy, dict):
                raise ValueError(f"Invalid OpenRouter model policy for {model}")
            supported = policy.get("supported_efforts")
            if not isinstance(supported, list) or any(e not in self.EFFORTS for e in supported):
                raise ValueError(f"Invalid supported reasoning efforts for {model}")
            if type(policy.get("omit_temperature", False)) is not bool:
                raise ValueError(f"Invalid omit_temperature for {model}")
        self._warned_models: set[str] = set()
        self._warning_lock = Lock()

    def model_policy(self, model: str, *, warn_missing: bool = True) -> dict[str, Any] | None:
        """Match canonical names and variants; optionally warn once at the request boundary."""
        base = model.split("@", 1)[0].split(":", 1)[0]
        policy = self.models.get(base)
        if policy is None and warn_missing:
            with self._warning_lock:
                should_warn = base not in self._warned_models
                self._warned_models.add(base)
            if should_warn:
                logging.warning("No OpenRouter request policy for %s; using standard behavior", base)
        return policy

    def prepare(
        self,
        params: dict[str, Any],
        capabilities: ModelCapabilities | None,
        thinking_mode: str | None,
        max_output_tokens: int | None,
    ) -> bool:
        """Apply controls to known models; return whether this request is governed."""
        policy = self.model_policy(params["model"])
        if policy is None:
            return False
        if capabilities and capabilities.use_openai_response_api:
            raise ValueError("OpenRouter request policy supports chat/completions only")
        requested = thinking_mode or self.default_effort
        if requested not in self.EFFORTS:
            raise ValueError(f"Unsupported thinking mode: {requested}")
        supported = policy["supported_efforts"]
        if supported:
            ranked = sorted(supported, key=self.EFFORTS.index)
            effort = next((e for e in ranked if self.EFFORTS.index(e) >= self.EFFORTS.index(requested)), ranked[-1])
            reasoning = {"effort": effort}
        else:
            reasoning = {"enabled": True}
        if max_output_tokens is not None and (type(max_output_tokens) is not int or max_output_tokens <= 0):
            raise ValueError("OpenRouter max_output_tokens must be a positive integer")
        params["max_tokens"] = min(
            max_output_tokens or self.output_limit,
            self.output_limit,
            capabilities.max_output_tokens if capabilities and capabilities.max_output_tokens else self.output_limit,
        )
        if policy.get("omit_temperature", False):
            params.pop("temperature", None)
        # Do not import routing snapshots. These privacy requirements are always applied last.
        params["extra_body"] = {
            "reasoning": reasoning,
            "provider": {"zdr": True, "data_collection": "deny", "require_parameters": True},
        }
        return True

    @staticmethod
    def validate_response(response: Any) -> None:
        """Reject unusable billed answers without paying for another attempt."""
        if not response.choices:
            raise OpenRouterPolicyError("OpenRouter returned no answer")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise OpenRouterPolicyError("OpenRouter output limit reached; answer is incomplete")
        if not choice.message.content or not choice.message.content.strip():
            raise OpenRouterPolicyError("OpenRouter returned no visible answer; answer is incomplete")
