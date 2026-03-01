"""
bharatai.ai_backend
~~~~~~~~~~~~~~~~~~~~
AI inference backend layer.

Architecture:
- AIBackend: abstract interface
- MockAIBackend: deterministic mock for testing/development
- AnthropicBackend: real Anthropic Claude integration (requires API key)
- BackendRouter: selects backend by provider name

The mock backend generates structured responses that conform to the
requested schema, enabling full end-to-end testing without API keys.
"""

from __future__ import annotations
import json
import re
import time
import random
import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


# ──────────────────────────────────────────────────────────────────────────────
# Data Types
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class InferenceRequest:
    """Structured request to any AI backend."""
    model:         str
    system_prompt: Optional[str]
    user_prompt:   str
    max_tokens:    int
    temperature:   float
    schema_name:   Optional[str]    # hint for mock response generation
    schema_fields: Optional[dict]   # field name → type name
    request_id:    str = field(default_factory=lambda: _gen_id())


@dataclass
class InferenceResponse:
    """Response from any AI backend."""
    request_id:    str
    model:         str
    content:       str             # raw text from model
    parsed:        Optional[dict]  # JSON-parsed content if applicable
    input_tokens:  int
    output_tokens: int
    latency_ms:    float
    cost_usd:      float
    provider:      str
    finish_reason: str = "stop"


def _gen_id() -> str:
    import uuid
    return str(uuid.uuid4())[:8]


# ──────────────────────────────────────────────────────────────────────────────
# Abstract Backend
# ──────────────────────────────────────────────────────────────────────────────

class AIBackend(ABC):
    """Abstract AI inference backend."""

    @abstractmethod
    def infer(self, request: InferenceRequest) -> InferenceResponse:
        """Execute inference synchronously."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...


# ──────────────────────────────────────────────────────────────────────────────
# Mock Backend
# ──────────────────────────────────────────────────────────────────────────────

class MockAIBackend(AIBackend):
    """
    Deterministic mock backend for development and testing.

    Generates schema-conformant JSON responses based on:
    1. Schema field definitions (if provided)
    2. Keywords detected in the prompt
    3. A stable hash of the prompt for determinism

    Simulates realistic token counts and latency.
    """

    # Cost simulation: per 1000 tokens
    _MOCK_COSTS = {
        "claude-opus-4":    {"in": 0.015, "out": 0.075},
        "claude-sonnet-4":  {"in": 0.003, "out": 0.015},
        "claude-haiku-4":   {"in": 0.00025, "out": 0.00125},
        "gpt-4":            {"in": 0.030, "out": 0.060},
        "gpt-3.5-turbo":    {"in": 0.001, "out": 0.002},
    }
    _DEFAULT_COST = {"in": 0.001, "out": 0.002}

    def __init__(self, latency_ms: float = 500.0, fail_rate: float = 0.0):
        """
        Args:
            latency_ms: Simulated inference latency in milliseconds
            fail_rate: Probability [0,1] of simulating a failure
        """
        self._latency_ms = latency_ms
        self._fail_rate = fail_rate

    @property
    def name(self) -> str:
        return "mock"

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        start = time.time()

        # Simulate latency
        time.sleep(self._latency_ms / 1000.0)

        # Simulate failure
        seed = int(hashlib.md5(request.request_id.encode()).hexdigest(), 16)
        rng = random.Random(seed)
        if self._fail_rate > 0 and rng.random() < self._fail_rate:
            raise ConnectionError(f"Mock backend simulated failure for {request.model}")

        # Generate response
        if request.schema_fields:
            content = self._generate_schema_response(
                request.user_prompt, request.schema_name or "Result",
                request.schema_fields, rng
            )
        else:
            content = self._generate_text_response(request.user_prompt, rng)

        latency_ms = (time.time() - start) * 1000

        # Simulate token counts
        input_tokens = max(10, len(request.user_prompt.split()) * 2)
        if request.system_prompt:
            input_tokens += len(request.system_prompt.split()) * 2
        output_tokens = max(5, len(content.split()) * 2)

        cost = self._calculate_cost(request.model, input_tokens, output_tokens)

        return InferenceResponse(
            request_id=request.request_id,
            model=request.model,
            content=content,
            parsed=self._try_parse_json(content),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            cost_usd=cost,
            provider="mock",
        )

    def _generate_schema_response(
        self, prompt: str, schema_name: str,
        fields: dict, rng: random.Random
    ) -> str:
        """Generate a JSON object that conforms to the schema field definitions."""
        result = {}

        prompt_lower = prompt.lower()

        for field_name, field_info in fields.items():
            type_name = field_info.get("type", "Vakya")
            constraints = field_info.get("constraints", {})
            optional = field_info.get("optional", False)

            value = self._generate_field_value(
                field_name, type_name, constraints, prompt_lower, rng
            )
            result[field_name] = value

        return json.dumps(result, ensure_ascii=False, indent=2)

    def _generate_field_value(
        self, name: str, type_name: str,
        constraints: dict, prompt: str, rng: random.Random
    ) -> Any:
        """Generate a plausible value for a schema field."""

        # Handle in_set constraint — always pick from allowed values
        if "in_set" in constraints:
            allowed = list(constraints["in_set"])
            return rng.choice(allowed)

        # Handle in_range constraint
        if "in_range" in constraints:
            lo, hi = constraints["in_range"]
            return round(rng.uniform(lo, hi), 3)

        if type_name in ("Sankhya", "int"):
            return rng.randint(1, 100)

        if type_name in ("Dasha", "float"):
            return round(rng.uniform(0.0, 1.0), 3)

        if type_name == "Bool":
            return rng.choice([True, False])

        if type_name in ("Suchi", "list"):
            min_len = constraints.get("min_length", 1)
            max_len = constraints.get("max_length", 3)
            count = rng.randint(min_len, max_len)
            return [self._generate_text_for_field(name, prompt, rng)
                    for _ in range(count)]

        # Default: string
        return self._generate_text_for_field(name, prompt, rng)

    def _generate_text_for_field(self, name: str, prompt: str,
                                  rng: random.Random) -> str:
        """Generate contextually appropriate text for a named field."""
        templates = {
            "saar": [
                "Yeh vishleshan batata hai ki situation kaafi important hai.",
                "Analysis se pata chala ki primary factors positive hain.",
                "Key findings indicate moderate risk with growth potential.",
                "Shodh ke mutabik, yeh ek promising opportunity hai.",
            ],
            "vishay": [
                "Enterprise AI Strategy",
                "Market Analysis Q1 2026",
                "Risk Assessment Report",
                "Customer Sentiment Analysis",
            ],
            "sandesh": [
                "Operation completed successfully.",
                "Kaarya safaltapoorvak poora hua.",
                "Process executed without errors.",
            ],
            "bhaavana": ["sakaratmak", "nakaratmak", "tatsthra"],
            "mukhya_bindu": [
                "Important insight number one",
                "Doosra pramukh bindu yahan hai",
                "Third key observation",
            ],
            "shrenee": ["contract", "policy", "report", "other"],
            "kaarvaahi": [
                "Review and approve the proposal",
                "Schedule follow-up meeting",
                "Escalate to senior management",
            ],
        }

        # Check if field name has pre-defined templates
        name_lower = name.lower()
        for key, options in templates.items():
            if key in name_lower:
                return rng.choice(options)

        # Generic meaningful text
        generic = [
            f"Automated analysis result for {name}",
            f"Computed value for field {name}",
            f"AI-generated content: {name} assessment complete",
        ]
        return rng.choice(generic)

    def _generate_text_response(self, prompt: str, rng: random.Random) -> str:
        """Generate a plain text response for non-schema inference."""
        responses = [
            "Vishleshan poora hua. Sabhi factors consider kiye gaye hain.",
            "Analysis complete. The requested task has been processed successfully.",
            "Kaarya safaltapoorvak sampann hua.",
            "Processing complete. Results are ready for review.",
        ]
        return rng.choice(responses)

    def _calculate_cost(self, model: str, in_tokens: int,
                         out_tokens: int) -> float:
        costs = self._MOCK_COSTS.get(model, self._DEFAULT_COST)
        return (in_tokens / 1000 * costs["in"] +
                out_tokens / 1000 * costs["out"])

    @staticmethod
    def _try_parse_json(text: str) -> Optional[dict]:
        """Attempt to parse text as JSON, return None on failure."""
        text = text.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            lines = text.split('\n')
            text = '\n'.join(lines[1:-1] if lines[-1] == '```' else lines[1:])
        try:
            result = json.loads(text)
            if isinstance(result, dict):
                return result
        except (json.JSONDecodeError, ValueError):
            pass
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Anthropic Backend (real integration)
# ──────────────────────────────────────────────────────────────────────────────

class AnthropicBackend(AIBackend):
    """
    Real Anthropic Claude backend.
    Requires: ANTHROPIC_API_KEY environment variable.
    Falls back to mock if anthropic package not installed.
    """

    def __init__(self, api_key: Optional[str] = None):
        self._api_key = api_key
        self._client = None
        self._available = False
        self._try_init()

    def _try_init(self) -> None:
        try:
            import anthropic  # type: ignore
            import os
            key = self._api_key or os.environ.get("ANTHROPIC_API_KEY", "")
            if key:
                self._client = anthropic.Anthropic(api_key=key)
                self._available = True
        except ImportError:
            pass

    @property
    def name(self) -> str:
        return "anthropic"

    @property
    def is_available(self) -> bool:
        return self._available

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        if not self._available:
            raise RuntimeError("Anthropic backend not available. "
                               "Install 'anthropic' package and set ANTHROPIC_API_KEY.")
        start = time.time()

        messages = [{"role": "user", "content": request.user_prompt}]
        kwargs: dict = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "messages": messages,
        }
        if request.system_prompt:
            kwargs["system"] = request.system_prompt

        response = self._client.messages.create(**kwargs)  # type: ignore
        latency_ms = (time.time() - start) * 1000
        content = response.content[0].text if response.content else ""

        in_tok = response.usage.input_tokens
        out_tok = response.usage.output_tokens

        # Approximate cost (update with real pricing)
        cost = self._estimate_cost(request.model, in_tok, out_tok)

        return InferenceResponse(
            request_id=request.request_id,
            model=request.model,
            content=content,
            parsed=MockAIBackend._try_parse_json(content),
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cost_usd=cost,
            provider="anthropic",
            finish_reason=response.stop_reason or "stop",
        )

    def _estimate_cost(self, model: str, in_tok: int, out_tok: int) -> float:
        costs = {
            "claude-opus-4":   (0.015, 0.075),
            "claude-sonnet-4": (0.003, 0.015),
            "claude-haiku-4":  (0.00025, 0.00125),
        }
        in_c, out_c = costs.get(model, (0.003, 0.015))
        return (in_tok / 1000 * in_c) + (out_tok / 1000 * out_c)


# ──────────────────────────────────────────────────────────────────────────────
# Backend Router
# ──────────────────────────────────────────────────────────────────────────────

class BackendRouter:
    """
    Routes inference requests to the appropriate backend.
    Falls back to mock if the real backend is unavailable.
    """

    def __init__(self, prefer_mock: bool = False):
        self._mock = MockAIBackend()
        self._anthropic = AnthropicBackend()
        self._prefer_mock = prefer_mock
        self._registry: dict[str, AIBackend] = {
            "mock":      self._mock,
            "anthropic": self._anthropic,
        }

    def route(self, provider: str, request: InferenceRequest) -> InferenceResponse:
        """Route to the named backend, falling back to mock if unavailable."""
        if self._prefer_mock:
            return self._mock.infer(request)

        backend = self._registry.get(provider, self._mock)

        # Check availability for real backends
        if isinstance(backend, AnthropicBackend) and not backend.is_available:
            backend = self._mock

        return backend.infer(request)

    def use_mock(self, latency_ms: float = 100.0) -> None:
        """Switch to mock backend (for testing)."""
        self._prefer_mock = True
        self._mock = MockAIBackend(latency_ms=latency_ms)
        self._registry["mock"] = self._mock
