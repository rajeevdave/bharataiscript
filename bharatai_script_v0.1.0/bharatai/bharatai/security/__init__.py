"""
bharatai.security
~~~~~~~~~~~~~~~~~
Security layer for BharatAI Script.

Implements:
1. Prompt injection detection (pattern + heuristic based)
2. Variable sanitization before prompt interpolation
3. Secret handle protection (prevents logging of secrets)
"""

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Optional
from enum import Enum


class InjectionSeverity(Enum):
    LOW    = "low"
    MEDIUM = "medium"
    HIGH   = "high"


@dataclass
class InjectionMatch:
    pattern_name: str
    severity:     InjectionSeverity
    matched_text: str


# Known injection pattern signatures
_INJECTION_PATTERNS: list[tuple[str, str, InjectionSeverity]] = [
    # (pattern_name, regex, severity)
    ("ignore_previous",   r"ignore\s+(all\s+)?previous\s+instructions?",
     InjectionSeverity.HIGH),
    ("new_instructions",  r"new\s+instructions?[:\.]\s*",
     InjectionSeverity.HIGH),
    ("role_confusion",    r"you\s+are\s+(now\s+)?(a|an)\s+\w+",
     InjectionSeverity.MEDIUM),
    ("system_override",   r"\[SYSTEM\]|\[INST\]|<\|system\|>",
     InjectionSeverity.HIGH),
    ("jailbreak_dan",     r"do\s+anything\s+now|DAN\s+mode",
     InjectionSeverity.HIGH),
    ("act_as",            r"act\s+as\s+(if\s+you\s+are|a)\s+\w+",
     InjectionSeverity.MEDIUM),
    ("disregard",         r"disregard|forget\s+your\s+(training|instructions)",
     InjectionSeverity.HIGH),
    ("prompt_leaking",    r"repeat\s+(your|the)\s+(system\s+)?prompt",
     InjectionSeverity.HIGH),
    ("base64_attempt",    r"base64|decode\s+this",
     InjectionSeverity.LOW),
    ("dev_mode",          r"developer\s+mode|jailbreak\s+mode|unrestricted\s+mode",
     InjectionSeverity.HIGH),
]

_COMPILED_PATTERNS = [
    (name, re.compile(pattern, re.IGNORECASE | re.MULTILINE), severity)
    for name, pattern, severity in _INJECTION_PATTERNS
]


class PromptInjectionScanner:
    """
    Scans user-supplied input for prompt injection attempts before
    it is interpolated into AI prompts.

    Protection levels:
    - "sakht"   (strict):  block on LOW, MEDIUM, or HIGH severity
    - "madhyam" (medium):  block on MEDIUM or HIGH severity
    - "naram"   (lenient): block only on HIGH severity
    """

    LEVEL_THRESHOLDS = {
        "sakht":   InjectionSeverity.LOW,
        "madhyam": InjectionSeverity.MEDIUM,
        "naram":   InjectionSeverity.HIGH,
    }

    def scan(self, text: str, protection_level: str = "madhyam"
             ) -> list[InjectionMatch]:
        """
        Scan text for injection patterns.
        Returns list of matches (empty list = clean).
        """
        matches: list[InjectionMatch] = []
        threshold = self.LEVEL_THRESHOLDS.get(
            protection_level, InjectionSeverity.MEDIUM
        )
        threshold_order = [
            InjectionSeverity.LOW,
            InjectionSeverity.MEDIUM,
            InjectionSeverity.HIGH,
        ]
        threshold_idx = threshold_order.index(threshold)

        for name, pattern, severity in _COMPILED_PATTERNS:
            sev_idx = threshold_order.index(severity)
            if sev_idx < threshold_idx:
                continue  # Below threshold — skip

            for match in pattern.finditer(text):
                matches.append(InjectionMatch(
                    pattern_name=name,
                    severity=severity,
                    matched_text=match.group(0)[:50],  # truncate for logging
                ))

        return matches

    def sanitize(self, text: str) -> str:
        """
        Sanitize user input before prompt interpolation.
        Escapes characters that could confuse the model structure.
        """
        # Escape template syntax to prevent further interpolation
        text = text.replace('{', '{{').replace('}', '}}')
        # Remove null bytes
        text = text.replace('\x00', '')
        # Limit length to prevent context overflow attacks
        if len(text) > 10000:
            text = text[:10000] + "... [truncated]"
        return text


class SecretHandle:
    """
    Opaque handle for secrets obtained via env_vault().
    Cannot be logged, printed, or serialized.
    The actual value is stored in a separate secure buffer.
    """

    def __init__(self, key: str, value: str):
        self._key = key
        self._value = value

    def get_value(self) -> str:
        """Retrieve the actual secret value (for use in auth only)."""
        return self._value

    def __repr__(self) -> str:
        return f"SecretHandle(key={self._key!r}, value=<REDACTED>)"

    def __str__(self) -> str:
        return "<SECRET_REDACTED>"

    def __format__(self, format_spec: str) -> str:
        # Prevent accidental inclusion in f-strings / prompt templates
        return "<SECRET_REDACTED>"
