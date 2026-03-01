"""
bharatai.errors
~~~~~~~~~~~~~~~
Typed exception hierarchy for BharatAI Script.

All errors carry source location (span) for precise diagnostics.
Production systems should catch BASError and inspect error_code
for programmatic handling.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum, auto


# ──────────────────────────────────────────────────────────────────────────────
# Source Location
# ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SourceSpan:
    """Immutable source location attached to every AST node and error."""
    filename: str
    line_start: int
    col_start: int
    line_end: int
    col_end: int

    def __str__(self) -> str:
        return f"{self.filename}:{self.line_start}:{self.col_start}"

    @classmethod
    def unknown(cls, filename: str = "<unknown>") -> "SourceSpan":
        return cls(filename=filename, line_start=0, col_start=0,
                   line_end=0, col_end=0)

    def merge(self, other: "SourceSpan") -> "SourceSpan":
        """Merge two spans to cover both."""
        return SourceSpan(
            filename=self.filename,
            line_start=min(self.line_start, other.line_start),
            col_start=min(self.col_start, other.col_start),
            line_end=max(self.line_end, other.line_end),
            col_end=max(self.col_end, other.col_end),
        )


# ──────────────────────────────────────────────────────────────────────────────
# Error Codes
# ──────────────────────────────────────────────────────────────────────────────

class ErrorCode(Enum):
    # Lexer errors (1xxx)
    UNEXPECTED_CHARACTER    = 1001
    UNTERMINATED_STRING     = 1002
    INVALID_NUMBER          = 1003
    INVALID_ESCAPE_SEQUENCE = 1004

    # Parse errors (2xxx)
    UNEXPECTED_TOKEN        = 2001
    MISSING_TOKEN           = 2002
    INVALID_SYNTAX          = 2003
    UNTERMINATED_BLOCK      = 2004

    # Semantic / name resolution errors (3xxx)
    UNDEFINED_SYMBOL        = 3001
    DUPLICATE_SYMBOL        = 3002
    UNDEFINED_SCHEMA        = 3003
    UNDEFINED_AGENT         = 3004
    CIRCULAR_DEPENDENCY     = 3005

    # Type errors (4xxx)
    TYPE_MISMATCH           = 4001
    INVALID_TYPE_ANNOTATION = 4002
    SCHEMA_FIELD_MISSING    = 4003
    SCHEMA_CONSTRAINT_VIOLATED = 4004

    # Runtime errors (5xxx)
    INFERENCE_FAILED        = 5001
    SCHEMA_VALIDATION_FAILED = 5002
    AGENT_TIMEOUT           = 5003
    AGENT_FAILURE           = 5004
    APPROVAL_TIMEOUT        = 5005
    APPROVAL_REJECTED       = 5006
    TOOL_ERROR              = 5007
    COST_LIMIT_EXCEEDED     = 5008
    BUDGET_EXCEEDED         = 5009

    # Security errors (6xxx)
    PROMPT_INJECTION_DETECTED  = 6001
    UNAUTHORIZED_CAPABILITY    = 6002
    SECRET_LEAK_ATTEMPT        = 6003


# ──────────────────────────────────────────────────────────────────────────────
# Base Exception
# ──────────────────────────────────────────────────────────────────────────────

class BASError(Exception):
    """Base class for all BharatAI Script errors."""

    def __init__(
        self,
        message: str,
        error_code: ErrorCode,
        span: Optional[SourceSpan] = None,
        hint: Optional[str] = None,
    ):
        self.message = message
        self.error_code = error_code
        self.span = span
        self.hint = hint
        super().__init__(self._format())

    def _format(self) -> str:
        parts = []
        if self.span:
            parts.append(f"[{self.span}]")
        parts.append(f"[{self.error_code.name}]")
        parts.append(self.message)
        if self.hint:
            parts.append(f"\n  Hint: {self.hint}")
        return " ".join(parts)

    @property
    def category(self) -> str:
        code_val = self.error_code.value
        if code_val < 2000:  return "LexerError"
        if code_val < 3000:  return "ParseError"
        if code_val < 4000:  return "NameError"
        if code_val < 5000:  return "TypeError"
        if code_val < 6000:  return "RuntimeError"
        return "SecurityError"


# ──────────────────────────────────────────────────────────────────────────────
# Lexer Errors
# ──────────────────────────────────────────────────────────────────────────────

class LexerError(BASError):
    pass

class UnexpectedCharacterError(LexerError):
    def __init__(self, char: str, span: SourceSpan):
        super().__init__(
            message=f"Unexpected character: {repr(char)}",
            error_code=ErrorCode.UNEXPECTED_CHARACTER,
            span=span,
            hint="Check for typos or invalid Unicode characters in your script.",
        )

class UnterminatedStringError(LexerError):
    def __init__(self, span: SourceSpan):
        super().__init__(
            message="Unterminated string literal",
            error_code=ErrorCode.UNTERMINATED_STRING,
            span=span,
            hint='Ensure every string has a closing quote. Multi-line strings use triple quotes: """..."""',
        )


# ──────────────────────────────────────────────────────────────────────────────
# Parse Errors
# ──────────────────────────────────────────────────────────────────────────────

class ParseError(BASError):
    pass

class UnexpectedTokenError(ParseError):
    def __init__(self, found: str, expected: str, span: SourceSpan):
        super().__init__(
            message=f"Unexpected token '{found}', expected {expected}",
            error_code=ErrorCode.UNEXPECTED_TOKEN,
            span=span,
        )

class MissingTokenError(ParseError):
    def __init__(self, expected: str, span: SourceSpan):
        super().__init__(
            message=f"Missing expected token: {expected}",
            error_code=ErrorCode.MISSING_TOKEN,
            span=span,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Semantic Errors
# ──────────────────────────────────────────────────────────────────────────────

class SemanticError(BASError):
    pass

class UndefinedSymbolError(SemanticError):
    def __init__(self, name: str, span: SourceSpan):
        super().__init__(
            message=f"Undefined symbol: '{name}'",
            error_code=ErrorCode.UNDEFINED_SYMBOL,
            span=span,
            hint=f"Did you forget to declare '{name}'? Check imports and schema declarations.",
        )

class DuplicateSymbolError(SemanticError):
    def __init__(self, name: str, span: SourceSpan):
        super().__init__(
            message=f"Symbol already defined: '{name}'",
            error_code=ErrorCode.DUPLICATE_SYMBOL,
            span=span,
        )

class UndefinedSchemaError(SemanticError):
    def __init__(self, name: str, span: SourceSpan):
        super().__init__(
            message=f"Undefined schema: '{name}'",
            error_code=ErrorCode.UNDEFINED_SCHEMA,
            span=span,
            hint=f"Declare schema {name} {{ ... }} before referencing it.",
        )


# ──────────────────────────────────────────────────────────────────────────────
# Runtime Errors
# ──────────────────────────────────────────────────────────────────────────────

class RuntimeError_(BASError):
    """Base runtime error. Named with _ suffix to avoid shadowing Python builtins."""
    pass

class InferenceFailedError(RuntimeError_):
    def __init__(self, model: str, reason: str, span: Optional[SourceSpan] = None):
        super().__init__(
            message=f"AI inference failed (model={model}): {reason}",
            error_code=ErrorCode.INFERENCE_FAILED,
            span=span,
        )

class SchemaValidationFailedError(RuntimeError_):
    def __init__(self, schema_name: str, violations: list[str],
                 span: Optional[SourceSpan] = None):
        viol_str = "; ".join(violations)
        super().__init__(
            message=f"Schema validation failed for '{schema_name}': {viol_str}",
            error_code=ErrorCode.SCHEMA_VALIDATION_FAILED,
            span=span,
        )

class AgentTimeoutError(RuntimeError_):
    def __init__(self, agent_name: str, timeout_s: float,
                 span: Optional[SourceSpan] = None):
        super().__init__(
            message=f"Agent '{agent_name}' timed out after {timeout_s}s",
            error_code=ErrorCode.AGENT_TIMEOUT,
            span=span,
        )

class ApprovalTimeoutError(RuntimeError_):
    def __init__(self, approval_name: str, span: Optional[SourceSpan] = None):
        super().__init__(
            message=f"Human approval '{approval_name}' timed out",
            error_code=ErrorCode.APPROVAL_TIMEOUT,
            span=span,
        )

class ApprovalRejectedError(RuntimeError_):
    def __init__(self, approval_name: str, reason: str = "",
                 span: Optional[SourceSpan] = None):
        msg = f"Human approval '{approval_name}' was rejected"
        if reason:
            msg += f": {reason}"
        super().__init__(
            message=msg,
            error_code=ErrorCode.APPROVAL_REJECTED,
            span=span,
        )

class CostLimitExceededError(RuntimeError_):
    def __init__(self, block_name: str, limit: float, actual: float,
                 span: Optional[SourceSpan] = None):
        super().__init__(
            message=(f"Cost limit exceeded in '{block_name}': "
                     f"limit=${limit:.4f}, estimated=${actual:.4f}"),
            error_code=ErrorCode.COST_LIMIT_EXCEEDED,
            span=span,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Security Errors
# ──────────────────────────────────────────────────────────────────────────────

class SecurityError(BASError):
    pass

class PromptInjectionDetectedError(SecurityError):
    def __init__(self, pattern: str, block_name: str,
                 span: Optional[SourceSpan] = None):
        super().__init__(
            message=(f"Prompt injection detected in block '{block_name}': "
                     f"matched pattern '{pattern}'"),
            error_code=ErrorCode.PROMPT_INJECTION_DETECTED,
            span=span,
            hint="Review bound variables for adversarial content.",
        )
