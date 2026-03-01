"""
bharatai.lexer.tokens
~~~~~~~~~~~~~~~~~~~~~
Token type definitions and Token dataclass.

Token types are partitioned into:
  - Keywords (KW_*): reserved words that cannot be used as identifiers
  - Literals (LIT_*): integer, float, string, boolean
  - Identifiers (IDENT)
  - Operators and punctuation
  - Special tokens (EOF, NEWLINE, etc.)
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

from bharatai.errors import SourceSpan


class TokenType(Enum):
    # ── Keywords: Hindi control flow ─────────────────────────────────────────
    KW_YADI         = auto()   # yadi       → if
    KW_WARNA        = auto()   # warna      → else
    KW_JABTAK       = auto()   # jabtak     → while
    KW_PRATYEK      = auto()   # pratyek    → for each
    KW_MEIN         = auto()   # mein       → in (for-each)
    KW_KARO         = auto()   # karo       → call/do
    KW_WAPAS        = auto()   # wapas      → return
    KW_TODNA        = auto()   # todna      → break
    KW_AGLA         = auto()   # agla       → continue
    KW_MILAAN       = auto()   # milaan     → match
    KW_KAAM         = auto()   # kaam       → function/def
    KW_DENA         = auto()   # dena       → give (yield-like)
    KW_PHENKO       = auto()   # phenko     → throw
    KW_SAMBHAAL     = auto()   # sambhaal   → try
    KW_PAKAD        = auto()   # pakad      → catch
    KW_ANT_MEIN     = auto()   # ant_mein   → finally
    KW_KYA          = auto()   # kya        → as (in catch clause)
    KW_AAO          = auto()   # aao        → import
    KW_SE           = auto()   # se         → from (in import)
    KW_NAAM_STHAN   = auto()   # naam_sthan → namespace
    KW_PRAKAR       = auto()   # prakar     → type declaration (error type)
    KW_MANAV_ANUMODAN = auto() # manav_anumodan → human approval block
    KW_ANUMODAT     = auto()   # anumodat   → on approve
    KW_ASVEEKAR     = auto()   # asveekar   → on reject
    KW_SAMAY_SAMAAPT = auto()  # samay_samaapt → on timeout
    KW_SAMAY_SEEMA  = auto()   # samay_seema → timeout duration
    KW_ASYNC        = auto()   # async      (English, same in both)

    # ── Keywords: English technical constructs ────────────────────────────────
    KW_AGENT        = auto()   # agent
    KW_SCHEMA       = auto()   # schema
    KW_AI           = auto()   # ai
    KW_MCP_TOOL     = auto()   # mcp_tool
    KW_MODEL        = auto()   # model
    KW_PROMPT       = auto()   # prompt
    KW_SYSTEM       = auto()   # system
    KW_PROVIDER     = auto()   # provider
    KW_MAX_TOKENS   = auto()   # max_tokens
    KW_TEMPERATURE  = auto()   # temperature
    KW_TIMEOUT      = auto()   # timeout
    KW_RETRIES      = auto()   # retries
    KW_SCHEMA_OUT   = auto()   # schema_out
    KW_CAPABILITIES = auto()   # capabilities
    KW_TOOLS        = auto()   # tools
    KW_MEMORY       = auto()   # memory
    KW_DELEGATES    = auto()   # delegates
    KW_ON_ERROR     = auto()   # on_error
    KW_ROL          = auto()   # rol
    KW_GOAL         = auto()   # goal
    KW_CHANNEL      = auto()   # channel
    KW_DATA         = auto()   # data
    KW_MESSAGE      = auto()   # message
    KW_URGENCY      = auto()   # urgency
    KW_FALLBACK_MODEL = auto() # fallback_model
    KW_INJECT_PROTECTION = auto() # inject_protection
    KW_COST_LIMIT   = auto()   # cost_limit
    KW_BIND         = auto()   # bind
    KW_RATE_LIMIT   = auto()   # rate_limit
    KW_USING        = auto()   # using (in short-form inference)
    KW_SAFAL        = auto()   # safal  → Ok/success result
    KW_ASAFAL       = auto()   # asafal → Err/failure result
    KW_ENV_VAULT    = auto()   # env_vault
    KW_SAMANAANTAR  = auto()   # samanaantar → parallel

    # ── Type keywords ─────────────────────────────────────────────────────────
    KW_SANKHYA      = auto()   # Sankhya  → Int
    KW_DASHA        = auto()   # Dasha    → Float
    KW_VAKYA        = auto()   # Vakya    → String
    KW_BOOL         = auto()   # Bool
    KW_SUCHI        = auto()   # Suchi    → List<T>
    KW_NAKSHA       = auto()   # Naksha   → Map<K,V>
    KW_VIKALP       = auto()   # Vikalp   → Optional<T>
    KW_PARINAM      = auto()   # Parinam  → Result<T,E>
    KW_KHALI        = auto()   # khali    → null/None

    # ── Literals ─────────────────────────────────────────────────────────────
    LIT_INTEGER     = auto()
    LIT_FLOAT       = auto()
    LIT_STRING      = auto()   # single/double quoted
    LIT_TRIPLESTR   = auto()   # triple-quoted (multiline)
    LIT_SACH        = auto()   # sach  → true
    LIT_JHOOTH      = auto()   # jhooth → false

    # ── Identifiers ──────────────────────────────────────────────────────────
    IDENT           = auto()

    # ── Operators ────────────────────────────────────────────────────────────
    OP_PLUS         = auto()   # +
    OP_MINUS        = auto()   # -
    OP_STAR         = auto()   # *
    OP_SLASH        = auto()   # /
    OP_PERCENT      = auto()   # %
    OP_EQ           = auto()   # ==
    OP_NEQ          = auto()   # !=
    OP_LT           = auto()   # <
    OP_GT           = auto()   # >
    OP_LTE          = auto()   # <=
    OP_GTE          = auto()   # >=
    OP_AND          = auto()   # &&
    OP_OR           = auto()   # ||
    OP_NOT          = auto()   # !
    OP_ASSIGN       = auto()   # =
    OP_INFER        = auto()   # ~~>  (inference operator)
    OP_ARROW        = auto()   # =>   (match arm)
    OP_THIN_ARROW   = auto()   # ->   (return type annotation)
    OP_DOTDOT       = auto()   # ..   (range)
    OP_AT           = auto()   # @    (decorator)

    # ── Punctuation ──────────────────────────────────────────────────────────
    LPAREN          = auto()   # (
    RPAREN          = auto()   # )
    LBRACE          = auto()   # {
    RBRACE          = auto()   # }
    LBRACKET        = auto()   # [
    RBRACKET        = auto()   # ]
    COMMA           = auto()   # ,
    COLON           = auto()   # :
    SEMICOLON       = auto()   # ;
    DOT             = auto()   # .

    # ── Special ───────────────────────────────────────────────────────────────
    NEWLINE         = auto()
    COMMENT         = auto()   # // ...
    EOF             = auto()
    UNDERSCORE      = auto()   # _  (wildcard in match)


# ── Keyword lookup table ──────────────────────────────────────────────────────
# Maps source text → TokenType for all reserved words
KEYWORDS: dict[str, TokenType] = {
    # Hindi keywords
    "yadi":           TokenType.KW_YADI,
    "warna":          TokenType.KW_WARNA,
    "jabtak":         TokenType.KW_JABTAK,
    "pratyek":        TokenType.KW_PRATYEK,
    "mein":           TokenType.KW_MEIN,
    "karo":           TokenType.KW_KARO,
    "wapas":          TokenType.KW_WAPAS,
    "todna":          TokenType.KW_TODNA,
    "agla":           TokenType.KW_AGLA,
    "milaan":         TokenType.KW_MILAAN,
    "kaam":           TokenType.KW_KAAM,
    "dena":           TokenType.KW_DENA,
    "phenko":         TokenType.KW_PHENKO,
    "sambhaal":       TokenType.KW_SAMBHAAL,
    "pakad":          TokenType.KW_PAKAD,
    "ant_mein":       TokenType.KW_ANT_MEIN,
    "kya":            TokenType.KW_KYA,
    "aao":            TokenType.KW_AAO,
    "se":             TokenType.KW_SE,
    "naam_sthan":     TokenType.KW_NAAM_STHAN,
    "prakar":         TokenType.KW_PRAKAR,
    "manav_anumodan": TokenType.KW_MANAV_ANUMODAN,
    "anumodat":       TokenType.KW_ANUMODAT,
    "asveekar":       TokenType.KW_ASVEEKAR,
    "samay_samaapt":  TokenType.KW_SAMAY_SAMAAPT,
    "samay_seema":    TokenType.KW_SAMAY_SEEMA,
    "async":          TokenType.KW_ASYNC,
    "samanaantar":    TokenType.KW_SAMANAANTAR,

    # English technical keywords
    "agent":            TokenType.KW_AGENT,
    "schema":           TokenType.KW_SCHEMA,
    "ai":               TokenType.KW_AI,
    "mcp_tool":         TokenType.KW_MCP_TOOL,
    "model":            TokenType.KW_MODEL,
    "prompt":           TokenType.KW_PROMPT,
    "system":           TokenType.KW_SYSTEM,
    "provider":         TokenType.KW_PROVIDER,
    "max_tokens":       TokenType.KW_MAX_TOKENS,
    "temperature":      TokenType.KW_TEMPERATURE,
    "timeout":          TokenType.KW_TIMEOUT,
    "retries":          TokenType.KW_RETRIES,
    "schema_out":       TokenType.KW_SCHEMA_OUT,
    "capabilities":     TokenType.KW_CAPABILITIES,
    "tools":            TokenType.KW_TOOLS,
    "memory":           TokenType.KW_MEMORY,
    "delegates":        TokenType.KW_DELEGATES,
    "on_error":         TokenType.KW_ON_ERROR,
    "rol":              TokenType.KW_ROL,
    "goal":             TokenType.KW_GOAL,
    "channel":          TokenType.KW_CHANNEL,
    "data":             TokenType.KW_DATA,
    "message":          TokenType.KW_MESSAGE,
    "urgency":          TokenType.KW_URGENCY,
    "fallback_model":   TokenType.KW_FALLBACK_MODEL,
    "inject_protection":TokenType.KW_INJECT_PROTECTION,
    "cost_limit":       TokenType.KW_COST_LIMIT,
    "bind":             TokenType.KW_BIND,
    "rate_limit":       TokenType.KW_RATE_LIMIT,
    "using":            TokenType.KW_USING,
    "safal":            TokenType.KW_SAFAL,
    "asafal":           TokenType.KW_ASAFAL,
    "env_vault":        TokenType.KW_ENV_VAULT,

    # Type keywords
    "Sankhya":  TokenType.KW_SANKHYA,
    "Dasha":    TokenType.KW_DASHA,
    "Vakya":    TokenType.KW_VAKYA,
    "Bool":     TokenType.KW_BOOL,
    "Suchi":    TokenType.KW_SUCHI,
    "Naksha":   TokenType.KW_NAKSHA,
    "Vikalp":   TokenType.KW_VIKALP,
    "Parinam":  TokenType.KW_PARINAM,
    "khali":    TokenType.KW_KHALI,

    # Boolean literals
    "sach":   TokenType.LIT_SACH,
    "jhooth": TokenType.LIT_JHOOTH,
}


@dataclass(frozen=True)
class Token:
    """
    Immutable token produced by the lexer.

    `value` is the raw source text for most tokens.
    For LIT_INTEGER / LIT_FLOAT, value is the Python-coerced numeric value.
    For LIT_STRING / LIT_TRIPLESTR, value is the unescaped string content.
    """
    type: TokenType
    value: Any
    span: SourceSpan

    def __repr__(self) -> str:
        return f"Token({self.type.name}, {self.value!r}, {self.span})"

    @property
    def is_keyword(self) -> bool:
        return self.type.name.startswith("KW_")

    @property
    def is_literal(self) -> bool:
        return self.type.name.startswith("LIT_")

    @property
    def is_type_keyword(self) -> bool:
        return self.type in {
            TokenType.KW_SANKHYA, TokenType.KW_DASHA,
            TokenType.KW_VAKYA, TokenType.KW_BOOL,
            TokenType.KW_SUCHI, TokenType.KW_NAKSHA,
            TokenType.KW_VIKALP, TokenType.KW_PARINAM,
        }
