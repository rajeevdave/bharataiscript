"""
bharatai.lexer.lexer
~~~~~~~~~~~~~~~~~~~~
Hand-written lexer for BharatAI Script.

Design principles:
- Single-pass, character-at-a-time scanning
- Precise source location tracking (line + column)
- Never silently drops errors — all errors are typed exceptions
- No regex-based tokenization (for portability and control)
- Supports Unicode identifiers for Hindi variable names
"""

from __future__ import annotations
from typing import Iterator
from bharatai.errors import SourceSpan, UnexpectedCharacterError, UnterminatedStringError
from bharatai.lexer.tokens import Token, TokenType, KEYWORDS


class Lexer:
    """
    Converts BharatAI Script source text into a flat stream of Tokens.

    Usage:
        lexer = Lexer(source_text, filename="script.bai")
        tokens = list(lexer.tokenize())

    The lexer tracks line/column positions for every token, enabling
    precise error messages pointing to the exact source location.
    """

    def __init__(self, source: str, filename: str = "<unknown>"):
        self._source = source
        self._filename = filename
        self._pos = 0          # current character index
        self._line = 1         # current line (1-indexed)
        self._col = 1          # current column (1-indexed)
        self._tokens: list[Token] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def tokenize(self) -> list[Token]:
        """Tokenize the entire source. Returns all tokens including EOF."""
        tokens: list[Token] = []
        while True:
            tok = self._next_token()
            if tok.type != TokenType.COMMENT:  # strip comments from stream
                tokens.append(tok)
            if tok.type == TokenType.EOF:
                break
        return tokens

    # ── Internal scanning ────────────────────────────────────────────────────

    def _next_token(self) -> Token:
        self._skip_whitespace()

        if self._at_end():
            return self._make_token(TokenType.EOF, "")

        start_line = self._line
        start_col = self._col
        ch = self._current()

        # ── Comments ─────────────────────────────────────────────────────────
        if ch == '/' and self._peek_next() == '/':
            return self._scan_line_comment(start_line, start_col)

        # ── String literals ───────────────────────────────────────────────────
        if ch == '"':
            if self._source[self._pos:self._pos+3] == '"""':
                return self._scan_triple_string(start_line, start_col)
            return self._scan_string(start_line, start_col)
        if ch == "'":
            return self._scan_string(start_line, start_col, quote="'")

        # ── Numeric literals ──────────────────────────────────────────────────
        if ch.isdigit():
            return self._scan_number(start_line, start_col)

        # ── Identifiers and keywords ──────────────────────────────────────────
        if self._is_ident_start(ch):
            return self._scan_ident_or_keyword(start_line, start_col)

        # ── Operators and punctuation ─────────────────────────────────────────
        return self._scan_operator_or_punct(start_line, start_col)

    def _scan_line_comment(self, sl: int, sc: int) -> Token:
        start = self._pos
        while not self._at_end() and self._current() != '\n':
            self._advance()
        text = self._source[start:self._pos]
        span = self._span(sl, sc)
        return Token(TokenType.COMMENT, text, span)

    def _scan_string(self, sl: int, sc: int, quote: str = '"') -> Token:
        self._advance()  # consume opening quote
        chars: list[str] = []
        while True:
            if self._at_end():
                raise UnterminatedStringError(self._span(sl, sc))
            ch = self._current()
            if ch == quote:
                self._advance()  # consume closing quote
                break
            if ch == '\\':
                chars.append(self._scan_escape())
            else:
                if ch == '\n':
                    raise UnterminatedStringError(self._span(sl, sc))
                chars.append(ch)
                self._advance()
        return Token(TokenType.LIT_STRING, ''.join(chars), self._span(sl, sc))

    def _scan_triple_string(self, sl: int, sc: int) -> Token:
        self._advance(); self._advance(); self._advance()  # consume """
        chars: list[str] = []
        while True:
            if self._at_end():
                raise UnterminatedStringError(self._span(sl, sc))
            if self._source[self._pos:self._pos+3] == '"""':
                self._advance(); self._advance(); self._advance()
                break
            ch = self._current()
            if ch == '\\':
                chars.append(self._scan_escape())
            else:
                chars.append(ch)
                self._advance()
        # Strip leading/trailing newline if present (common convention)
        content = ''.join(chars)
        if content.startswith('\n'):
            content = content[1:]
        if content.endswith('\n'):
            content = content[:-1]
        return Token(TokenType.LIT_TRIPLESTR, content, self._span(sl, sc))

    def _scan_escape(self) -> str:
        self._advance()  # consume backslash
        if self._at_end():
            return '\\'
        ch = self._current()
        self._advance()
        escape_map = {
            'n': '\n', 't': '\t', 'r': '\r',
            '\\': '\\', '"': '"', "'": "'",
            '{': '{', '}': '}',
        }
        return escape_map.get(ch, '\\' + ch)

    def _scan_number(self, sl: int, sc: int) -> Token:
        start = self._pos
        is_float = False
        while not self._at_end() and self._current().isdigit():
            self._advance()
        if not self._at_end() and self._current() == '.' and self._peek_next().isdigit():
            is_float = True
            self._advance()  # consume '.'
            while not self._at_end() and self._current().isdigit():
                self._advance()
        text = self._source[start:self._pos]
        value = float(text) if is_float else int(text)
        tok_type = TokenType.LIT_FLOAT if is_float else TokenType.LIT_INTEGER
        return Token(tok_type, value, self._span(sl, sc))

    def _scan_ident_or_keyword(self, sl: int, sc: int) -> Token:
        start = self._pos
        while not self._at_end() and self._is_ident_continue(self._current()):
            self._advance()
        text = self._source[start:self._pos]

        # Special case: _ alone is wildcard, not an identifier
        if text == '_':
            return Token(TokenType.UNDERSCORE, text, self._span(sl, sc))

        tok_type = KEYWORDS.get(text, TokenType.IDENT)
        return Token(tok_type, text, self._span(sl, sc))

    def _scan_operator_or_punct(self, sl: int, sc: int) -> Token:
        ch = self._current()
        self._advance()

        # Two- and three-character operators need look-ahead
        nxt = self._current() if not self._at_end() else ''

        # ~~> inference operator (ch already consumed above)
        if ch == '~' and nxt == '~' and self._peek_ahead(1) == '>':
            self._advance(); self._advance()  # consume second ~ and >
            return Token(TokenType.OP_INFER, '~~>', self._span(sl, sc))

        # => match arm
        if ch == '=' and nxt == '>':
            self._advance()
            return Token(TokenType.OP_ARROW, '=>', self._span(sl, sc))

        # -> return type
        if ch == '-' and nxt == '>':
            self._advance()
            return Token(TokenType.OP_THIN_ARROW, '->', self._span(sl, sc))

        # == equality
        if ch == '=' and nxt == '=':
            self._advance()
            return Token(TokenType.OP_EQ, '==', self._span(sl, sc))

        # != not-equal
        if ch == '!' and nxt == '=':
            self._advance()
            return Token(TokenType.OP_NEQ, '!=', self._span(sl, sc))

        # <= less-equal
        if ch == '<' and nxt == '=':
            self._advance()
            return Token(TokenType.OP_LTE, '<=', self._span(sl, sc))

        # >= greater-equal
        if ch == '>' and nxt == '=':
            self._advance()
            return Token(TokenType.OP_GTE, '>=', self._span(sl, sc))

        # && logical and
        if ch == '&' and nxt == '&':
            self._advance()
            return Token(TokenType.OP_AND, '&&', self._span(sl, sc))

        # || logical or
        if ch == '|' and nxt == '|':
            self._advance()
            return Token(TokenType.OP_OR, '||', self._span(sl, sc))

        # .. range
        if ch == '.' and nxt == '.':
            self._advance()
            return Token(TokenType.OP_DOTDOT, '..', self._span(sl, sc))

        # Single-character tokens
        single: dict[str, TokenType] = {
            '+': TokenType.OP_PLUS,
            '-': TokenType.OP_MINUS,
            '*': TokenType.OP_STAR,
            '/': TokenType.OP_SLASH,
            '%': TokenType.OP_PERCENT,
            '<': TokenType.OP_LT,
            '>': TokenType.OP_GT,
            '!': TokenType.OP_NOT,
            '=': TokenType.OP_ASSIGN,
            '@': TokenType.OP_AT,
            '(': TokenType.LPAREN,
            ')': TokenType.RPAREN,
            '{': TokenType.LBRACE,
            '}': TokenType.RBRACE,
            '[': TokenType.LBRACKET,
            ']': TokenType.RBRACKET,
            ',': TokenType.COMMA,
            ':': TokenType.COLON,
            ';': TokenType.SEMICOLON,
            '.': TokenType.DOT,
            '\n': TokenType.NEWLINE,
        }

        if ch in single:
            return Token(single[ch], ch, self._span(sl, sc))

        raise UnexpectedCharacterError(ch, self._span(sl, sc))

    # ── Character utilities ───────────────────────────────────────────────────

    def _current(self) -> str:
        return self._source[self._pos] if not self._at_end() else ''

    def _peek_next(self) -> str:
        pos = self._pos + 1
        return self._source[pos] if pos < len(self._source) else ''

    def _peek_ahead(self, n: int) -> str:
        pos = self._pos + n
        return self._source[pos] if pos < len(self._source) else ''

    def _advance(self) -> str:
        ch = self._source[self._pos]
        self._pos += 1
        if ch == '\n':
            self._line += 1
            self._col = 1
        else:
            self._col += 1
        return ch

    def _at_end(self) -> bool:
        return self._pos >= len(self._source)

    def _skip_whitespace(self) -> None:
        while not self._at_end():
            ch = self._current()
            if ch in (' ', '\t', '\r'):
                self._advance()
            else:
                break

    def _is_ident_start(self, ch: str) -> bool:
        # Allow ASCII letters, underscore, and Unicode (for Hindi identifiers)
        return ch.isalpha() or ch == '_' or (ord(ch) > 127)

    def _is_ident_continue(self, ch: str) -> bool:
        return ch.isalnum() or ch in ('_',) or (ord(ch) > 127)

    def _span(self, start_line: int, start_col: int) -> SourceSpan:
        return SourceSpan(
            filename=self._filename,
            line_start=start_line,
            col_start=start_col,
            line_end=self._line,
            col_end=self._col,
        )

    def _make_token(self, tok_type: TokenType, value: str) -> Token:
        span = SourceSpan(self._filename, self._line, self._col,
                          self._line, self._col)
        return Token(tok_type, value, span)
