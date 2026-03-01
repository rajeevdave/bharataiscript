"""
bharatai.compiler.pipeline
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Orchestrates the full compilation pipeline:
  Source → Lexer → Parser → Resolver → SchemaRegistry → Program

Usage:
    pipeline = CompilerPipeline()
    result = pipeline.compile(source, filename)
    # result.program is ready for interpretation
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

from bharatai.lexer import Lexer
from bharatai.parser import Parser
from bharatai.compiler.resolver import Resolver
from bharatai.compiler.schema_validator import SchemaRegistry
from bharatai.ast_nodes import Program
from bharatai.errors import BASError, SemanticError


@dataclass
class CompileResult:
    program:         Optional[Program]
    schema_registry: SchemaRegistry
    errors:          list[BASError] = field(default_factory=list)
    warnings:        list[str]      = field(default_factory=list)

    @property
    def success(self) -> bool:
        return len(self.errors) == 0 and self.program is not None


class CompilerPipeline:
    """
    Full compiler pipeline.
    Returns a CompileResult with either a valid program or a list of errors.
    """

    def compile(self, source: str, filename: str = "<unknown>") -> CompileResult:
        schema_registry = SchemaRegistry()
        errors: list[BASError] = []

        # ── Pass 1: Lexical analysis ──────────────────────────────────────────
        try:
            lexer = Lexer(source, filename)
            tokens = lexer.tokenize()
        except BASError as e:
            return CompileResult(
                program=None,
                schema_registry=schema_registry,
                errors=[e],
            )

        # ── Pass 2: Parsing ───────────────────────────────────────────────────
        try:
            parser = Parser(tokens, filename)
            program = parser.parse()
        except BASError as e:
            return CompileResult(
                program=None,
                schema_registry=schema_registry,
                errors=[e],
            )

        # ── Pass 3: Name resolution ────────────────────────────────────────────
        resolver = Resolver(filename)
        resolver.resolve(program)
        errors.extend(resolver.errors)

        if errors:
            return CompileResult(
                program=None,
                schema_registry=schema_registry,
                errors=errors,
            )

        return CompileResult(
            program=program,
            schema_registry=schema_registry,
            errors=[],
        )
