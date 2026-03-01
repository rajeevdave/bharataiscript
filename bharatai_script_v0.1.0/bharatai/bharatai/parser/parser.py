"""
bharatai.parser.parser
~~~~~~~~~~~~~~~~~~~~~~
Recursive descent parser for BharatAI Script.

Design:
- Single-pass, predictive (LL(k)) parser
- No backtracking — every production is chosen by look-ahead
- All parse methods return typed AST nodes
- Detailed error messages with source location
- Newline tokens are consumed silently (BAS uses braces, not indent)
"""

from __future__ import annotations
from typing import Optional, Callable, Any

from bharatai.lexer.tokens import Token, TokenType
from bharatai.errors import (
    SourceSpan, UnexpectedTokenError, MissingTokenError, ParseError
)
from bharatai.ast_nodes import (
    Program, ImportDecl, SchemaDecl, SchemaField, Constraint, ConstraintKind,
    AgentDecl, Capability, ToolRef, MemoryConfig, ErrorHandlerEntry,
    MCPToolDecl, FunctionDecl, Param, Block, Stmt, ExprStmt, AssignStmt,
    ReturnStmt, ThrowStmt, BreakStmt, ContinueStmt,
    IfStmt, WhileStmt, ForEachStmt, MatchStmt, MatchArm,
    TryCatchStmt, AIBlockStmt, ApprovalBlockStmt, ApprovalChannel,
    Decorator,
    Expr, IntLiteral, FloatLiteral, StringLiteral, BoolLiteral, NullLiteral,
    Identifier, BinaryOp, UnaryOp, CallExpr, MethodCallExpr, FieldAccessExpr,
    IndexExpr, ListLiteral, MapLiteral, InferenceExpr, EnvVaultExpr,
    SafalExpr, AsafalExpr, ParallelExpr,
    SimpleType, GenericType, OptionalType, TypeExpr,
)


class Parser:
    """
    Recursive descent parser.

    Usage:
        tokens = Lexer(source, filename).tokenize()
        parser = Parser(tokens, filename)
        ast = parser.parse()
    """

    def __init__(self, tokens: list[Token], filename: str = "<unknown>"):
        # Filter newlines for cleaner parsing — BAS uses braces for structure
        self._tokens = [t for t in tokens if t.type != TokenType.NEWLINE]
        self._pos = 0
        self._filename = filename

    # ── Public API ────────────────────────────────────────────────────────────

    def parse(self) -> Program:
        imports:   list[ImportDecl]  = []
        schemas:   list[SchemaDecl]  = []
        agents:    list[AgentDecl]   = []
        mcp_tools: list[MCPToolDecl] = []
        functions: list[FunctionDecl] = []

        span_start = self._current().span

        while not self._at_end():
            if self._check(TokenType.KW_AAO):
                imports.append(self._parse_import())
            elif self._check(TokenType.KW_SCHEMA):
                schemas.append(self._parse_schema())
            elif self._check(TokenType.KW_AGENT):
                agents.append(self._parse_agent())
            elif self._check(TokenType.KW_MCP_TOOL):
                mcp_tools.append(self._parse_mcp_tool())
            elif self._check(TokenType.KW_KAAM) or self._check(TokenType.KW_ASYNC):
                functions.append(self._parse_function())
            elif self._check(TokenType.KW_PRAKAR):
                # Error type declarations — currently parsed but not fully typed
                self._parse_error_type_decl()
            else:
                tok = self._current()
                raise UnexpectedTokenError(
                    str(tok.value),
                    "top-level declaration (schema, agent, kaam, aao, mcp_tool)",
                    tok.span,
                )

        span = span_start.merge(self._current().span)
        return Program(
            span=span,
            imports=imports,
            schemas=schemas,
            agents=agents,
            mcp_tools=mcp_tools,
            functions=functions,
        )

    # ── Import ────────────────────────────────────────────────────────────────

    def _parse_import(self) -> ImportDecl:
        span = self._expect(TokenType.KW_AAO).span
        names = [self._expect(TokenType.IDENT).value]
        while self._match(TokenType.COMMA):
            names.append(self._expect(TokenType.IDENT).value)
        self._expect(TokenType.KW_SE)
        self._expect(TokenType.KW_NAAM_STHAN)
        ns_tok = self._expect(TokenType.LIT_STRING)
        return ImportDecl(span=span, names=names, namespace=ns_tok.value)

    # ── Schema ────────────────────────────────────────────────────────────────

    def _parse_schema(self) -> SchemaDecl:
        span = self._expect(TokenType.KW_SCHEMA).span
        name = self._expect(TokenType.IDENT).value
        self._expect(TokenType.LBRACE)
        fields: list[SchemaField] = []
        while not self._check(TokenType.RBRACE) and not self._at_end():
            fields.append(self._parse_schema_field())
        self._expect(TokenType.RBRACE)
        return SchemaDecl(span=span, name=name, fields=fields)

    def _parse_schema_field(self) -> SchemaField:
        # Allow keywords as field names (e.g. safal, asafal, data, model)
        name_tok = self._current()
        if name_tok.type == TokenType.IDENT or name_tok.is_keyword:
            self._advance()
        else:
            name_tok = self._expect(TokenType.IDENT)
        self._expect(TokenType.COLON)
        type_expr = self._parse_type_expr()
        constraints: list[Constraint] = []
        optional = False
        # Parse trailing constraints
        while not self._check(TokenType.COMMA) and not self._check(TokenType.RBRACE):
            if self._check(TokenType.IDENT) and self._current().value == "in":
                self._advance()
                constraints.append(self._parse_in_constraint(name_tok.span))
            elif self._check(TokenType.IDENT) and self._current().value == "min_length":
                self._advance()
                val = self._expect(TokenType.LIT_INTEGER).value
                constraints.append(Constraint(name_tok.span, ConstraintKind.MIN_LENGTH, val))
            elif self._check(TokenType.IDENT) and self._current().value == "max_length":
                self._advance()
                val = self._expect(TokenType.LIT_INTEGER).value
                constraints.append(Constraint(name_tok.span, ConstraintKind.MAX_LENGTH, val))
            elif self._check(TokenType.IDENT) and self._current().value == "optional":
                self._advance()
                optional = True
            else:
                break
        self._match(TokenType.COMMA)
        return SchemaField(span=name_tok.span, name=name_tok.value,
                           type_expr=type_expr, constraints=constraints,
                           optional=optional)

    def _parse_in_constraint(self, span: SourceSpan) -> Constraint:
        """Parse: in ["a","b","c"] or in 0.0..1.0"""
        if self._check(TokenType.LBRACKET):
            self._advance()
            values: list = []
            while not self._check(TokenType.RBRACKET):
                if self._check(TokenType.LIT_STRING):
                    values.append(self._advance().value)
                elif self._check(TokenType.LIT_INTEGER):
                    values.append(self._advance().value)
                elif self._check(TokenType.LIT_FLOAT):
                    values.append(self._advance().value)
                self._match(TokenType.COMMA)
            self._expect(TokenType.RBRACKET)
            return Constraint(span, ConstraintKind.IN_SET, set(values))
        else:
            # range: 0.0..1.0
            lo = self._parse_number_literal()
            self._expect(TokenType.OP_DOTDOT)
            hi = self._parse_number_literal()
            return Constraint(span, ConstraintKind.IN_RANGE, (lo, hi))

    def _parse_number_literal(self) -> float:
        if self._check(TokenType.LIT_INTEGER):
            return float(self._advance().value)
        if self._check(TokenType.LIT_FLOAT):
            return float(self._advance().value)
        tok = self._current()
        raise UnexpectedTokenError(str(tok.value), "number literal", tok.span)

    # ── Agent ─────────────────────────────────────────────────────────────────

    def _parse_agent(self) -> AgentDecl:
        span = self._expect(TokenType.KW_AGENT).span
        name = self._expect(TokenType.IDENT).value
        self._expect(TokenType.LBRACE)

        rol = ""
        goal: Optional[str] = None
        model = "claude-sonnet-4"
        capabilities: list[Capability] = []
        tools: list[ToolRef] = []
        memory: Optional[MemoryConfig] = None
        schema_out: Optional[str] = None
        delegates: list[str] = []
        on_error: list[ErrorHandlerEntry] = []

        while not self._check(TokenType.RBRACE) and not self._at_end():
            if self._check(TokenType.KW_ROL):
                self._advance(); self._expect(TokenType.COLON)
                rol = self._expect_string()
            elif self._check(TokenType.KW_GOAL):
                self._advance(); self._expect(TokenType.COLON)
                goal = self._expect_string()
            elif self._check(TokenType.KW_MODEL):
                self._advance(); self._expect(TokenType.COLON)
                model = self._expect_string()
            elif self._check(TokenType.KW_CAPABILITIES):
                self._advance(); self._expect(TokenType.COLON)
                capabilities = self._parse_capability_list()
            elif self._check(TokenType.KW_TOOLS):
                self._advance(); self._expect(TokenType.COLON)
                tools = self._parse_tool_refs()
            elif self._check(TokenType.KW_SCHEMA_OUT):
                self._advance(); self._expect(TokenType.COLON)
                schema_out = self._expect(TokenType.IDENT).value
            elif self._check(TokenType.KW_DELEGATES):
                self._advance(); self._expect(TokenType.COLON)
                delegates = self._parse_ident_list_brackets()
            elif self._check(TokenType.KW_ON_ERROR):
                self._advance(); self._expect(TokenType.COLON)
                on_error = self._parse_error_handlers()
            elif self._check(TokenType.KW_MEMORY):
                self._advance(); self._expect(TokenType.COLON)
                memory = self._parse_memory_config()
            else:
                # Skip unknown keys for forward compat
                self._advance()
                if self._check(TokenType.COLON):
                    self._advance()
                    self._skip_value()
        self._expect(TokenType.RBRACE)
        return AgentDecl(
            span=span, name=name, rol=rol, goal=goal,
            model=model, capabilities=capabilities, tools=tools,
            memory=memory, schema_out=schema_out,
            delegates=delegates, on_error=on_error,
        )

    def _parse_capability_list(self) -> list[Capability]:
        self._expect(TokenType.LBRACKET)
        caps: list[Capability] = []
        while not self._check(TokenType.RBRACKET) and not self._at_end():
            cap_tok = self._expect(TokenType.IDENT)
            decorators = self._parse_decorators()
            caps.append(Capability(span=cap_tok.span, name=cap_tok.value,
                                   decorators=decorators))
            self._match(TokenType.COMMA)
        self._expect(TokenType.RBRACKET)
        return caps

    def _parse_decorators(self) -> list[Decorator]:
        decorators: list[Decorator] = []
        while self._check(TokenType.OP_AT):
            span = self._advance().span
            name = self._expect(TokenType.IDENT).value
            args: list[Expr] = []
            if self._match(TokenType.LPAREN):
                while not self._check(TokenType.RPAREN):
                    args.append(self._parse_expr())
                    self._match(TokenType.COMMA)
                self._expect(TokenType.RPAREN)
            decorators.append(Decorator(span=span, name=name, args=args))
        return decorators

    def _parse_tool_refs(self) -> list[ToolRef]:
        self._expect(TokenType.LBRACKET)
        refs: list[ToolRef] = []
        while not self._check(TokenType.RBRACKET) and not self._at_end():
            uri_tok = self._expect(TokenType.LIT_STRING)
            decorators = self._parse_decorators()
            refs.append(ToolRef(span=uri_tok.span, uri=uri_tok.value,
                                decorators=decorators))
            self._match(TokenType.COMMA)
        self._expect(TokenType.RBRACKET)
        return refs

    def _parse_memory_config(self) -> MemoryConfig:
        span = self._current().span
        self._expect(TokenType.LBRACE)
        short_term: Optional[str] = None
        long_term: Optional[str] = None
        ctx_window: Optional[int] = None
        while not self._check(TokenType.RBRACE):
            key = self._expect(TokenType.IDENT).value
            self._expect(TokenType.COLON)
            if key == "short_term":
                short_term = self._expect(TokenType.IDENT).value
            elif key == "long_term":
                long_term = self._expect_string()
            elif key == "context_window":
                ctx_window = int(self._expect(TokenType.LIT_INTEGER).value)
            else:
                self._skip_value()
            self._match(TokenType.COMMA)
        self._expect(TokenType.RBRACE)
        return MemoryConfig(span=span, short_term=short_term,
                            long_term=long_term, context_window=ctx_window)

    def _parse_error_handlers(self) -> list[ErrorHandlerEntry]:
        self._expect(TokenType.LBRACE)
        entries: list[ErrorHandlerEntry] = []
        while not self._check(TokenType.RBRACE) and not self._at_end():
            span = self._current().span
            pattern = self._expect(TokenType.IDENT).value
            self._expect(TokenType.OP_ARROW)
            body = self._parse_block()
            entries.append(ErrorHandlerEntry(span=span, error_pattern=pattern,
                                             action=body))
            self._match(TokenType.COMMA)
        self._expect(TokenType.RBRACE)
        return entries

    def _parse_ident_list_brackets(self) -> list[str]:
        self._expect(TokenType.LBRACKET)
        names: list[str] = []
        while not self._check(TokenType.RBRACKET) and not self._at_end():
            names.append(self._expect(TokenType.IDENT).value)
            self._match(TokenType.COMMA)
        self._expect(TokenType.RBRACKET)
        return names

    # ── MCP Tool ──────────────────────────────────────────────────────────────

    def _parse_mcp_tool(self) -> MCPToolDecl:
        span = self._expect(TokenType.KW_MCP_TOOL).span
        name = self._expect(TokenType.IDENT).value
        self._expect(TokenType.LBRACE)

        server = ""; version = None; auth = None
        network_access = False; file_access = False
        cost_per_call = None; schema_in = None; schema_out = None
        rate_limit = None

        while not self._check(TokenType.RBRACE) and not self._at_end():
            key_tok = self._current()
            key = key_tok.value if isinstance(key_tok.value, str) else ""
            self._advance()
            self._expect(TokenType.COLON)
            if key == "server":
                server = self._expect_string()
            elif key == "version":
                version = self._expect_string()
            elif key == "auth":
                auth = self._parse_env_vault_str()
            elif key == "network_access":
                network_access = self._parse_bool_keyword()
            elif key == "file_access":
                file_access = self._parse_bool_keyword()
            elif key == "cost_per_call":
                cost_per_call = float(self._expect_number())
            elif key == "schema_in":
                schema_in = self._expect(TokenType.IDENT).value
            elif key == "schema_out":
                schema_out = self._expect(TokenType.IDENT).value
            else:
                self._skip_value()
            self._match(TokenType.COMMA)
        self._expect(TokenType.RBRACE)
        return MCPToolDecl(span=span, name=name, server=server,
                           version=version, auth=auth,
                           network_access=network_access,
                           file_access=file_access,
                           cost_per_call=cost_per_call,
                           schema_in=schema_in, schema_out=schema_out,
                           rate_limit=rate_limit)

    # ── Function ──────────────────────────────────────────────────────────────

    def _parse_function(self) -> FunctionDecl:
        is_async = False
        if self._check(TokenType.KW_ASYNC):
            is_async = True
            self._advance()
        span = self._expect(TokenType.KW_KAAM).span
        name = self._expect(TokenType.IDENT).value
        self._expect(TokenType.LPAREN)
        params = self._parse_params()
        self._expect(TokenType.RPAREN)
        return_type: Optional[TypeExpr] = None
        if self._match(TokenType.OP_THIN_ARROW):
            return_type = self._parse_type_expr()
        body = self._parse_block()
        return FunctionDecl(span=span, name=name, params=params,
                            return_type=return_type, body=body,
                            is_async=is_async)

    def _parse_params(self) -> list[Param]:
        params: list[Param] = []
        while not self._check(TokenType.RPAREN) and not self._at_end():
            param_tok = self._expect(TokenType.IDENT)
            self._expect(TokenType.COLON)
            type_expr = self._parse_type_expr()
            default: Optional[Expr] = None
            if self._match(TokenType.OP_ASSIGN):
                default = self._parse_expr()
            params.append(Param(span=param_tok.span, name=param_tok.value,
                                type_expr=type_expr, default_val=default))
            self._match(TokenType.COMMA)
        return params

    # ── Block & Statements ────────────────────────────────────────────────────

    def _parse_block(self) -> Block:
        span = self._expect(TokenType.LBRACE).span
        stmts: list[Stmt] = []
        while not self._check(TokenType.RBRACE) and not self._at_end():
            stmt = self._parse_statement()
            if stmt:
                stmts.append(stmt)
        close = self._expect(TokenType.RBRACE)
        return Block(span=span.merge(close.span), stmts=stmts)

    def _parse_statement(self) -> Optional[Stmt]:
        span = self._current().span

        if self._check(TokenType.KW_WAPAS):
            return self._parse_return()
        if self._check(TokenType.KW_PHENKO):
            return self._parse_throw()
        if self._check(TokenType.KW_TODNA):
            self._advance()
            return BreakStmt(span=span)
        if self._check(TokenType.KW_AGLA):
            self._advance()
            return ContinueStmt(span=span)
        if self._check(TokenType.KW_YADI):
            return self._parse_if()
        if self._check(TokenType.KW_JABTAK):
            return self._parse_while()
        if self._check(TokenType.KW_PRATYEK):
            return self._parse_foreach()
        if self._check(TokenType.KW_MILAAN):
            return self._parse_match()
        if self._check(TokenType.KW_SAMBHAAL):
            return self._parse_try_catch()
        if self._check(TokenType.KW_AI):
            return self._parse_ai_block()
        if self._check(TokenType.KW_MANAV_ANUMODAN):
            return self._parse_approval_block()

        # Assignment or expression statement
        return self._parse_assign_or_expr()

    def _parse_return(self) -> ReturnStmt:
        span = self._expect(TokenType.KW_WAPAS).span
        value: Optional[Expr] = None
        if not self._check(TokenType.RBRACE) and not self._at_end():
            value = self._parse_expr()
        return ReturnStmt(span=span, value=value)

    def _parse_throw(self) -> ThrowStmt:
        span = self._expect(TokenType.KW_PHENKO).span
        value = self._parse_expr()
        return ThrowStmt(span=span, value=value)

    def _parse_if(self) -> IfStmt:
        span = self._expect(TokenType.KW_YADI).span
        self._expect(TokenType.LPAREN)
        condition = self._parse_expr()
        self._expect(TokenType.RPAREN)
        then_block = self._parse_block()
        elif_clauses: list[tuple[Expr, Block]] = []
        else_block: Optional[Block] = None

        while self._check(TokenType.KW_WARNA):
            self._advance()
            if self._check(TokenType.KW_YADI):
                self._advance()
                self._expect(TokenType.LPAREN)
                elif_cond = self._parse_expr()
                self._expect(TokenType.RPAREN)
                elif_block = self._parse_block()
                elif_clauses.append((elif_cond, elif_block))
            else:
                else_block = self._parse_block()
                break

        return IfStmt(span=span, condition=condition, then_block=then_block,
                      elif_clauses=elif_clauses, else_block=else_block)

    def _parse_while(self) -> WhileStmt:
        span = self._expect(TokenType.KW_JABTAK).span
        self._expect(TokenType.LPAREN)
        condition = self._parse_expr()
        self._expect(TokenType.RPAREN)
        body = self._parse_block()
        return WhileStmt(span=span, condition=condition, body=body)

    def _parse_foreach(self) -> ForEachStmt:
        span = self._expect(TokenType.KW_PRATYEK).span
        var_tok = self._expect(TokenType.IDENT)
        self._expect(TokenType.KW_MEIN)
        iterable = self._parse_expr()
        body = self._parse_block()
        return ForEachStmt(span=span, var_name=var_tok.value,
                           iterable=iterable, body=body)

    def _parse_match(self) -> MatchStmt:
        span = self._expect(TokenType.KW_MILAAN).span
        subject = self._parse_expr()
        self._expect(TokenType.LBRACE)
        arms: list[MatchArm] = []
        while not self._check(TokenType.RBRACE) and not self._at_end():
            arm_span = self._current().span
            if self._check(TokenType.UNDERSCORE):
                self._advance()
                pattern = None
            else:
                pattern = self._parse_expr()
            self._expect(TokenType.OP_ARROW)
            body = self._parse_block()
            arms.append(MatchArm(span=arm_span, pattern=pattern, body=body))
            self._match(TokenType.COMMA)
        self._expect(TokenType.RBRACE)
        return MatchStmt(span=span, subject=subject, arms=arms)

    def _parse_try_catch(self) -> TryCatchStmt:
        span = self._expect(TokenType.KW_SAMBHAAL).span
        try_block = self._parse_block()
        catch_clauses: list[tuple[str, str, Block]] = []
        finally_block: Optional[Block] = None

        while self._check(TokenType.KW_PAKAD):
            self._advance()
            error_type = self._expect(TokenType.IDENT).value
            self._expect(TokenType.KW_KYA)
            var_name = self._expect(TokenType.IDENT).value
            blk = self._parse_block()
            catch_clauses.append((error_type, var_name, blk))

        if self._check(TokenType.KW_ANT_MEIN):
            self._advance()
            finally_block = self._parse_block()

        return TryCatchStmt(span=span, try_block=try_block,
                            catch_clauses=catch_clauses,
                            finally_block=finally_block)

    def _parse_ai_block(self) -> AIBlockStmt:
        span = self._expect(TokenType.KW_AI).span
        name = self._expect(TokenType.IDENT).value
        self._expect(TokenType.LBRACE)

        model = "claude-sonnet-4"
        provider = "anthropic"
        system_prompt: Optional[str] = None
        user_prompt: Optional[str] = None
        schema_name: Optional[str] = None
        max_tokens = 1024
        temperature = 0.7
        timeout_s = 30.0
        retries = 1
        fallback_model: Optional[str] = None
        inject_protection = "madhyam"
        cost_limit: Optional[float] = None
        bindings: dict[str, str] = {}

        while not self._check(TokenType.RBRACE) and not self._at_end():
            key_tok = self._current()
            key = key_tok.value if isinstance(key_tok.value, str) else ""
            self._advance()
            self._expect(TokenType.COLON)

            if key in ("model", "model"):
                model = self._expect_string()
            elif key == "provider":
                provider = self._expect(TokenType.IDENT).value
            elif key == "system":
                system_prompt = self._expect_string()
            elif key == "prompt":
                user_prompt = self._expect_string()
            elif key == "schema":
                schema_name = self._expect(TokenType.IDENT).value
            elif key == "max_tokens":
                max_tokens = int(self._expect(TokenType.LIT_INTEGER).value)
            elif key == "temperature":
                temperature = float(self._expect_number())
            elif key == "timeout":
                timeout_s = self._parse_duration()
            elif key == "retries":
                retries = int(self._expect(TokenType.LIT_INTEGER).value)
            elif key == "fallback_model":
                fallback_model = self._expect_string()
            elif key == "inject_protection":
                inject_protection = self._expect(TokenType.IDENT).value
            elif key == "cost_limit":
                cost_limit = float(self._expect_number())
            elif key == "bind":
                bindings = self._parse_string_map()
            else:
                self._skip_value()
            self._match(TokenType.COMMA)

        self._expect(TokenType.RBRACE)
        return AIBlockStmt(
            span=span, name=name, model=model, provider=provider,
            system_prompt=system_prompt, user_prompt=user_prompt,
            schema_name=schema_name, max_tokens=max_tokens,
            temperature=temperature, timeout_s=timeout_s,
            retries=retries, fallback_model=fallback_model,
            inject_protection=inject_protection, cost_limit=cost_limit,
            bindings=bindings,
        )

    def _parse_approval_block(self) -> ApprovalBlockStmt:
        span = self._expect(TokenType.KW_MANAV_ANUMODAN).span
        name = self._expect(TokenType.IDENT).value
        self._expect(TokenType.LBRACE)

        message = ""
        data_bindings: dict[str, Expr] = {}
        channel = ApprovalChannel(span=span, kind="console", address="")
        timeout_s = 3600.0
        urgency = "madhyam"
        on_approve = Block(span=span, stmts=[])
        on_reject = Block(span=span, stmts=[])
        on_timeout = Block(span=span, stmts=[])

        while not self._check(TokenType.RBRACE) and not self._at_end():
            # Handle keyword-as-property tokens (anumodat, asveekar, samay_samaapt)
            if self._check(TokenType.KW_ANUMODAT):
                self._advance()
                self._match(TokenType.COLON)
                on_approve = self._parse_block()
                self._match(TokenType.COMMA)
                continue
            if self._check(TokenType.KW_ASVEEKAR):
                self._advance()
                self._match(TokenType.COLON)
                on_reject = self._parse_block()
                self._match(TokenType.COMMA)
                continue
            if self._check(TokenType.KW_SAMAY_SAMAAPT):
                self._advance()
                self._match(TokenType.COLON)
                on_timeout = self._parse_block()
                self._match(TokenType.COMMA)
                continue

            # All other properties: key: value
            key_tok = self._current()
            key = key_tok.value if isinstance(key_tok.value, str) else ""
            self._advance()
            self._expect(TokenType.COLON)

            if key == "message":
                message = self._expect_string()
            elif key == "data":
                data_bindings = self._parse_expr_map()
            elif key == "channel":
                channel = self._parse_channel_expr(span)
            elif key == "samay_seema":
                timeout_s = self._parse_duration()
            elif key == "urgency":
                urgency = self._expect_string()
            else:
                self._skip_value()
            self._match(TokenType.COMMA)

        self._expect(TokenType.RBRACE)
        return ApprovalBlockStmt(
            span=span, name=name, message=message,
            data_bindings=data_bindings, channel=channel,
            timeout_s=timeout_s, urgency=urgency,
            on_approve=on_approve, on_reject=on_reject,
            on_timeout=on_timeout,
        )

    def _parse_channel_expr(self, span: SourceSpan) -> ApprovalChannel:
        kind_tok = self._expect(TokenType.IDENT)
        self._expect(TokenType.LPAREN)
        address = self._expect_string()
        self._expect(TokenType.RPAREN)
        return ApprovalChannel(span=kind_tok.span, kind=kind_tok.value,
                               address=address)

    def _parse_assign_or_expr(self) -> Stmt:
        span = self._current().span

        # Detect: IDENT = expr (simple assignment)
        # or IDENT : TypeExpr = expr (typed declaration)
        if self._check(TokenType.IDENT):
            # look ahead
            if self._peek(1).type == TokenType.OP_ASSIGN:
                name = self._advance().value
                self._advance()  # consume =
                value = self._parse_expr()
                return AssignStmt(span=span, name=name,
                                  type_hint=None, value=value)
            if (self._peek(1).type == TokenType.COLON and
                    self._peek(2).type not in (TokenType.COLON,)):
                # Could be typed assignment: name: Type = expr
                # OR could be map literal / block property
                # Disambiguate: if peek(2) is a type token and peek after type is =
                name = self._advance().value
                self._advance()  # consume :
                type_hint = self._parse_type_expr()
                if self._match(TokenType.OP_ASSIGN):
                    value = self._parse_expr()
                    return AssignStmt(span=span, name=name,
                                      type_hint=type_hint, value=value)
                # If no =, treat as expr stmt (it was not an assignment)
                # Fall back — create identifier expr
                expr = Identifier(span=span, name=name)
                return ExprStmt(span=span, expr=expr)

        expr = self._parse_expr()

        # Post-expression: check for ~~> inference shorthand at stmt level
        if self._check(TokenType.OP_INFER):
            self._advance()
            schema_name = self._expect(TokenType.IDENT).value
            model: Optional[str] = None
            if self._check(TokenType.KW_USING):
                self._advance()
                model = self._expect_string()
            infer_expr = InferenceExpr(span=span, input_expr=expr,
                                       schema_name=schema_name, model=model)
            return ExprStmt(span=span, expr=infer_expr)

        return ExprStmt(span=span, expr=expr)

    # ── Error type decl (minimal — just skip body) ────────────────────────────

    def _parse_error_type_decl(self) -> None:
        self._expect(TokenType.KW_PRAKAR)
        self._expect(TokenType.IDENT)
        self._expect(TokenType.COLON)
        self._expect(TokenType.IDENT)
        self._expect(TokenType.LBRACE)
        depth = 1
        while depth > 0 and not self._at_end():
            if self._check(TokenType.LBRACE):
                depth += 1
            elif self._check(TokenType.RBRACE):
                depth -= 1
            self._advance()

    # ── Expressions ──────────────────────────────────────────────────────────

    def _parse_expr(self) -> Expr:
        return self._parse_logical_or()

    def _parse_logical_or(self) -> Expr:
        left = self._parse_logical_and()
        while self._check(TokenType.OP_OR):
            op = self._advance().value
            right = self._parse_logical_and()
            left = BinaryOp(span=left.span, op=op, left=left, right=right)
        return left

    def _parse_logical_and(self) -> Expr:
        left = self._parse_equality()
        while self._check(TokenType.OP_AND):
            op = self._advance().value
            right = self._parse_equality()
            left = BinaryOp(span=left.span, op=op, left=left, right=right)
        return left

    def _parse_equality(self) -> Expr:
        left = self._parse_comparison()
        while self._check(TokenType.OP_EQ) or self._check(TokenType.OP_NEQ):
            op = self._advance().value
            right = self._parse_comparison()
            left = BinaryOp(span=left.span, op=op, left=left, right=right)
        return left

    def _parse_comparison(self) -> Expr:
        left = self._parse_additive()
        while self._current().type in (TokenType.OP_LT, TokenType.OP_GT,
                                        TokenType.OP_LTE, TokenType.OP_GTE):
            op = self._advance().value
            right = self._parse_additive()
            left = BinaryOp(span=left.span, op=op, left=left, right=right)
        return left

    def _parse_additive(self) -> Expr:
        left = self._parse_multiplicative()
        while self._check(TokenType.OP_PLUS) or self._check(TokenType.OP_MINUS):
            op = self._advance().value
            right = self._parse_multiplicative()
            left = BinaryOp(span=left.span, op=op, left=left, right=right)
        return left

    def _parse_multiplicative(self) -> Expr:
        left = self._parse_unary()
        while self._current().type in (TokenType.OP_STAR, TokenType.OP_SLASH,
                                        TokenType.OP_PERCENT):
            op = self._advance().value
            right = self._parse_unary()
            left = BinaryOp(span=left.span, op=op, left=left, right=right)
        return left

    def _parse_unary(self) -> Expr:
        span = self._current().span
        if self._check(TokenType.OP_NOT):
            self._advance()
            return UnaryOp(span=span, op="!", operand=self._parse_unary())
        if self._check(TokenType.OP_MINUS):
            self._advance()
            return UnaryOp(span=span, op="-", operand=self._parse_unary())
        return self._parse_postfix()

    def _parse_postfix(self) -> Expr:
        expr = self._parse_primary()
        while True:
            if self._check(TokenType.DOT):
                self._advance()
                field_tok = self._current()
                if field_tok.type == TokenType.IDENT:
                    field = self._advance().value
                    if self._check(TokenType.LPAREN):
                        self._advance()
                        args = self._parse_arg_list()
                        self._expect(TokenType.RPAREN)
                        expr = MethodCallExpr(span=expr.span, obj=expr,
                                              method=field, args=args)
                    else:
                        expr = FieldAccessExpr(span=expr.span, obj=expr,
                                               field=field)
                else:
                    break
            elif self._check(TokenType.LBRACKET):
                self._advance()
                index = self._parse_expr()
                self._expect(TokenType.RBRACKET)
                expr = IndexExpr(span=expr.span, obj=expr, index=index)
            elif self._check(TokenType.LPAREN):
                # Direct call: expr(args)
                self._advance()
                args = self._parse_arg_list()
                self._expect(TokenType.RPAREN)
                expr = CallExpr(span=expr.span, callee=expr, args=args,
                                is_await=False)
            else:
                break
        return expr

    def _parse_primary(self) -> Expr:
        tok = self._current()
        span = tok.span

        if tok.type == TokenType.LIT_INTEGER:
            self._advance()
            return IntLiteral(span=span, value=tok.value)

        if tok.type == TokenType.LIT_FLOAT:
            self._advance()
            return FloatLiteral(span=span, value=tok.value)

        if tok.type in (TokenType.LIT_STRING, TokenType.LIT_TRIPLESTR):
            self._advance()
            text = tok.value
            is_template = '{' in text and '}' in text
            return StringLiteral(span=span, value=text, is_template=is_template)

        if tok.type == TokenType.LIT_SACH:
            self._advance()
            return BoolLiteral(span=span, value=True)

        if tok.type == TokenType.LIT_JHOOTH:
            self._advance()
            return BoolLiteral(span=span, value=False)

        if tok.type == TokenType.KW_KHALI:
            self._advance()
            return NullLiteral(span=span)

        if tok.type == TokenType.KW_KARO:
            # karo expr(...) — marks the call as async/awaited
            # We parse the callee and its arguments here directly, so we don't
            # end up with a double CallExpr wrapping.
            self._advance()  # consume 'karo'
            callee = self._parse_postfix()
            # If callee is already a CallExpr (from postfix parsing), just mark it
            if isinstance(callee, CallExpr):
                # Return a new CallExpr with is_await=True
                return CallExpr(span=span, callee=callee.callee,
                                args=callee.args, is_await=True)
            # callee was not called yet — wrap it
            return CallExpr(span=span, callee=callee, args=[], is_await=True)

        if tok.type == TokenType.KW_SAFAL:
            self._advance()
            self._expect(TokenType.LPAREN)
            val = self._parse_expr()
            self._expect(TokenType.RPAREN)
            return SafalExpr(span=span, value=val)

        if tok.type == TokenType.KW_ASAFAL:
            self._advance()
            self._expect(TokenType.LPAREN)
            val = self._parse_expr()
            self._expect(TokenType.RPAREN)
            return AsafalExpr(span=span, value=val)

        if tok.type == TokenType.KW_ENV_VAULT:
            self._advance()
            self._expect(TokenType.LPAREN)
            key = self._expect_string()
            self._expect(TokenType.RPAREN)
            return EnvVaultExpr(span=span, key=key)

        if tok.type == TokenType.KW_SAMANAANTAR:
            return self._parse_parallel_expr()

        if tok.type == TokenType.LBRACKET:
            return self._parse_list_literal()

        if tok.type == TokenType.LBRACE:
            return self._parse_map_literal()

        if tok.type == TokenType.LPAREN:
            self._advance()
            expr = self._parse_expr()
            self._expect(TokenType.RPAREN)
            return expr

        if tok.type == TokenType.IDENT:
            self._advance()
            return Identifier(span=span, name=tok.value)

        raise UnexpectedTokenError(str(tok.value), "expression", tok.span)

    def _parse_list_literal(self) -> ListLiteral:
        span = self._expect(TokenType.LBRACKET).span
        elements: list[Expr] = []
        while not self._check(TokenType.RBRACKET) and not self._at_end():
            elements.append(self._parse_expr())
            self._match(TokenType.COMMA)
        self._expect(TokenType.RBRACKET)
        return ListLiteral(span=span, elements=elements)

    def _parse_map_literal(self) -> MapLiteral:
        span = self._expect(TokenType.LBRACE).span
        pairs: list[tuple[Expr, Expr]] = []
        while not self._check(TokenType.RBRACE) and not self._at_end():
            key = self._parse_expr()
            self._expect(TokenType.COLON)
            val = self._parse_expr()
            pairs.append((key, val))
            self._match(TokenType.COMMA)
        self._expect(TokenType.RBRACE)
        return MapLiteral(span=span, pairs=pairs)

    def _parse_parallel_expr(self) -> ParallelExpr:
        span = self._expect(TokenType.KW_SAMANAANTAR).span
        self._expect(TokenType.LBRACKET)
        exprs: list[Expr] = []
        while not self._check(TokenType.RBRACKET) and not self._at_end():
            exprs.append(self._parse_expr())
            self._match(TokenType.COMMA)
        self._expect(TokenType.RBRACKET)
        return ParallelExpr(span=span, exprs=exprs)

    def _parse_arg_list(self) -> list[Expr]:
        args: list[Expr] = []
        while not self._check(TokenType.RPAREN) and not self._at_end():
            args.append(self._parse_expr())
            self._match(TokenType.COMMA)
        return args

    # ── Type expressions ──────────────────────────────────────────────────────

    def _parse_type_expr(self) -> TypeExpr:
        span = self._current().span
        type_keywords = {
            TokenType.KW_SANKHYA: "Sankhya",
            TokenType.KW_DASHA:   "Dasha",
            TokenType.KW_VAKYA:   "Vakya",
            TokenType.KW_BOOL:    "Bool",
            TokenType.KW_SUCHI:   "Suchi",
            TokenType.KW_NAKSHA:  "Naksha",
            TokenType.KW_VIKALP:  "Vikalp",
            TokenType.KW_PARINAM: "Parinam",
        }
        if self._current().type in type_keywords:
            base = type_keywords[self._current().type]
            self._advance()
            if self._check(TokenType.OP_LT):
                return self._parse_generic_type(span, base)
            return SimpleType(span=span, name=base)
        if self._check(TokenType.IDENT):
            name = self._advance().value
            if self._check(TokenType.OP_LT):
                return self._parse_generic_type(span, name)
            return SimpleType(span=span, name=name)
        tok = self._current()
        raise UnexpectedTokenError(str(tok.value), "type expression", tok.span)

    def _parse_generic_type(self, span: SourceSpan, base: str) -> GenericType:
        self._expect(TokenType.OP_LT)
        params: list[TypeExpr] = []
        while not self._check(TokenType.OP_GT) and not self._at_end():
            params.append(self._parse_type_expr())
            self._match(TokenType.COMMA)
        self._expect(TokenType.OP_GT)
        return GenericType(span=span, base=base, params=params)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _parse_duration(self) -> float:
        """Parse duration: 30s, 24h, 2m → seconds as float"""
        val = float(self._expect_number())
        if self._check(TokenType.IDENT):
            unit = self._advance().value
            multipliers = {"s": 1, "m": 60, "h": 3600, "d": 86400}
            val *= multipliers.get(unit, 1)
        return val

    def _parse_string_map(self) -> dict[str, str]:
        result: dict[str, str] = {}
        self._expect(TokenType.LBRACE)
        while not self._check(TokenType.RBRACE) and not self._at_end():
            k = self._expect(TokenType.IDENT).value
            self._expect(TokenType.COLON)
            v = self._expect(TokenType.IDENT).value
            result[k] = v
            self._match(TokenType.COMMA)
        self._expect(TokenType.RBRACE)
        return result

    def _parse_expr_map(self) -> dict[str, Expr]:
        result: dict[str, Expr] = {}
        self._expect(TokenType.LBRACE)
        while not self._check(TokenType.RBRACE) and not self._at_end():
            k = self._expect(TokenType.IDENT).value
            self._expect(TokenType.COLON)
            v = self._parse_expr()
            result[k] = v
            self._match(TokenType.COMMA)
        self._expect(TokenType.RBRACE)
        return result

    def _parse_env_vault_str(self) -> str:
        """Parse env_vault("KEY") and return "KEY" """
        self._expect(TokenType.KW_ENV_VAULT)
        self._expect(TokenType.LPAREN)
        key = self._expect_string()
        self._expect(TokenType.RPAREN)
        return key

    def _parse_bool_keyword(self) -> bool:
        if self._check(TokenType.LIT_SACH):
            self._advance(); return True
        if self._check(TokenType.LIT_JHOOTH):
            self._advance(); return False
        tok = self._current()
        raise UnexpectedTokenError(str(tok.value), "sach or jhooth", tok.span)

    def _expect_string(self) -> str:
        if self._check(TokenType.LIT_STRING):
            return self._advance().value
        if self._check(TokenType.LIT_TRIPLESTR):
            return self._advance().value
        tok = self._current()
        raise UnexpectedTokenError(str(tok.value), "string literal", tok.span)

    def _expect_number(self) -> float:
        if self._check(TokenType.LIT_INTEGER):
            return float(self._advance().value)
        if self._check(TokenType.LIT_FLOAT):
            return float(self._advance().value)
        tok = self._current()
        raise UnexpectedTokenError(str(tok.value), "numeric literal", tok.span)

    def _skip_value(self) -> None:
        """Skip over an unknown property value (for forward compat)."""
        if self._check(TokenType.LBRACE):
            self._advance()
            depth = 1
            while depth > 0 and not self._at_end():
                if self._check(TokenType.LBRACE): depth += 1
                elif self._check(TokenType.RBRACE): depth -= 1
                self._advance()
        elif self._check(TokenType.LBRACKET):
            self._advance()
            depth = 1
            while depth > 0 and not self._at_end():
                if self._check(TokenType.LBRACKET): depth += 1
                elif self._check(TokenType.RBRACKET): depth -= 1
                self._advance()
        else:
            self._advance()

    # ── Token navigation ─────────────────────────────────────────────────────

    def _current(self) -> Token:
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return self._tokens[-1]  # EOF

    def _peek(self, offset: int) -> Token:
        pos = self._pos + offset
        if pos < len(self._tokens):
            return self._tokens[pos]
        return self._tokens[-1]  # EOF

    def _peek_next(self) -> Token:
        return self._peek(1)

    def _advance(self) -> Token:
        tok = self._tokens[self._pos]
        if self._pos < len(self._tokens) - 1:
            self._pos += 1
        return tok

    def _check(self, tok_type: TokenType) -> bool:
        return self._current().type == tok_type

    def _match(self, tok_type: TokenType) -> bool:
        if self._check(tok_type):
            self._advance()
            return True
        return False

    def _expect(self, tok_type: TokenType) -> Token:
        if self._check(tok_type):
            return self._advance()
        tok = self._current()
        raise MissingTokenError(tok_type.name, tok.span)

    def _at_end(self) -> bool:
        return self._current().type == TokenType.EOF
