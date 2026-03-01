"""
bharatai.compiler.resolver
~~~~~~~~~~~~~~~~~~~~~~~~~~
Name resolution and semantic analysis pass.

Responsibilities:
1. Build symbol table from all top-level declarations
2. Resolve all identifier references to their declarations
3. Detect: undefined symbols, duplicate declarations, undefined schemas
4. Annotate AST nodes with resolved types (basic, no full inference yet)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Any
from enum import Enum, auto

from bharatai.ast_nodes import (
    Program, SchemaDecl, AgentDecl, FunctionDecl, MCPToolDecl,
    AIBlockStmt, ApprovalBlockStmt, Block, Stmt, Expr, Identifier,
    AssignStmt, IfStmt, WhileStmt, ForEachStmt, MatchStmt,
    TryCatchStmt, ExprStmt, ReturnStmt, ThrowStmt, CallExpr,
    MethodCallExpr, FieldAccessExpr, BinaryOp, UnaryOp,
    ListLiteral, MapLiteral, InferenceExpr,
    NodeVisitor, ASTNode,
)
from bharatai.errors import (
    SourceSpan, UndefinedSymbolError, DuplicateSymbolError,
    UndefinedSchemaError, SemanticError,
)


class SymbolKind(Enum):
    SCHEMA    = auto()
    AGENT     = auto()
    FUNCTION  = auto()
    MCP_TOOL  = auto()
    VARIABLE  = auto()
    PARAMETER = auto()


@dataclass
class Symbol:
    name:  str
    kind:  SymbolKind
    node:  ASTNode
    span:  SourceSpan


class Scope:
    """Lexical scope with parent chain for variable lookup."""

    def __init__(self, parent: Optional["Scope"] = None, name: str = ""):
        self._symbols: dict[str, Symbol] = {}
        self.parent = parent
        self.name = name

    def define(self, sym: Symbol) -> None:
        if sym.name in self._symbols:
            raise DuplicateSymbolError(sym.name, sym.span)
        self._symbols[sym.name] = sym

    def lookup(self, name: str) -> Optional[Symbol]:
        if name in self._symbols:
            return self._symbols[name]
        if self.parent:
            return self.parent.lookup(name)
        return None

    def lookup_local(self, name: str) -> Optional[Symbol]:
        return self._symbols.get(name)

    def all_names(self) -> list[str]:
        return list(self._symbols.keys())


class Resolver:
    """
    Walks the AST and resolves all names.
    Populates a global symbol table and annotates the AST.

    Returns a list of semantic errors rather than raising on first error
    (to allow multiple errors to be reported at once).
    """

    def __init__(self, filename: str = "<unknown>"):
        self._filename = filename
        self._global_scope = Scope(name="global")
        self._current_scope = self._global_scope
        self.errors: list[SemanticError] = []
        self._schema_names: set[str] = set()
        self._agent_names: set[str] = set()
        self._function_names: set[str] = set()

    def resolve(self, program: Program) -> None:
        """Main entry point. Resolve the entire program."""
        # Pass 1: Register all top-level declarations (allows forward references)
        self._register_top_level(program)
        # Pass 2: Resolve bodies
        self._resolve_program(program)

    def _register_top_level(self, program: Program) -> None:
        for decl in program.schemas:
            self._schema_names.add(decl.name)
            try:
                self._global_scope.define(Symbol(
                    name=decl.name, kind=SymbolKind.SCHEMA,
                    node=decl, span=decl.span
                ))
            except DuplicateSymbolError as e:
                self.errors.append(e)

        for decl in program.agents:
            self._agent_names.add(decl.name)
            try:
                self._global_scope.define(Symbol(
                    name=decl.name, kind=SymbolKind.AGENT,
                    node=decl, span=decl.span
                ))
            except DuplicateSymbolError as e:
                self.errors.append(e)

        for decl in program.mcp_tools:
            try:
                self._global_scope.define(Symbol(
                    name=decl.name, kind=SymbolKind.MCP_TOOL,
                    node=decl, span=decl.span
                ))
            except DuplicateSymbolError as e:
                self.errors.append(e)

        for decl in program.functions:
            self._function_names.add(decl.name)
            try:
                self._global_scope.define(Symbol(
                    name=decl.name, kind=SymbolKind.FUNCTION,
                    node=decl, span=decl.span
                ))
            except DuplicateSymbolError as e:
                self.errors.append(e)

    def _resolve_program(self, program: Program) -> None:
        for agent in program.agents:
            self._resolve_agent(agent)
        for func in program.functions:
            self._resolve_function(func)

    def _resolve_agent(self, agent: AgentDecl) -> None:
        # Validate schema_out reference
        if agent.schema_out and agent.schema_out not in self._schema_names:
            self.errors.append(UndefinedSchemaError(agent.schema_out, agent.span))
        # Validate delegate references
        for delegate in agent.delegates:
            if delegate not in self._agent_names:
                self.errors.append(UndefinedSymbolError(delegate, agent.span))

    def _resolve_function(self, func: FunctionDecl) -> None:
        # Create new scope for function body
        func_scope = Scope(parent=self._global_scope, name=f"fn:{func.name}")
        # Register parameters
        for param in func.params:
            try:
                func_scope.define(Symbol(
                    name=param.name, kind=SymbolKind.PARAMETER,
                    node=param, span=param.span
                ))
            except DuplicateSymbolError as e:
                self.errors.append(e)

        outer = self._current_scope
        self._current_scope = func_scope
        self._resolve_block(func.body)
        self._current_scope = outer

    def _resolve_block(self, block: Block) -> None:
        block_scope = Scope(parent=self._current_scope, name="block")
        outer = self._current_scope
        self._current_scope = block_scope
        for stmt in block.stmts:
            self._resolve_stmt(stmt)
        self._current_scope = outer

    def _resolve_stmt(self, stmt: Stmt) -> None:
        if isinstance(stmt, AssignStmt):
            self._resolve_expr(stmt.value)
            # Define variable in current scope
            try:
                self._current_scope.define(Symbol(
                    name=stmt.name, kind=SymbolKind.VARIABLE,
                    node=stmt, span=stmt.span
                ))
            except DuplicateSymbolError:
                pass  # Re-assignment is allowed in BAS

        elif isinstance(stmt, ReturnStmt):
            if stmt.value:
                self._resolve_expr(stmt.value)

        elif isinstance(stmt, ThrowStmt):
            self._resolve_expr(stmt.value)

        elif isinstance(stmt, ExprStmt):
            self._resolve_expr(stmt.expr)

        elif isinstance(stmt, IfStmt):
            self._resolve_expr(stmt.condition)
            self._resolve_block(stmt.then_block)
            for cond, blk in stmt.elif_clauses:
                self._resolve_expr(cond)
                self._resolve_block(blk)
            if stmt.else_block:
                self._resolve_block(stmt.else_block)

        elif isinstance(stmt, WhileStmt):
            self._resolve_expr(stmt.condition)
            self._resolve_block(stmt.body)

        elif isinstance(stmt, ForEachStmt):
            self._resolve_expr(stmt.iterable)
            loop_scope = Scope(parent=self._current_scope, name="foreach")
            loop_scope.define(Symbol(name=stmt.var_name, kind=SymbolKind.VARIABLE,
                                     node=stmt, span=stmt.span))
            outer = self._current_scope
            self._current_scope = loop_scope
            self._resolve_block(stmt.body)
            self._current_scope = outer

        elif isinstance(stmt, MatchStmt):
            self._resolve_expr(stmt.subject)
            for arm in stmt.arms:
                if arm.pattern:
                    self._resolve_expr(arm.pattern)
                self._resolve_block(arm.body)

        elif isinstance(stmt, TryCatchStmt):
            self._resolve_block(stmt.try_block)
            for error_type, var_name, blk in stmt.catch_clauses:
                catch_scope = Scope(parent=self._current_scope, name="catch")
                catch_scope.define(Symbol(name=var_name, kind=SymbolKind.VARIABLE,
                                          node=stmt, span=stmt.span))
                outer = self._current_scope
                self._current_scope = catch_scope
                self._resolve_block(blk)
                self._current_scope = outer
            if stmt.finally_block:
                self._resolve_block(stmt.finally_block)

        elif isinstance(stmt, AIBlockStmt):
            # AI blocks define a callable name in the current scope
            try:
                self._current_scope.define(Symbol(
                    name=stmt.name, kind=SymbolKind.VARIABLE,
                    node=stmt, span=stmt.span
                ))
            except DuplicateSymbolError:
                pass  # Re-definition allowed

            # Validate schema reference
            if stmt.schema_name and stmt.schema_name not in self._schema_names:
                self.errors.append(UndefinedSchemaError(stmt.schema_name, stmt.span))
            # Bindings are variable references — only check if bindings dict is non-empty
            for var_name in stmt.bindings.values():
                sym = self._current_scope.lookup(var_name)
                if sym is None:
                    self.errors.append(UndefinedSymbolError(var_name, stmt.span))

        elif isinstance(stmt, ApprovalBlockStmt):
            for expr in stmt.data_bindings.values():
                self._resolve_expr(expr)
            self._resolve_block(stmt.on_approve)
            self._resolve_block(stmt.on_reject)
            self._resolve_block(stmt.on_timeout)

    def _resolve_expr(self, expr: Expr) -> None:
        if isinstance(expr, Identifier):
            # Built-in names and telemetry — don't require resolution
            builtins = {
                # Runtime objects
                "__telemetry__", "log", "print", "len",
                # Built-in error types callable as constructors
                "Exception", "RuntimeError", "ValueError", "TypeError",
                "KeyError", "IndexError", "AttributeError",
                # BAS error types
                "InferenceFailedError", "SchemaValidationFailedError",
                "AgentTimeoutError", "ApprovalTimeoutError",
                "ApprovalRejectedError", "CostLimitExceededError",
                "PromptInjectionDetectedError", "NetworkError",
                "BudgetExceededError", "AgentFailureError",
            }
            if expr.name not in builtins:
                sym = self._current_scope.lookup(expr.name)
                if sym is None:
                    self.errors.append(UndefinedSymbolError(expr.name, expr.span))

        elif isinstance(expr, (BinaryOp, UnaryOp)):
            for child in expr.children():
                self._resolve_expr(child)  # type: ignore

        elif isinstance(expr, CallExpr):
            self._resolve_expr(expr.callee)
            for arg in expr.args:
                self._resolve_expr(arg)

        elif isinstance(expr, MethodCallExpr):
            self._resolve_expr(expr.obj)
            for arg in expr.args:
                self._resolve_expr(arg)

        elif isinstance(expr, FieldAccessExpr):
            self._resolve_expr(expr.obj)

        elif isinstance(expr, (ListLiteral,)):
            for el in expr.elements:
                self._resolve_expr(el)

        elif isinstance(expr, MapLiteral):
            for k, v in expr.pairs:
                # Keys in map literals are usually string constants or identifiers used
                # as string keys — only resolve them if they're Identifiers that look
                # like variable references (i.e., not in a k:v dict-literal context).
                # For safety, only resolve VALUES, not keys in map literals.
                self._resolve_expr(v)

        elif isinstance(expr, InferenceExpr):
            self._resolve_expr(expr.input_expr)
            if expr.schema_name not in self._schema_names:
                self.errors.append(UndefinedSchemaError(
                    expr.schema_name, expr.span))
