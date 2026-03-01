"""
bharatai.ast_nodes
~~~~~~~~~~~~~~~~~~
Complete Abstract Syntax Tree node hierarchy for BharatAI Script.

Every node:
  - Is a frozen dataclass (immutable after construction)
  - Carries a SourceSpan for error reporting
  - Has a node_type string for dispatch
  - Supports visitor pattern via accept()

Design: We use dataclasses rather than attrs/pydantic to stay stdlib-only.
All nodes are immutable — the compiler creates new nodes rather than mutating.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional
from enum import Enum, auto

from bharatai.errors import SourceSpan


# ──────────────────────────────────────────────────────────────────────────────
# Visitor Protocol
# ──────────────────────────────────────────────────────────────────────────────

class NodeVisitor(ABC):
    """Base visitor — override visit_* methods to traverse the AST."""

    def visit(self, node: "ASTNode") -> Any:
        method_name = f"visit_{node.__class__.__name__}"
        visitor = getattr(self, method_name, self.generic_visit)
        return visitor(node)

    def generic_visit(self, node: "ASTNode") -> Any:
        """Called for nodes without a specific visitor."""
        for child in node.children():
            self.visit(child)


# ──────────────────────────────────────────────────────────────────────────────
# Base Node
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ASTNode(ABC):
    span: SourceSpan

    @property
    def node_type(self) -> str:
        return self.__class__.__name__

    def children(self) -> list["ASTNode"]:
        """Return all child ASTNodes for traversal. Override in subclasses."""
        return []

    def accept(self, visitor: NodeVisitor) -> Any:
        return visitor.visit(self)


# ──────────────────────────────────────────────────────────────────────────────
# Type Expressions
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TypeExpr(ASTNode):
    """Base for all type expressions."""
    pass

@dataclass
class SimpleType(TypeExpr):
    """A plain type name: Vakya, Sankhya, Bool, or user-defined schema name."""
    name: str

@dataclass
class GenericType(TypeExpr):
    """Parameterized type: Suchi<Vakya>, Naksha<Vakya, Sankhya>, Parinam<T,E>"""
    base: str
    params: list[TypeExpr]

@dataclass
class OptionalType(TypeExpr):
    """Vikalp<T> — optional value"""
    inner: TypeExpr


# ──────────────────────────────────────────────────────────────────────────────
# Constraints (for schema fields)
# ──────────────────────────────────────────────────────────────────────────────

class ConstraintKind(Enum):
    IN_SET      = auto()  # in ["a", "b", "c"]
    IN_RANGE    = auto()  # in 0.0..1.0
    MIN_LENGTH  = auto()  # min_length 1
    MAX_LENGTH  = auto()  # max_length 100
    REGEX       = auto()  # regex "^[A-Z]+"
    OPTIONAL    = auto()  # optional field

@dataclass
class Constraint(ASTNode):
    kind: ConstraintKind
    value: Any   # set[str], tuple[float,float], int, or str depending on kind


# ──────────────────────────────────────────────────────────────────────────────
# Top-Level Declarations
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Program(ASTNode):
    """Root node of the AST."""
    imports:   list["ImportDecl"]
    schemas:   list["SchemaDecl"]
    agents:    list["AgentDecl"]
    mcp_tools: list["MCPToolDecl"]
    functions: list["FunctionDecl"]
    # entry point is the kaam mukhya() function, located by name resolver

    def children(self) -> list[ASTNode]:
        return (self.imports + self.schemas + self.agents +    # type: ignore
                self.mcp_tools + self.functions)


@dataclass
class ImportDecl(ASTNode):
    names:     list[str]
    namespace: str


@dataclass
class SchemaField(ASTNode):
    name:        str
    type_expr:   TypeExpr
    constraints: list[Constraint]
    optional:    bool = False


@dataclass
class SchemaDecl(ASTNode):
    name:   str
    fields: list[SchemaField]

    def children(self) -> list[ASTNode]:
        return list(self.fields)  # type: ignore

    def field_map(self) -> dict[str, SchemaField]:
        return {f.name: f for f in self.fields}


# ──────────────────────────────────────────────────────────────────────────────
# Agent Declarations
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Decorator(ASTNode):
    name: str
    args: list["Expr"]

@dataclass
class Capability(ASTNode):
    name:       str
    decorators: list[Decorator]

@dataclass
class ToolRef(ASTNode):
    uri:        str
    decorators: list[Decorator]

@dataclass
class MemoryConfig(ASTNode):
    short_term:     Optional[str]
    long_term:      Optional[str]
    context_window: Optional[int]

@dataclass
class ErrorHandlerEntry(ASTNode):
    error_pattern: str
    action:        "Block"

@dataclass
class AgentDecl(ASTNode):
    name:         str
    rol:          str
    goal:         Optional[str]
    model:        str
    capabilities: list[Capability]
    tools:        list[ToolRef]
    memory:       Optional[MemoryConfig]
    schema_out:   Optional[str]
    delegates:    list[str]
    on_error:     list[ErrorHandlerEntry]

    def children(self) -> list[ASTNode]:
        nodes: list[ASTNode] = list(self.capabilities)  # type: ignore
        nodes.extend(self.tools)  # type: ignore
        return nodes


# ──────────────────────────────────────────────────────────────────────────────
# MCP Tool Declaration
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class MCPToolDecl(ASTNode):
    name:          str
    server:        str
    version:       Optional[str]
    auth:          Optional[str]   # env_vault key name
    network_access: bool
    file_access:   bool
    cost_per_call: Optional[float]
    schema_in:     Optional[str]
    schema_out:    Optional[str]
    rate_limit:    Optional[dict]


# ──────────────────────────────────────────────────────────────────────────────
# Function Declarations
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Param(ASTNode):
    name:         str
    type_expr:    TypeExpr
    default_val:  Optional["Expr"] = None

@dataclass
class FunctionDecl(ASTNode):
    name:        str
    params:      list[Param]
    return_type: Optional[TypeExpr]
    body:        "Block"
    is_async:    bool = False

    def children(self) -> list[ASTNode]:
        nodes: list[ASTNode] = list(self.params)  # type: ignore
        nodes.append(self.body)
        return nodes


# ──────────────────────────────────────────────────────────────────────────────
# Statements
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Block(ASTNode):
    stmts: list["Stmt"]

    def children(self) -> list[ASTNode]:
        return list(self.stmts)  # type: ignore


@dataclass
class Stmt(ASTNode, ABC):
    """Base for all statements."""
    pass


@dataclass
class ExprStmt(Stmt):
    expr: "Expr"

    def children(self) -> list[ASTNode]:
        return [self.expr]


@dataclass
class AssignStmt(Stmt):
    """variable = expr  or  var: Type = expr"""
    name:      str
    type_hint: Optional[TypeExpr]
    value:     "Expr"

    def children(self) -> list[ASTNode]:
        return [self.value]


@dataclass
class ReturnStmt(Stmt):
    value: Optional["Expr"]

    def children(self) -> list[ASTNode]:
        return [self.value] if self.value else []


@dataclass
class ThrowStmt(Stmt):
    """phenko ExpressionThatEvaluatesToError"""
    value: "Expr"

    def children(self) -> list[ASTNode]:
        return [self.value]


@dataclass
class BreakStmt(Stmt):
    pass


@dataclass
class ContinueStmt(Stmt):
    pass


@dataclass
class IfStmt(Stmt):
    condition:   "Expr"
    then_block:  Block
    elif_clauses: list[tuple["Expr", Block]]
    else_block:  Optional[Block]

    def children(self) -> list[ASTNode]:
        nodes: list[ASTNode] = [self.condition, self.then_block]
        for cond, blk in self.elif_clauses:
            nodes.append(cond); nodes.append(blk)
        if self.else_block:
            nodes.append(self.else_block)
        return nodes


@dataclass
class WhileStmt(Stmt):
    condition: "Expr"
    body:      Block

    def children(self) -> list[ASTNode]:
        return [self.condition, self.body]


@dataclass
class ForEachStmt(Stmt):
    var_name:   str
    iterable:   "Expr"
    body:       Block

    def children(self) -> list[ASTNode]:
        return [self.iterable, self.body]


@dataclass
class MatchArm(ASTNode):
    pattern: Optional["Expr"]  # None means wildcard _
    body:    Block

    def children(self) -> list[ASTNode]:
        nodes: list[ASTNode] = [self.body]
        if self.pattern:
            nodes.insert(0, self.pattern)
        return nodes


@dataclass
class MatchStmt(Stmt):
    subject: "Expr"
    arms:    list[MatchArm]

    def children(self) -> list[ASTNode]:
        nodes: list[ASTNode] = [self.subject]
        nodes.extend(self.arms)  # type: ignore
        return nodes


@dataclass
class TryCatchStmt(Stmt):
    """sambhaal { } pakad ErrorType kya e { } ant_mein { }"""
    try_block:     Block
    catch_clauses: list[tuple[str, str, Block]]  # (ErrorType, var_name, block)
    finally_block: Optional[Block]

    def children(self) -> list[ASTNode]:
        nodes: list[ASTNode] = [self.try_block]
        for _, _, blk in self.catch_clauses:
            nodes.append(blk)
        if self.finally_block:
            nodes.append(self.finally_block)
        return nodes


@dataclass
class AIBlockStmt(Stmt):
    """
    ai block_name {
        model: "..."
        prompt: "..."
        schema: SchemaName
        ...
    }
    """
    name:              str
    model:             str
    provider:          str
    system_prompt:     Optional[str]
    user_prompt:       Optional[str]
    schema_name:       Optional[str]
    max_tokens:        int
    temperature:       float
    timeout_s:         float
    retries:           int
    fallback_model:    Optional[str]
    inject_protection: str   # "sakht" | "madhyam" | "naram"
    cost_limit:        Optional[float]
    bindings:          dict[str, str]


@dataclass
class ApprovalChannel(ASTNode):
    """Parsed channel expression: slack("..."), email("..."), webhook("...")"""
    kind:    str   # "slack", "email", "webhook", "console"
    address: str


@dataclass
class ApprovalBlockStmt(Stmt):
    """
    manav_anumodan block_name {
        message: "..."
        data: { ... }
        channel: slack("#channel")
        samay_seema: 24h
        anumodat { ... }
        asveekar { ... }
        samay_samaapt { ... }
    }
    """
    name:           str
    message:        str
    data_bindings:  dict[str, "Expr"]
    channel:        ApprovalChannel
    timeout_s:      float
    urgency:        str
    on_approve:     Block
    on_reject:      Block
    on_timeout:     Block


# ──────────────────────────────────────────────────────────────────────────────
# Expressions
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Expr(ASTNode, ABC):
    """Base for all expressions."""
    pass


@dataclass
class IntLiteral(Expr):
    value: int


@dataclass
class FloatLiteral(Expr):
    value: float


@dataclass
class StringLiteral(Expr):
    value: str
    is_template: bool = False  # True if contains {variable} interpolation


@dataclass
class BoolLiteral(Expr):
    value: bool


@dataclass
class NullLiteral(Expr):
    pass


@dataclass
class Identifier(Expr):
    name: str


@dataclass
class BinaryOp(Expr):
    op:    str
    left:  Expr
    right: Expr

    def children(self) -> list[ASTNode]:
        return [self.left, self.right]


@dataclass
class UnaryOp(Expr):
    op:      str
    operand: Expr

    def children(self) -> list[ASTNode]:
        return [self.operand]


@dataclass
class CallExpr(Expr):
    """karo FunctionName(arg1, arg2)"""
    callee:    Expr
    args:      list[Expr]
    is_await:  bool = False  # for async calls via 'karo'

    def children(self) -> list[ASTNode]:
        return [self.callee] + list(self.args)


@dataclass
class MethodCallExpr(Expr):
    """obj.method(args)"""
    obj:      Expr
    method:   str
    args:     list[Expr]

    def children(self) -> list[ASTNode]:
        return [self.obj] + list(self.args)


@dataclass
class FieldAccessExpr(Expr):
    """obj.field"""
    obj:   Expr
    field: str

    def children(self) -> list[ASTNode]:
        return [self.obj]


@dataclass
class IndexExpr(Expr):
    """collection[index]"""
    obj:   Expr
    index: Expr

    def children(self) -> list[ASTNode]:
        return [self.obj, self.index]


@dataclass
class ListLiteral(Expr):
    elements: list[Expr]

    def children(self) -> list[ASTNode]:
        return list(self.elements)


@dataclass
class MapLiteral(Expr):
    pairs: list[tuple[Expr, Expr]]

    def children(self) -> list[ASTNode]:
        nodes: list[ASTNode] = []
        for k, v in self.pairs:
            nodes.append(k); nodes.append(v)
        return nodes


@dataclass
class InferenceExpr(Expr):
    """Short-form: expr ~~> SchemaName using "model" """
    input_expr:  Expr
    schema_name: str
    model:       Optional[str]

    def children(self) -> list[ASTNode]:
        return [self.input_expr]


@dataclass
class EnvVaultExpr(Expr):
    """env_vault("SECRET_KEY") — returns opaque handle"""
    key: str


@dataclass
class SafalExpr(Expr):
    """safal(value) — Ok variant of Parinam"""
    value: Expr

    def children(self) -> list[ASTNode]:
        return [self.value]


@dataclass
class AsafalExpr(Expr):
    """asafal(error) — Err variant of Parinam"""
    value: Expr

    def children(self) -> list[ASTNode]:
        return [self.value]


@dataclass
class ParallelExpr(Expr):
    """samanaantar [ expr1, expr2, ... ] — concurrent execution"""
    exprs: list[Expr]

    def children(self) -> list[ASTNode]:
        return list(self.exprs)
