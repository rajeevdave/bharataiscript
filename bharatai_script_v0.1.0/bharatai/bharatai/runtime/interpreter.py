"""
bharatai.runtime.interpreter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
BharatAI Script runtime interpreter.

The interpreter walks a type-checked, resolved AST and executes it.
Execution model:
- Synchronous at the Python level (async execution via concurrent.futures)
- Each ai{} block is a full inference round-trip
- Agent instances maintain their own execution context
- Approval blocks can simulate interactive human review (via console in MVP)

Environment:
- Global env: top-level declarations (agents, schemas, functions)
- Execution env: per-call variable bindings, supports closures
"""

from __future__ import annotations
import os
import time
import json
import concurrent.futures
from typing import Any, Optional
from dataclasses import dataclass

from bharatai.ast_nodes import (
    Program, SchemaDecl, AgentDecl, FunctionDecl,
    Block, Stmt, Expr,
    AssignStmt, ReturnStmt, ThrowStmt, BreakStmt, ContinueStmt,
    IfStmt, WhileStmt, ForEachStmt, MatchStmt, TryCatchStmt,
    ExprStmt, AIBlockStmt, ApprovalBlockStmt,
    IntLiteral, FloatLiteral, StringLiteral, BoolLiteral, NullLiteral,
    Identifier, BinaryOp, UnaryOp, CallExpr, MethodCallExpr,
    FieldAccessExpr, IndexExpr, ListLiteral, MapLiteral,
    InferenceExpr, EnvVaultExpr, SafalExpr, AsafalExpr, ParallelExpr,
)
from bharatai.ai_backend import (
    BackendRouter, InferenceRequest, InferenceResponse,
)
from bharatai.compiler.schema_validator import SchemaRegistry
from bharatai.errors import (
    SourceSpan, RuntimeError_, InferenceFailedError,
    SchemaValidationFailedError, ApprovalTimeoutError, ApprovalRejectedError,
    CostLimitExceededError,
)
from bharatai.security import PromptInjectionScanner, SecretHandle
from bharatai.telemetry import TelemetryCollector, EventKind
from bharatai.runtime.environment import Environment
from bharatai.runtime.values import (
    BASValue, ReturnSignal, BreakSignal, ContinueSignal, ThrowSignal,
    ResultValue, AgentInstance,
)


class Interpreter:
    """
    Tree-walking interpreter for BharatAI Script.

    Instantiate once per program execution. For concurrent agent
    executions, create separate Interpreter instances.
    """

    def __init__(
        self,
        program: Program,
        schema_registry: SchemaRegistry,
        telemetry: TelemetryCollector,
        backend_router: Optional[BackendRouter] = None,
        use_mock: bool = True,
        verbose: bool = False,
    ):
        self._program = program
        self._schema_registry = schema_registry
        self._telemetry = telemetry
        self._router = backend_router or BackendRouter(prefer_mock=use_mock)
        self._verbose = verbose
        self._injection_scanner = PromptInjectionScanner()
        self._agent_registry: dict[str, AgentDecl] = {}
        self._function_registry: dict[str, FunctionDecl] = {}
        self._global_env = Environment(name="global")
        self._setup_builtins()
        self._register_declarations()

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _setup_builtins(self) -> None:
        """Register built-in objects available to all BAS scripts."""

        class _Log:
            def __init__(self, verbose: bool):
                self._verbose = verbose

            def info(self, msg: str) -> None:
                print(f"  ℹ️  [INFO]  {msg}")

            def warn(self, msg: str) -> None:
                print(f"  ⚠️  [WARN]  {msg}")

            def error(self, msg: str) -> None:
                print(f"  ❌ [ERROR] {msg}")

            def audit(self, event: str) -> None:
                print(f"  📋 [AUDIT] {event}  t={time.time():.3f}")

            def debug(self, msg: str) -> None:
                if self._verbose:
                    print(f"  🔍 [DEBUG] {msg}")

        self._global_env.set("log", _Log(self._verbose))
        self._global_env.set("print", print)
        self._global_env.set("__telemetry__", self._telemetry)
        self._global_env.set("True", True)
        self._global_env.set("False", False)
        self._global_env.set("None", None)

    def _register_declarations(self) -> None:
        for schema in self._program.schemas:
            self._schema_registry.register(schema)

        for agent in self._program.agents:
            self._agent_registry[agent.name] = agent
            self._global_env.set(agent.name, AgentInstance(agent, self))

        for func in self._program.functions:
            self._function_registry[func.name] = func
            self._global_env.set(func.name, func)

    # ── Program Execution ─────────────────────────────────────────────────────

    def run(self) -> Any:
        """Run the program entry point (kaam mukhya)."""
        self._telemetry.emit(EventKind.WORKFLOW_START, {
            "workflow": self._telemetry.workflow
        })

        mukhya = self._function_registry.get("mukhya")
        if mukhya is None:
            raise RuntimeError_("No entry point found. Define 'kaam mukhya() { }'",
                                 error_code=__import__('bharatai.errors', fromlist=['ErrorCode']).ErrorCode.AGENT_FAILURE)

        result = self._call_function(mukhya, [], self._global_env)

        self._telemetry.emit(EventKind.WORKFLOW_END, {
            "workflow": self._telemetry.workflow,
            "result":   str(result),
        })
        return result

    # ── Function calls ────────────────────────────────────────────────────────

    def _call_function(self, func: FunctionDecl, args: list,
                        calling_env: Environment) -> Any:
        func_env = Environment(parent=self._global_env,
                               name=f"fn:{func.name}")

        # Bind parameters
        for i, param in enumerate(func.params):
            if i < len(args):
                func_env.set(param.name, args[i])
            elif param.default_val is not None:
                func_env.set(param.name,
                             self._eval_expr(param.default_val, calling_env))
            else:
                raise RuntimeError_(
                    f"Missing argument '{param.name}' for function '{func.name}'",
                    error_code=__import__('bharatai.errors', fromlist=['ErrorCode']).ErrorCode.AGENT_FAILURE,
                )

        result = self._exec_block(func.body, func_env)
        if isinstance(result, ReturnSignal):
            return result.value
        return result

    # ── Block & Statement Execution ──────────────────────────────────────────

    def _exec_block(self, block: Block, env: Environment) -> Any:
        block_env = Environment(parent=env, name="block")
        result = None
        for stmt in block.stmts:
            result = self._exec_stmt(stmt, block_env)
            if isinstance(result, (ReturnSignal, BreakSignal,
                                   ContinueSignal, ThrowSignal)):
                return result
        return result

    def _exec_stmt(self, stmt: Stmt, env: Environment) -> Any:

        if isinstance(stmt, AssignStmt):
            value = self._eval_expr(stmt.value, env)
            # If variable already exists in any enclosing scope, update it there.
            # Only create a new binding in the current scope if it doesn't exist yet.
            if not env.assign(stmt.name, value):
                env.set(stmt.name, value)
            return value

        if isinstance(stmt, ReturnStmt):
            value = self._eval_expr(stmt.value, env) if stmt.value else None
            return ReturnSignal(value)

        if isinstance(stmt, ThrowStmt):
            value = self._eval_expr(stmt.value, env)
            return ThrowSignal(value)

        if isinstance(stmt, BreakStmt):
            return BreakSignal()

        if isinstance(stmt, ContinueStmt):
            return ContinueSignal()

        if isinstance(stmt, ExprStmt):
            return self._eval_expr(stmt.expr, env)

        if isinstance(stmt, IfStmt):
            return self._exec_if(stmt, env)

        if isinstance(stmt, WhileStmt):
            return self._exec_while(stmt, env)

        if isinstance(stmt, ForEachStmt):
            return self._exec_foreach(stmt, env)

        if isinstance(stmt, MatchStmt):
            return self._exec_match(stmt, env)

        if isinstance(stmt, TryCatchStmt):
            return self._exec_try_catch(stmt, env)

        if isinstance(stmt, AIBlockStmt):
            # Store the ai block as a callable in the environment.
            # It executes when called via: karo block_name(optional_args)
            interp = self
            ai_stmt = stmt

            def _ai_callable(*args, **kwargs):
                # args/kwargs can pass additional bindings at call time
                return interp._exec_ai_block(ai_stmt, env)

            env.set(stmt.name, _ai_callable)
            return _ai_callable

        if isinstance(stmt, ApprovalBlockStmt):
            return self._exec_approval_block(stmt, env)

        return None

    def _exec_if(self, stmt: IfStmt, env: Environment) -> Any:
        cond = self._eval_expr(stmt.condition, env)
        if self._truthy(cond):
            return self._exec_block(stmt.then_block, env)
        for elif_cond, elif_block in stmt.elif_clauses:
            if self._truthy(self._eval_expr(elif_cond, env)):
                return self._exec_block(elif_block, env)
        if stmt.else_block:
            return self._exec_block(stmt.else_block, env)
        return None

    def _exec_while(self, stmt: WhileStmt, env: Environment) -> Any:
        while self._truthy(self._eval_expr(stmt.condition, env)):
            result = self._exec_block(stmt.body, env)
            if isinstance(result, BreakSignal):
                break
            if isinstance(result, ReturnSignal):
                return result
        return None

    def _exec_foreach(self, stmt: ForEachStmt, env: Environment) -> Any:
        iterable = self._eval_expr(stmt.iterable, env)
        if not hasattr(iterable, '__iter__'):
            raise RuntimeError_(
                f"Cannot iterate over {type(iterable).__name__}",
                error_code=__import__('bharatai.errors', fromlist=['ErrorCode']).ErrorCode.AGENT_FAILURE,
            )
        for item in iterable:
            loop_env = Environment(parent=env, name="foreach")
            loop_env.set(stmt.var_name, item)
            result = self._exec_block(stmt.body, loop_env)
            if isinstance(result, BreakSignal):
                break
            if isinstance(result, ReturnSignal):
                return result
        return None

    def _exec_match(self, stmt: MatchStmt, env: Environment) -> Any:
        subject = self._eval_expr(stmt.subject, env)
        for arm in stmt.arms:
            if arm.pattern is None:  # wildcard _
                return self._exec_block(arm.body, env)
            pattern_val = self._eval_expr(arm.pattern, env)
            if subject == pattern_val:
                return self._exec_block(arm.body, env)
        return None

    def _exec_try_catch(self, stmt: TryCatchStmt, env: Environment) -> Any:
        try:
            result = self._exec_block(stmt.try_block, env)
            # Handle ThrowSignal from within the block
            if isinstance(result, ThrowSignal):
                return self._handle_throw(result, stmt, env)
            return result
        except Exception as e:
            return self._handle_exception(e, stmt, env)
        finally:
            if stmt.finally_block:
                self._exec_block(stmt.finally_block, env)

    def _handle_throw(self, signal: ThrowSignal, stmt: TryCatchStmt,
                       env: Environment) -> Any:
        for error_type, var_name, catch_block in stmt.catch_clauses:
            # Simple type matching by class name
            thrown = signal.value
            if (error_type == type(thrown).__name__ or
                    error_type == "Exception" or
                    (isinstance(thrown, Exception) and
                     error_type in type(thrown).__mro__.__str__())):
                catch_env = Environment(parent=env, name="catch")
                catch_env.set(var_name, thrown)
                return self._exec_block(catch_block, catch_env)
        # Re-raise as ThrowSignal
        return signal

    def _handle_exception(self, e: Exception, stmt: TryCatchStmt,
                            env: Environment) -> Any:
        for error_type, var_name, catch_block in stmt.catch_clauses:
            type_name = type(e).__name__
            if (error_type == type_name or
                    error_type in ["Exception", "RuntimeError_"]):
                catch_env = Environment(parent=env, name="catch")
                catch_env.set(var_name, e)
                return self._exec_block(catch_block, catch_env)
        raise  # Re-raise if no matching catch

    # ── AI Block Execution ────────────────────────────────────────────────────

    def _exec_ai_block(self, stmt: AIBlockStmt, env: Environment) -> Any:
        """Execute an ai { } block against the AI backend."""

        # 1. Resolve bindings from current environment
        bound_vars: dict[str, Any] = {}
        for template_var, env_var in stmt.bindings.items():
            val = env.get(env_var)
            bound_vars[template_var] = val if val is not None else ""

        # Also inject all current-scope variables for prompt templates
        # (variables referenced as {var_name} in prompts)
        for name in env.all_names():
            if name not in bound_vars:
                val = env.get(name)
                if isinstance(val, (str, int, float, bool)):
                    bound_vars[name] = val

        # 2. Interpolate prompts
        user_prompt = self._interpolate_prompt(
            stmt.user_prompt or "", bound_vars, stmt.inject_protection,
            stmt.name, stmt.span
        )
        system_prompt = stmt.system_prompt  # system prompt is trusted

        # 3. Enforce cost limit (pre-check with estimate)
        if stmt.cost_limit is not None:
            estimated = self._estimate_cost(stmt.model, len(user_prompt) // 4)
            if estimated > stmt.cost_limit:
                raise CostLimitExceededError(
                    stmt.name, stmt.cost_limit, estimated, stmt.span
                )

        # 4. Build schema field hints for mock backend
        schema_fields: Optional[dict] = None
        if stmt.schema_name and self._schema_registry.has(stmt.schema_name):
            schema_fields = self._schema_to_field_hints(stmt.schema_name)

        # 5. Execute with retry logic
        last_error: Optional[Exception] = None
        for attempt in range(max(1, stmt.retries)):
            try:
                request = InferenceRequest(
                    model=stmt.model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    max_tokens=stmt.max_tokens,
                    temperature=stmt.temperature,
                    schema_name=stmt.schema_name,
                    schema_fields=schema_fields,
                )

                if self._verbose:
                    print(f"\n  🤖 [AI] Invoking '{stmt.name}' "
                          f"(model={stmt.model}, attempt={attempt+1})")

                response = self._router.route(stmt.provider, request)
                return self._process_ai_response(response, stmt)

            except Exception as e:
                last_error = e
                model = stmt.fallback_model or stmt.model
                if self._verbose:
                    print(f"  ⚠️  [AI] Attempt {attempt+1} failed: {e}")
                if attempt < stmt.retries - 1:
                    time.sleep(0.5 * (attempt + 1))  # exponential back-off

        raise InferenceFailedError(
            stmt.model,
            f"All {stmt.retries} attempts failed. Last error: {last_error}",
            stmt.span,
        )

    def _process_ai_response(self, response: InferenceResponse,
                               stmt: AIBlockStmt) -> Any:
        """Validate and record the AI response."""
        result = response.parsed or {"text": response.content}
        validation_pass = True

        # Schema validation
        if stmt.schema_name:
            try:
                result = self._schema_registry.validate(
                    stmt.schema_name, result, stmt.span
                )
            except SchemaValidationFailedError as e:
                validation_pass = False
                self._telemetry.record_error("SchemaValidationFailed", str(e))
                raise

        # Record telemetry
        self._telemetry.record_inference(
            block_name=stmt.name,
            model=response.model,
            provider=response.provider,
            in_tokens=response.input_tokens,
            out_tokens=response.output_tokens,
            latency_ms=response.latency_ms,
            cost_usd=response.cost_usd,
            schema=stmt.schema_name,
            validation_pass=validation_pass,
        )

        return result

    # ── Approval Block Execution ──────────────────────────────────────────────

    def _exec_approval_block(self, stmt: ApprovalBlockStmt,
                              env: Environment) -> Any:
        """
        Execute a manav_anumodan (human approval) block.

        In MVP: uses console I/O.
        In production: routes to Slack/email/webhook via channel config.
        """
        # Resolve data bindings
        data: dict = {}
        for key, expr in stmt.data_bindings.items():
            data[key] = self._eval_expr(expr, env)

        # Emit telemetry
        self._telemetry.emit(EventKind.APPROVAL_SENT, {
            "approval_name": stmt.name,
            "channel":       stmt.channel.kind,
            "urgency":       stmt.urgency,
            "message":       stmt.message,
        })

        # Route to channel
        outcome = self._dispatch_approval(stmt, data)

        # Record outcome
        self._telemetry.record_approval(
            approval_name=stmt.name,
            outcome=outcome,
            channel=stmt.channel.kind,
        )

        if outcome == "approved":
            if self._verbose:
                print(f"  ✅ [APPROVAL] '{stmt.name}' approved")
            return self._exec_block(stmt.on_approve, env)
        elif outcome == "rejected":
            if self._verbose:
                print(f"  ❌ [APPROVAL] '{stmt.name}' rejected")
            return self._exec_block(stmt.on_reject, env)
        else:  # timeout
            if self._verbose:
                print(f"  ⏱️  [APPROVAL] '{stmt.name}' timed out")
            return self._exec_block(stmt.on_timeout, env)

    def _dispatch_approval(self, stmt: ApprovalBlockStmt,
                            data: dict) -> str:
        """Dispatch approval request to the configured channel."""
        channel = stmt.channel

        if channel.kind == "console":
            return self._console_approval(stmt, data)
        elif channel.kind == "slack":
            # In MVP: fall back to console with slack info
            print(f"\n  📨 [SLACK → {channel.address}]")
            return self._console_approval(stmt, data)
        elif channel.kind == "auto_approve":
            # For automated testing
            return "approved"
        elif channel.kind == "auto_reject":
            return "rejected"
        else:
            return self._console_approval(stmt, data)

    def _console_approval(self, stmt: ApprovalBlockStmt,
                           data: dict) -> str:
        """Interactive console approval for MVP."""
        print("\n" + "─" * 60)
        print(f"  🙋 MANAV ANUMODAN (Human Approval Required)")
        print(f"  Block: {stmt.name}")
        print(f"  Urgency: {stmt.urgency}")
        print(f"  Message: {stmt.message}")
        if data:
            print("  Data:")
            for k, v in data.items():
                if isinstance(v, dict):
                    print(f"    {k}: {json.dumps(v, ensure_ascii=False, indent=6)}")
                else:
                    print(f"    {k}: {v}")
        print("─" * 60)

        # Check for auto-approve environment variable (for CI/testing)
        auto = os.environ.get("BAS_AUTO_APPROVE", "")
        if auto.lower() in ("1", "true", "yes"):
            print("  [AUTO-APPROVE enabled via BAS_AUTO_APPROVE]")
            return "approved"

        try:
            response = input("  Approve? [y/n/t(timeout)]: ").strip().lower()
            if response in ('y', 'yes', 'approve'):
                return "approved"
            elif response in ('n', 'no', 'reject'):
                return "rejected"
            else:
                return "timeout"
        except (EOFError, KeyboardInterrupt):
            return "approved"  # Non-interactive environments: auto-approve

    # ── Expression Evaluation ─────────────────────────────────────────────────

    def _eval_expr(self, expr: Expr, env: Environment) -> Any:

        if isinstance(expr, IntLiteral):
            return expr.value
        if isinstance(expr, FloatLiteral):
            return expr.value
        if isinstance(expr, BoolLiteral):
            return expr.value
        if isinstance(expr, NullLiteral):
            return None

        if isinstance(expr, StringLiteral):
            if expr.is_template:
                return self._interpolate_template(expr.value, env)
            return expr.value

        if isinstance(expr, Identifier):
            return self._resolve_identifier(expr.name, env)

        if isinstance(expr, BinaryOp):
            return self._eval_binary(expr, env)

        if isinstance(expr, UnaryOp):
            return self._eval_unary(expr, env)

        if isinstance(expr, CallExpr):
            return self._eval_call(expr, env)

        if isinstance(expr, MethodCallExpr):
            return self._eval_method_call(expr, env)

        if isinstance(expr, FieldAccessExpr):
            return self._eval_field_access(expr, env)

        if isinstance(expr, IndexExpr):
            obj = self._eval_expr(expr.obj, env)
            idx = self._eval_expr(expr.index, env)
            if isinstance(obj, (list, tuple)) and isinstance(idx, int):
                return obj[idx]
            if isinstance(obj, dict):
                return obj.get(idx)
            raise RuntimeError_(
                f"Cannot index {type(obj).__name__} with {type(idx).__name__}",
                error_code=__import__('bharatai.errors', fromlist=['ErrorCode']).ErrorCode.AGENT_FAILURE,
            )

        if isinstance(expr, ListLiteral):
            return [self._eval_expr(e, env) for e in expr.elements]

        if isinstance(expr, MapLiteral):
            result = {}
            for k, v in expr.pairs:
                key = self._eval_expr(k, env)
                val = self._eval_expr(v, env)
                result[key] = val
            return result

        if isinstance(expr, InferenceExpr):
            return self._eval_inference_expr(expr, env)

        if isinstance(expr, SafalExpr):
            return ResultValue(ok=True, value=self._eval_expr(expr.value, env))

        if isinstance(expr, AsafalExpr):
            return ResultValue(ok=False, value=self._eval_expr(expr.value, env))

        if isinstance(expr, EnvVaultExpr):
            secret_val = os.environ.get(expr.key, "")
            return SecretHandle(expr.key, secret_val)

        if isinstance(expr, ParallelExpr):
            return self._eval_parallel(expr, env)

        return None

    def _resolve_identifier(self, name: str, env: Environment) -> Any:
        val = env.get(name)
        if val is None:
            # Check global env
            val = self._global_env.get(name)
        return val

    def _eval_binary(self, expr: BinaryOp, env: Environment) -> Any:
        left  = self._eval_expr(expr.left,  env)
        right = self._eval_expr(expr.right, env)
        op = expr.op

        if op == "+":
            if isinstance(left, str) or isinstance(right, str):
                return str(left) + str(right)
            return left + right
        if op == "-":  return left - right
        if op == "*":  return left * right
        if op == "/":  return left / right if right != 0 else None
        if op == "%":  return left % right
        if op == "==": return left == right
        if op == "!=": return left != right
        if op == "<":  return left < right
        if op == ">":  return left > right
        if op == "<=": return left <= right
        if op == ">=": return left >= right
        if op == "&&": return self._truthy(left) and self._truthy(right)
        if op == "||": return self._truthy(left) or self._truthy(right)
        return None

    def _eval_unary(self, expr: UnaryOp, env: Environment) -> Any:
        operand = self._eval_expr(expr.operand, env)
        if expr.op == "!":
            return not self._truthy(operand)
        if expr.op == "-":
            return -operand
        return operand

    def _eval_call(self, expr: CallExpr, env: Environment) -> Any:
        # Special case: karo Agent.chalao({...})
        # callee is a MethodCallExpr — delegate directly
        if isinstance(expr.callee, MethodCallExpr):
            return self._eval_method_call(expr.callee, env)

        callee = self._eval_expr(expr.callee, env)
        args = [self._eval_expr(a, env) for a in expr.args]

        if isinstance(callee, FunctionDecl):
            return self._call_function(callee, args, env)

        if isinstance(callee, AgentInstance):
            return callee.chalao(args[0] if args else {})

        if callable(callee):
            return callee(*args)

        raise RuntimeError_(
            f"'{type(callee).__name__}' is not callable",
            error_code=__import__('bharatai.errors', fromlist=['ErrorCode']).ErrorCode.AGENT_FAILURE,
        )

    def _eval_method_call(self, expr: MethodCallExpr, env: Environment) -> Any:
        obj = self._eval_expr(expr.obj, env)
        args = [self._eval_expr(a, env) for a in expr.args]
        method = expr.method

        if isinstance(obj, AgentInstance):
            if method == "chalao":
                return obj.chalao(args[0] if args else {})

        if isinstance(obj, list):
            if method == "jodo":
                obj.append(args[0]); return None
            if method == "lambai":
                return len(obj)
            if method in ("pop", "remove", "clear", "sort"):
                return getattr(obj, method)(*args)

        if isinstance(obj, dict):
            if method == "keys":   return list(obj.keys())
            if method == "values": return list(obj.values())
            if method == "get":    return obj.get(*args)

        if isinstance(obj, str):
            if method == "lambai": return len(obj)
            if method == "upar":   return obj.upper()
            if method == "neeche": return obj.lower()
            if method == "kata":   return obj.strip()
            return getattr(obj, method)(*args)

        # Telemetry object methods
        if hasattr(obj, method):
            return getattr(obj, method)(*args)

        raise RuntimeError_(
            f"Method '{method}' not found on {type(obj).__name__}",
            error_code=__import__('bharatai.errors', fromlist=['ErrorCode']).ErrorCode.AGENT_FAILURE,
        )

    def _eval_field_access(self, expr: FieldAccessExpr, env: Environment) -> Any:
        obj = self._eval_expr(expr.obj, env)
        field = expr.field

        if isinstance(obj, dict):
            return obj.get(field)

        if isinstance(obj, AgentInstance):
            return getattr(obj, field, None)

        if hasattr(obj, field):
            return getattr(obj, field)

        return None

    def _eval_inference_expr(self, expr: InferenceExpr, env: Environment) -> Any:
        """Short-form: text ~~> Schema using "model" """
        input_val = self._eval_expr(expr.input_expr, env)
        prompt = str(input_val)
        model = expr.model or "claude-sonnet-4"

        schema_fields: Optional[dict] = None
        if self._schema_registry.has(expr.schema_name):
            schema_fields = self._schema_to_field_hints(expr.schema_name)

        request = InferenceRequest(
            model=model,
            system_prompt=None,
            user_prompt=prompt,
            max_tokens=1024,
            temperature=0.7,
            schema_name=expr.schema_name,
            schema_fields=schema_fields,
        )
        response = self._router.route("anthropic", request)
        result = response.parsed or {"text": response.content}

        if self._schema_registry.has(expr.schema_name):
            result = self._schema_registry.validate(
                expr.schema_name, result, expr.span
            )
        return result

    def _eval_parallel(self, expr: ParallelExpr, env: Environment) -> list:
        """Execute expressions concurrently using thread pool."""
        results = []
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=len(expr.exprs)) as executor:
            futures = [
                executor.submit(self._eval_expr, e, env)
                for e in expr.exprs
            ]
            for f in concurrent.futures.as_completed(futures):
                results.append(f.result())
        return results

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _interpolate_prompt(self, template: str, bindings: dict,
                             protection_level: str, block_name: str,
                             span) -> str:
        """
        Interpolate {variable} slots in prompt templates.
        Scans each bound value for injection patterns before interpolation.
        """
        result = template
        for key, value in bindings.items():
            if isinstance(value, str):
                # Scan for injection
                matches = self._injection_scanner.scan(value, protection_level)
                if matches:
                    from bharatai.errors import PromptInjectionDetectedError
                    raise PromptInjectionDetectedError(
                        matches[0].pattern_name, block_name, span
                    )
                sanitized = self._injection_scanner.sanitize(value)
                result = result.replace(f"{{{key}}}", sanitized)
            else:
                result = result.replace(f"{{{key}}}", str(value))
        return result

    def _interpolate_template(self, template: str, env: Environment) -> str:
        """Interpolate {var} references in a string literal."""
        result = template
        for name in env.all_names():
            val = env.get(name)
            if isinstance(val, (str, int, float, bool)):
                result = result.replace(f"{{{name}}}", str(val))
        return result

    def _schema_to_field_hints(self, schema_name: str) -> dict:
        """Convert schema declaration to field hints for mock backend."""
        schema = self._schema_registry.get_schema(schema_name)
        hints = {}
        for field in schema.fields:
            from bharatai.ast_nodes import SimpleType, GenericType
            type_name = (field.type_expr.name
                         if isinstance(field.type_expr, SimpleType)
                         else field.type_expr.base
                         if isinstance(field.type_expr, GenericType)
                         else "Vakya")

            constraints = {}
            for c in field.constraints:
                from bharatai.ast_nodes import ConstraintKind
                if c.kind == ConstraintKind.IN_SET:
                    constraints["in_set"] = c.value
                elif c.kind == ConstraintKind.IN_RANGE:
                    constraints["in_range"] = c.value
                elif c.kind == ConstraintKind.MIN_LENGTH:
                    constraints["min_length"] = c.value
                elif c.kind == ConstraintKind.MAX_LENGTH:
                    constraints["max_length"] = c.value

            hints[field.name] = {
                "type": type_name,
                "optional": field.optional,
                "constraints": constraints,
            }
        return hints

    def _estimate_cost(self, model: str, prompt_tokens: int) -> float:
        costs = {
            "claude-opus-4":   0.015,
            "claude-sonnet-4": 0.003,
            "claude-haiku-4":  0.00025,
        }
        rate = costs.get(model, 0.003)
        return (prompt_tokens / 1000) * rate

    @staticmethod
    def _truthy(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        if isinstance(value, (str, list, dict)):
            return len(value) > 0
        return True
