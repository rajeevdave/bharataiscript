"""bharatai.runtime.values — Runtime value types and control flow signals."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from bharatai.ast_nodes import AgentDecl
    from bharatai.runtime.interpreter import Interpreter


# ── Control Flow Signals ──────────────────────────────────────────────────────
# These are not exceptions — they are returned up the call stack.

@dataclass
class ReturnSignal:
    value: Any

@dataclass
class BreakSignal:
    pass

@dataclass
class ContinueSignal:
    pass

@dataclass
class ThrowSignal:
    value: Any


# ── Language Values ──────────────────────────────────────────────────────────

@dataclass
class BASValue:
    """Wrapper for typed BAS values (used for future type propagation)."""
    value: Any
    type_name: str


@dataclass
class ResultValue:
    """
    Parinam<T,E> — Result type.
    safal(v) → ResultValue(ok=True, value=v)
    asafal(e) → ResultValue(ok=False, value=e)
    """
    ok: bool
    value: Any

    def is_safal(self) -> bool:
        return self.ok

    def is_asafal(self) -> bool:
        return not self.ok

    def unwrap(self) -> Any:
        if not self.ok:
            raise ValueError(f"Called unwrap() on asafal: {self.value}")
        return self.value


class AgentInstance:
    """
    Runtime instance of an agent declaration.
    Wraps the AgentDecl and provides the chalao() method for invocation.
    """

    def __init__(self, decl: "AgentDecl", interpreter: "Interpreter"):
        self._decl = decl
        self._interpreter = interpreter

    @property
    def name(self) -> str:
        return self._decl.name

    @property
    def rol(self) -> str:
        return self._decl.rol

    def chalao(self, input_data: dict) -> Any:
        """
        Execute the agent with the given input.

        For MVP: Creates a synthetic AIBlockStmt and executes it,
        using the agent's model, schema_out, and rol as system prompt.
        """
        from bharatai.ast_nodes import AIBlockStmt
        from bharatai.errors import SourceSpan

        span = SourceSpan("<agent>", 0, 0, 0, 0)

        # Serialize input as prompt
        import json
        input_json = json.dumps(input_data, ensure_ascii=False, indent=2)
        user_prompt = f"Neeche diye gaye input par kaarya karein:\n{input_json}"

        # Build system prompt from agent rol
        system = (f"Aap ek {self._decl.rol} hain. "
                  f"Apna kaam JSON format mein dein.")
        if self._decl.goal:
            system += f" Goal: {self._decl.goal}"

        block = AIBlockStmt(
            span=span,
            name=f"agent_{self._decl.name}",
            model=self._decl.model,
            provider="anthropic",
            system_prompt=system,
            user_prompt=user_prompt,
            schema_name=self._decl.schema_out,
            max_tokens=2048,
            temperature=0.7,
            timeout_s=60.0,
            retries=2,
            fallback_model=None,
            inject_protection="madhyam",
            cost_limit=None,
            bindings={},
        )

        return self._interpreter._exec_ai_block(block, self._interpreter._global_env)
