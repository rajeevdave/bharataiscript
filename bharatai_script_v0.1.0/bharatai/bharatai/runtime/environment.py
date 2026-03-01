"""bharatai.runtime.environment — Lexical environment for variable storage."""
from __future__ import annotations
from typing import Any, Optional


class Environment:
    """Lexical scope with parent chain."""

    def __init__(self, parent: Optional["Environment"] = None, name: str = ""):
        self._bindings: dict[str, Any] = {}
        self.parent = parent
        self.name = name

    def set(self, name: str, value: Any) -> None:
        self._bindings[name] = value

    def get(self, name: str) -> Optional[Any]:
        if name in self._bindings:
            return self._bindings[name]
        if self.parent:
            return self.parent.get(name)
        return None

    def assign(self, name: str, value: Any) -> bool:
        """Assign to existing binding (walks scope chain). Returns True if found."""
        if name in self._bindings:
            self._bindings[name] = value
            return True
        if self.parent:
            return self.parent.assign(name, value)
        return False

    def all_names(self) -> list[str]:
        names = list(self._bindings.keys())
        if self.parent:
            names.extend(self.parent.all_names())
        return names
