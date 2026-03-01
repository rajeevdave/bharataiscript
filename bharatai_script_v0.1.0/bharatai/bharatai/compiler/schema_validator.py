"""
bharatai.compiler.schema_validator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Runtime schema validation for AI inference output.

Converts BAS SchemaDecl nodes into Python-native validation logic.
No external jsonschema dependency — implements the BAS constraint subset
natively using only stdlib.
"""

from __future__ import annotations
from typing import Any
from bharatai.ast_nodes import (
    SchemaDecl, SchemaField, Constraint, ConstraintKind,
    SimpleType, GenericType, OptionalType,
)
from bharatai.errors import SchemaValidationFailedError, SourceSpan


class FieldViolation:
    def __init__(self, field: str, message: str):
        self.field = field
        self.message = message

    def __str__(self) -> str:
        return f"field '{self.field}': {self.message}"


class SchemaValidator:
    """
    Validates a Python dict against a BAS SchemaDecl.
    Used at runtime to validate AI inference output.
    """

    def __init__(self, schema: SchemaDecl):
        self._schema = schema

    def validate(self, data: Any,
                 span: SourceSpan | None = None) -> dict:
        """
        Validate data against schema.
        Returns the validated (and type-coerced) dict.
        Raises SchemaValidationFailedError on violation.
        """
        if not isinstance(data, dict):
            raise SchemaValidationFailedError(
                self._schema.name,
                [f"Expected object, got {type(data).__name__}"],
                span,
            )

        violations: list[str] = []
        result: dict = {}

        for field in self._schema.fields:
            if field.name not in data:
                if not field.optional:
                    violations.append(f"Required field '{field.name}' is missing")
                else:
                    result[field.name] = None
                continue

            raw_value = data[field.name]
            coerced, viols = self._validate_field(field, raw_value)
            violations.extend(viols)
            result[field.name] = coerced

        # Check for unknown fields (strict mode)
        known_names = {f.name for f in self._schema.fields}
        for key in data:
            if key not in known_names:
                # Permissive: include extra fields without error
                result[key] = data[key]

        if violations:
            raise SchemaValidationFailedError(
                self._schema.name, violations, span
            )
        return result

    def _validate_field(self, field: SchemaField,
                        value: Any) -> tuple[Any, list[str]]:
        violations: list[str] = []
        coerced = value

        # Type check
        type_name = self._type_name(field.type_expr)
        coerced, type_viols = self._coerce_type(type_name, value, field.name)
        violations.extend(type_viols)

        if not type_viols:
            # Apply constraints only if type check passed
            for constraint in field.constraints:
                cv = self._check_constraint(field.name, coerced, constraint)
                if cv:
                    violations.append(cv)

        return coerced, violations

    def _coerce_type(self, type_name: str, value: Any,
                     field_name: str) -> tuple[Any, list[str]]:
        """Attempt to coerce value to the declared type."""
        violations: list[str] = []

        if type_name in ("Sankhya", "int"):
            if isinstance(value, float) and value.is_integer():
                return int(value), []
            if isinstance(value, int):
                return value, []
            try:
                return int(value), []
            except (ValueError, TypeError):
                violations.append(
                    f"'{field_name}' expected Sankhya (integer), got {type(value).__name__}: {value!r}"
                )
                return value, violations

        if type_name in ("Dasha", "float"):
            if isinstance(value, (int, float)):
                return float(value), []
            try:
                return float(value), []
            except (ValueError, TypeError):
                violations.append(
                    f"'{field_name}' expected Dasha (float), got {type(value).__name__}: {value!r}"
                )
                return value, violations

        if type_name in ("Vakya", "str", "string"):
            if isinstance(value, str):
                return value, []
            violations.append(
                f"'{field_name}' expected Vakya (string), got {type(value).__name__}"
            )
            return value, violations

        if type_name == "Bool":
            if isinstance(value, bool):
                return value, []
            if isinstance(value, str):
                if value.lower() in ("true", "sach"):
                    return True, []
                if value.lower() in ("false", "jhooth"):
                    return False, []
            violations.append(
                f"'{field_name}' expected Bool, got {type(value).__name__}: {value!r}"
            )
            return value, violations

        if type_name in ("Suchi", "list"):
            if isinstance(value, list):
                return value, []
            violations.append(f"'{field_name}' expected Suchi (list), got {type(value).__name__}")
            return value, violations

        if type_name in ("Naksha", "dict"):
            if isinstance(value, dict):
                return value, []
            violations.append(f"'{field_name}' expected Naksha (map), got {type(value).__name__}")
            return value, violations

        # User-defined schema type — accept any dict (nested validation not done at this level)
        return value, []

    def _check_constraint(self, field_name: str, value: Any,
                           constraint: Constraint) -> str | None:
        """Return violation message or None if constraint passes."""

        if constraint.kind == ConstraintKind.IN_SET:
            allowed: set = constraint.value
            if value not in allowed:
                return (f"'{field_name}' value {value!r} not in allowed set: "
                        f"{sorted(str(v) for v in allowed)}")

        elif constraint.kind == ConstraintKind.IN_RANGE:
            lo, hi = constraint.value
            if not (lo <= value <= hi):
                return f"'{field_name}' value {value} not in range [{lo}, {hi}]"

        elif constraint.kind == ConstraintKind.MIN_LENGTH:
            if hasattr(value, '__len__') and len(value) < constraint.value:
                return (f"'{field_name}' length {len(value)} < "
                        f"min_length {constraint.value}")

        elif constraint.kind == ConstraintKind.MAX_LENGTH:
            if hasattr(value, '__len__') and len(value) > constraint.value:
                return (f"'{field_name}' length {len(value)} > "
                        f"max_length {constraint.value}")

        return None

    def _type_name(self, type_expr) -> str:
        if isinstance(type_expr, SimpleType):
            return type_expr.name
        if isinstance(type_expr, GenericType):
            return type_expr.base
        if isinstance(type_expr, OptionalType):
            return self._type_name(type_expr.inner)
        return "unknown"


# ──────────────────────────────────────────────────────────────────────────────
# Schema Registry
# ──────────────────────────────────────────────────────────────────────────────

class SchemaRegistry:
    """
    Holds all SchemaDecl instances and their validators.
    Populated during compilation and queried at runtime.
    """

    def __init__(self):
        self._schemas: dict[str, SchemaDecl] = {}
        self._validators: dict[str, SchemaValidator] = {}

    def register(self, schema: SchemaDecl) -> None:
        self._schemas[schema.name] = schema
        self._validators[schema.name] = SchemaValidator(schema)

    def has(self, name: str) -> bool:
        return name in self._schemas

    def get_schema(self, name: str) -> SchemaDecl:
        if name not in self._schemas:
            raise KeyError(f"Schema '{name}' not found in registry")
        return self._schemas[name]

    def get_validator(self, name: str) -> SchemaValidator:
        if name not in self._validators:
            raise KeyError(f"Schema '{name}' has no validator")
        return self._validators[name]

    def validate(self, schema_name: str, data: Any,
                 span=None) -> dict:
        validator = self.get_validator(schema_name)
        return validator.validate(data, span)
