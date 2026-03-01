"""Unit tests for Schema Validator and Runtime Interpreter."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import unittest
from bharatai.lexer import Lexer
from bharatai.parser import Parser
from bharatai.compiler.pipeline import CompilerPipeline
from bharatai.compiler.schema_validator import SchemaValidator, SchemaRegistry
from bharatai.runtime import Interpreter
from bharatai.telemetry import TelemetryCollector
from bharatai.errors import SchemaValidationFailedError, SourceSpan
from bharatai.ast_nodes import (
    SchemaDecl, SchemaField, Constraint, ConstraintKind,
    SimpleType, SourceSpan as SP,
)
from bharatai.errors import SourceSpan


def make_span() -> SourceSpan:
    return SourceSpan("<test>", 1, 1, 1, 1)


def make_simple_schema(name: str, fields: list[tuple]) -> SchemaDecl:
    """Helper: create a SchemaDecl programmatically."""
    schema_fields = []
    for fname, ftype, constraints, optional in fields:
        schema_fields.append(SchemaField(
            span=make_span(),
            name=fname,
            type_expr=SimpleType(span=make_span(), name=ftype),
            constraints=constraints,
            optional=optional,
        ))
    return SchemaDecl(span=make_span(), name=name, fields=schema_fields)


def run_script(source: str, auto_approve: bool = True) -> any:
    """Compile and run a BAS script, return result."""
    if auto_approve:
        os.environ["BAS_AUTO_APPROVE"] = "1"
    pipeline = CompilerPipeline()
    result = pipeline.compile(source, "<test>")
    assert result.success, f"Compile failed: {result.errors}"
    telemetry = TelemetryCollector("test", output_mode="silent")
    interp = Interpreter(
        program=result.program,
        schema_registry=result.schema_registry,
        telemetry=telemetry,
        use_mock=True,
        verbose=False,
    )
    return interp.run()


class TestSchemaValidator(unittest.TestCase):

    def _make_validator(self, fields: list[tuple]) -> SchemaValidator:
        schema = make_simple_schema("TestSchema", fields)
        return SchemaValidator(schema)

    def test_valid_string_field(self):
        v = self._make_validator([("naam", "Vakya", [], False)])
        result = v.validate({"naam": "Arjun"})
        self.assertEqual(result["naam"], "Arjun")

    def test_valid_int_field(self):
        v = self._make_validator([("umer", "Sankhya", [], False)])
        result = v.validate({"umer": 25})
        self.assertEqual(result["umer"], 25)

    def test_float_coercion_from_int(self):
        v = self._make_validator([("score", "Dasha", [], False)])
        result = v.validate({"score": 1})
        self.assertAlmostEqual(result["score"], 1.0)

    def test_bool_field(self):
        v = self._make_validator([("active", "Bool", [], False)])
        result = v.validate({"active": True})
        self.assertTrue(result["active"])

    def test_missing_required_field_raises(self):
        v = self._make_validator([("naam", "Vakya", [], False)])
        with self.assertRaises(SchemaValidationFailedError):
            v.validate({})

    def test_missing_optional_field_returns_none(self):
        v = self._make_validator([("note", "Vakya", [], True)])
        result = v.validate({})
        self.assertIsNone(result["note"])

    def test_in_set_constraint_valid(self):
        c = Constraint(make_span(), ConstraintKind.IN_SET,
                       {"low", "medium", "high"})
        v = self._make_validator([("level", "Vakya", [c], False)])
        result = v.validate({"level": "medium"})
        self.assertEqual(result["level"], "medium")

    def test_in_set_constraint_invalid_raises(self):
        c = Constraint(make_span(), ConstraintKind.IN_SET,
                       {"low", "medium", "high"})
        v = self._make_validator([("level", "Vakya", [c], False)])
        with self.assertRaises(SchemaValidationFailedError):
            v.validate({"level": "extreme"})

    def test_in_range_constraint_valid(self):
        c = Constraint(make_span(), ConstraintKind.IN_RANGE, (0.0, 1.0))
        v = self._make_validator([("score", "Dasha", [c], False)])
        result = v.validate({"score": 0.75})
        self.assertAlmostEqual(result["score"], 0.75)

    def test_in_range_constraint_invalid_raises(self):
        c = Constraint(make_span(), ConstraintKind.IN_RANGE, (0.0, 1.0))
        v = self._make_validator([("score", "Dasha", [c], False)])
        with self.assertRaises(SchemaValidationFailedError):
            v.validate({"score": 1.5})

    def test_min_length_constraint(self):
        c = Constraint(make_span(), ConstraintKind.MIN_LENGTH, 2)
        v = self._make_validator([("items", "Suchi", [c], False)])
        with self.assertRaises(SchemaValidationFailedError):
            v.validate({"items": ["only_one"]})

    def test_max_length_constraint(self):
        c = Constraint(make_span(), ConstraintKind.MAX_LENGTH, 2)
        v = self._make_validator([("items", "Suchi", [c], False)])
        with self.assertRaises(SchemaValidationFailedError):
            v.validate({"items": ["a", "b", "c"]})

    def test_non_dict_input_raises(self):
        v = self._make_validator([("x", "Vakya", [], False)])
        with self.assertRaises(SchemaValidationFailedError):
            v.validate("not a dict")

    def test_extra_fields_are_passed_through(self):
        v = self._make_validator([("naam", "Vakya", [], False)])
        result = v.validate({"naam": "Arjun", "extra": "value"})
        self.assertEqual(result["extra"], "value")

    def test_multiple_violations_reported(self):
        v = self._make_validator([
            ("naam", "Vakya", [], False),
            ("umer", "Sankhya", [], False),
        ])
        try:
            v.validate({})
            self.fail("Should have raised")
        except SchemaValidationFailedError as e:
            # Should mention both missing fields
            self.assertIn("naam", str(e))
            self.assertIn("umer", str(e))


class TestSchemaRegistry(unittest.TestCase):

    def test_register_and_retrieve(self):
        registry = SchemaRegistry()
        schema = make_simple_schema("Foo", [("x", "Vakya", [], False)])
        registry.register(schema)
        self.assertTrue(registry.has("Foo"))
        self.assertFalse(registry.has("Bar"))

    def test_validate_via_registry(self):
        registry = SchemaRegistry()
        schema = make_simple_schema("Foo", [("x", "Vakya", [], False)])
        registry.register(schema)
        result = registry.validate("Foo", {"x": "hello"})
        self.assertEqual(result["x"], "hello")

    def test_unknown_schema_raises(self):
        registry = SchemaRegistry()
        with self.assertRaises(KeyError):
            registry.get_schema("DoesNotExist")


class TestInterpreterBasics(unittest.TestCase):

    def test_hello_world(self):
        # Should not raise
        run_script("""
kaam mukhya() {
    x = "Namaste"
    wapas x
}
""")

    def test_arithmetic(self):
        run_script("""
kaam mukhya() {
    a = 10
    b = 5
    c = a + b
    d = a * b
    e = a - b
}
""")

    def test_string_concatenation(self):
        run_script("""
kaam mukhya() {
    s = "Hello" + " " + "World"
}
""")

    def test_boolean_logic(self):
        run_script("""
kaam mukhya() {
    a = sach
    b = jhooth
    c = a && b
    d = a || b
    e = !a
}
""")

    def test_if_true_branch(self):
        run_script("""
kaam mukhya() {
    x = 10
    yadi (x > 5) {
        y = "big"
    } warna {
        y = "small"
    }
}
""")

    def test_while_loop(self):
        run_script("""
kaam mukhya() {
    i = 0
    jabtak (i < 3) {
        i = i + 1
    }
}
""")

    def test_foreach_loop(self):
        run_script("""
kaam mukhya() {
    suchi = [1, 2, 3]
    total = 0
    pratyek item mein suchi {
        total = total + item
    }
}
""")

    def test_function_call(self):
        run_script("""
kaam add(a: Sankhya, b: Sankhya) -> Sankhya {
    wapas a + b
}
kaam mukhya() {
    result = karo add(3, 4)
}
""")

    def test_match_statement(self):
        run_script("""
kaam mukhya() {
    status = "active"
    milaan status {
        "active"   => { x = 1 }
        "inactive" => { x = 2 }
        _          => { x = 0 }
    }
}
""")

    def test_list_operations(self):
        run_script("""
kaam mukhya() {
    items = ["a", "b", "c"]
    items.jodo("d")
}
""")

    def test_map_literal(self):
        run_script("""
kaam mukhya() {
    m = {"key": "value", "num": 42}
    v = m["key"]
}
""")


class TestInterpreterAIBlock(unittest.TestCase):

    def test_ai_block_executes_with_mock(self):
        run_script("""
schema TestOut {
    result: Vakya,
    score:  Dasha in 0.0..1.0
}
kaam mukhya() {
    ai test_ai {
        model:    "claude-haiku-4"
        provider: anthropic
        prompt:   "Test prompt"
        schema:   TestOut
    }
    out = karo test_ai()
}
""")

    def test_ai_block_schema_validation(self):
        # Should succeed — mock generates conformant output
        run_script("""
schema Strict {
    naam:   Vakya,
    level:  Vakya in ["low", "medium", "high"],
    score:  Dasha in 0.0..1.0
}
kaam mukhya() {
    ai strict_test {
        model:    "claude-haiku-4"
        provider: anthropic
        prompt:   "Classify this input"
        schema:   Strict
    }
    result = karo strict_test()
}
""")

    def test_try_catch_handles_errors(self):
        run_script("""
kaam mukhya() {
    sambhaal {
        phenko Exception("test error")
    } pakad Exception kya e {
        handled = sach
    }
}
""")


class TestInterpreterApproval(unittest.TestCase):

    def setUp(self):
        os.environ["BAS_AUTO_APPROVE"] = "1"

    def test_approval_block_auto_approves(self):
        run_script("""
kaam mukhya() {
    manav_anumodan test_approval {
        message:     "Auto approve test"
        channel:     auto_approve("")
        samay_seema: 5s
        urgency:     "neeche"
        anumodat     { approved = sach }
        asveekar     { approved = jhooth }
        samay_samaapt { approved = jhooth }
    }
}
""")

    def test_confidence_routing_high(self):
        """High confidence → should not need human approval."""
        run_script("""
schema Analysis {
    result:    Vakya,
    confidence: Dasha in 0.0..1.0
}
kaam mukhya() {
    ai run_analysis {
        model:    "claude-haiku-4"
        provider: anthropic
        prompt:   "Quick test"
        schema:   Analysis
    }
    out = karo run_analysis()
    conf = out["confidence"]
    yadi (conf >= 0.8) {
        log.info("High confidence auto-process")
    } warna {
        log.info("Lower confidence")
    }
}
""")


class TestCompilerPipeline(unittest.TestCase):

    def test_compile_success(self):
        pipeline = CompilerPipeline()
        result = pipeline.compile("kaam mukhya() { }", "<test>")
        self.assertTrue(result.success)
        self.assertIsNotNone(result.program)
        self.assertEqual(len(result.errors), 0)

    def test_compile_undefined_schema_fails(self):
        pipeline = CompilerPipeline()
        result = pipeline.compile("""
kaam mukhya() {
    ai test {
        model:    "claude-haiku-4"
        provider: anthropic
        prompt:   "Test"
        schema:   NonExistentSchema
    }
}
""", "<test>")
        self.assertFalse(result.success)
        self.assertGreater(len(result.errors), 0)

    def test_compile_syntax_error_fails(self):
        pipeline = CompilerPipeline()
        result = pipeline.compile("kaam mukhya( { }", "<test>")
        self.assertFalse(result.success)

    def test_compile_empty_program_fails(self):
        """No mukhya function — compile succeeds but runtime would fail."""
        pipeline = CompilerPipeline()
        result = pipeline.compile("schema Foo { x: Vakya }", "<test>")
        # Compile itself passes (no mukhya is a runtime not compile error)
        self.assertTrue(result.success)


if __name__ == "__main__":
    unittest.main(verbosity=2)
