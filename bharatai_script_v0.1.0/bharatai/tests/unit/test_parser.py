"""Unit tests for BharatAI Script Parser."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import unittest
from bharatai.lexer import Lexer
from bharatai.parser import Parser
from bharatai.ast_nodes import (
    Program, SchemaDecl, SchemaField, AgentDecl, FunctionDecl,
    Block, IfStmt, WhileStmt, ForEachStmt, MatchStmt, TryCatchStmt,
    AIBlockStmt, ApprovalBlockStmt, AssignStmt, ReturnStmt,
    BinaryOp, Identifier, IntLiteral, FloatLiteral, StringLiteral,
    BoolLiteral, ListLiteral, MapLiteral, CallExpr, ConstraintKind,
    SimpleType, GenericType,
)
from bharatai.errors import MissingTokenError, UnexpectedTokenError


def parse(source: str) -> Program:
    tokens = Lexer(source, "<test>").tokenize()
    return Parser(tokens, "<test>").parse()


class TestParserSchemas(unittest.TestCase):

    def test_simple_schema(self):
        prog = parse("""
schema Person {
    naam: Vakya,
    umer: Sankhya
}
kaam mukhya() { }
""")
        self.assertEqual(len(prog.schemas), 1)
        schema = prog.schemas[0]
        self.assertEqual(schema.name, "Person")
        self.assertEqual(len(schema.fields), 2)
        self.assertEqual(schema.fields[0].name, "naam")
        self.assertEqual(schema.fields[1].name, "umer")

    def test_schema_type_annotations(self):
        prog = parse("""
schema Foo {
    naam:  Vakya,
    score: Dasha,
    items: Suchi<Vakya>,
    count: Sankhya
}
kaam mukhya() { }
""")
        fields = prog.schemas[0].field_map()
        self.assertIsInstance(fields["naam"].type_expr, SimpleType)
        self.assertEqual(fields["naam"].type_expr.name, "Vakya")
        self.assertIsInstance(fields["items"].type_expr, GenericType)
        self.assertEqual(fields["items"].type_expr.base, "Suchi")

    def test_schema_in_set_constraint(self):
        prog = parse("""
schema Status {
    level: Vakya in ["low", "medium", "high"]
}
kaam mukhya() { }
""")
        field = prog.schemas[0].fields[0]
        self.assertEqual(len(field.constraints), 1)
        self.assertEqual(field.constraints[0].kind, ConstraintKind.IN_SET)
        self.assertIn("low", field.constraints[0].value)
        self.assertIn("high", field.constraints[0].value)

    def test_schema_in_range_constraint(self):
        prog = parse("""
schema Score {
    value: Dasha in 0.0..1.0
}
kaam mukhya() { }
""")
        field = prog.schemas[0].fields[0]
        c = field.constraints[0]
        self.assertEqual(c.kind, ConstraintKind.IN_RANGE)
        lo, hi = c.value
        self.assertAlmostEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 1.0)

    def test_schema_length_constraints(self):
        prog = parse("""
schema Doc {
    items: Suchi<Vakya> min_length 1 max_length 10
}
kaam mukhya() { }
""")
        field = prog.schemas[0].fields[0]
        kinds = {c.kind for c in field.constraints}
        self.assertIn(ConstraintKind.MIN_LENGTH, kinds)
        self.assertIn(ConstraintKind.MAX_LENGTH, kinds)

    def test_schema_optional_field(self):
        prog = parse("""
schema Opt {
    naam: Vakya,
    note: Vakya optional
}
kaam mukhya() { }
""")
        fields = prog.schemas[0].field_map()
        self.assertFalse(fields["naam"].optional)
        self.assertTrue(fields["note"].optional)

    def test_multiple_schemas(self):
        prog = parse("""
schema A { x: Sankhya }
schema B { y: Vakya }
kaam mukhya() { }
""")
        self.assertEqual(len(prog.schemas), 2)
        names = {s.name for s in prog.schemas}
        self.assertEqual(names, {"A", "B"})


class TestParserAgents(unittest.TestCase):

    def test_basic_agent(self):
        prog = parse("""
schema Out { result: Vakya }
agent MyAgent {
    rol:        "Test Agent"
    model:      "claude-sonnet-4"
    schema_out: Out
}
kaam mukhya() { }
""")
        self.assertEqual(len(prog.agents), 1)
        agent = prog.agents[0]
        self.assertEqual(agent.name, "MyAgent")
        self.assertEqual(agent.rol, "Test Agent")
        self.assertEqual(agent.model, "claude-sonnet-4")
        self.assertEqual(agent.schema_out, "Out")

    def test_agent_with_capabilities(self):
        prog = parse("""
agent Cap {
    rol:          "Capable"
    model:        "claude-haiku-4"
    capabilities: [summarize, analyze, classify]
}
kaam mukhya() { }
""")
        agent = prog.agents[0]
        cap_names = [c.name for c in agent.capabilities]
        self.assertIn("summarize", cap_names)
        self.assertIn("analyze", cap_names)
        self.assertIn("classify", cap_names)

    def test_agent_with_delegates(self):
        prog = parse("""
agent Sub { rol: "Sub" model: "claude-haiku-4" }
agent Orch {
    rol:       "Orchestrator"
    model:     "claude-opus-4"
    delegates: [Sub]
}
kaam mukhya() { }
""")
        orch = next(a for a in prog.agents if a.name == "Orch")
        self.assertIn("Sub", orch.delegates)


class TestParserFunctions(unittest.TestCase):

    def test_empty_function(self):
        prog = parse("kaam mukhya() { }")
        self.assertEqual(len(prog.functions), 1)
        fn = prog.functions[0]
        self.assertEqual(fn.name, "mukhya")
        self.assertEqual(len(fn.params), 0)
        self.assertFalse(fn.is_async)

    def test_async_function(self):
        prog = parse("async kaam doWork() { }")
        self.assertTrue(prog.functions[0].is_async)

    def test_function_with_params(self):
        prog = parse("""
kaam greet(naam: Vakya, umer: Sankhya) -> Vakya {
    wapas naam
}
kaam mukhya() { }
""")
        fn = prog.functions[0]
        self.assertEqual(len(fn.params), 2)
        self.assertEqual(fn.params[0].name, "naam")
        self.assertEqual(fn.params[1].name, "umer")
        self.assertIsNotNone(fn.return_type)

    def test_return_statement(self):
        prog = parse("""
kaam get42() -> Sankhya { wapas 42 }
kaam mukhya() { }
""")
        stmts = prog.functions[0].body.stmts
        self.assertIsInstance(stmts[0], ReturnStmt)
        self.assertIsInstance(stmts[0].value, IntLiteral)
        self.assertEqual(stmts[0].value.value, 42)


class TestParserControlFlow(unittest.TestCase):

    def _parse_fn_stmts(self, body: str) -> list:
        prog = parse(f"kaam mukhya() {{ {body} }}")
        return prog.functions[0].body.stmts

    def test_if_statement(self):
        stmts = self._parse_fn_stmts("yadi (x == 1) { }")
        self.assertIsInstance(stmts[0], IfStmt)

    def test_if_else(self):
        stmts = self._parse_fn_stmts("yadi (x) { } warna { }")
        stmt = stmts[0]
        self.assertIsInstance(stmt, IfStmt)
        self.assertIsNotNone(stmt.else_block)

    def test_if_elif_else(self):
        stmts = self._parse_fn_stmts(
            "yadi (a) { } warna yadi (b) { } warna { }")
        stmt = stmts[0]
        self.assertIsInstance(stmt, IfStmt)
        self.assertEqual(len(stmt.elif_clauses), 1)
        self.assertIsNotNone(stmt.else_block)

    def test_while_loop(self):
        stmts = self._parse_fn_stmts("jabtak (n > 0) { }")
        self.assertIsInstance(stmts[0], WhileStmt)

    def test_foreach_loop(self):
        stmts = self._parse_fn_stmts("pratyek item mein items { }")
        stmt = stmts[0]
        self.assertIsInstance(stmt, ForEachStmt)
        self.assertEqual(stmt.var_name, "item")

    def test_match_statement(self):
        stmts = self._parse_fn_stmts("""
milaan status {
    "active"   => { }
    "inactive" => { }
    _          => { }
}
""")
        stmt = stmts[0]
        self.assertIsInstance(stmt, MatchStmt)
        self.assertEqual(len(stmt.arms), 3)
        # Last arm is wildcard
        self.assertIsNone(stmt.arms[2].pattern)

    def test_try_catch(self):
        stmts = self._parse_fn_stmts("""
sambhaal {
    x = 1
} pakad SomeError kya e {
    y = 2
} ant_mein {
    z = 3
}
""")
        stmt = stmts[0]
        self.assertIsInstance(stmt, TryCatchStmt)
        self.assertEqual(len(stmt.catch_clauses), 1)
        self.assertEqual(stmt.catch_clauses[0][0], "SomeError")
        self.assertEqual(stmt.catch_clauses[0][1], "e")
        self.assertIsNotNone(stmt.finally_block)


class TestParserExpressions(unittest.TestCase):

    def _eval_expr(self, source: str):
        prog = parse(f"kaam mukhya() {{ x = {source} }}")
        return prog.functions[0].body.stmts[0].value

    def test_integer_literal(self):
        expr = self._eval_expr("42")
        self.assertIsInstance(expr, IntLiteral)
        self.assertEqual(expr.value, 42)

    def test_float_literal(self):
        expr = self._eval_expr("3.14")
        self.assertIsInstance(expr, FloatLiteral)
        self.assertAlmostEqual(expr.value, 3.14)

    def test_string_literal(self):
        expr = self._eval_expr('"hello"')
        self.assertIsInstance(expr, StringLiteral)
        self.assertEqual(expr.value, "hello")

    def test_boolean_literals(self):
        t = self._eval_expr("sach")
        f = self._eval_expr("jhooth")
        self.assertIsInstance(t, BoolLiteral)
        self.assertTrue(t.value)
        self.assertFalse(f.value)

    def test_binary_addition(self):
        expr = self._eval_expr("1 + 2")
        self.assertIsInstance(expr, BinaryOp)
        self.assertEqual(expr.op, "+")

    def test_comparison_expr(self):
        expr = self._eval_expr("a > b")
        self.assertIsInstance(expr, BinaryOp)
        self.assertEqual(expr.op, ">")

    def test_list_literal(self):
        expr = self._eval_expr('["a", "b", "c"]')
        self.assertIsInstance(expr, ListLiteral)
        self.assertEqual(len(expr.elements), 3)

    def test_map_literal(self):
        expr = self._eval_expr('{"key": "value"}')
        self.assertIsInstance(expr, MapLiteral)
        self.assertEqual(len(expr.pairs), 1)

    def test_assignment(self):
        prog = parse("kaam mukhya() { x = 42 }")
        stmt = prog.functions[0].body.stmts[0]
        self.assertIsInstance(stmt, AssignStmt)
        self.assertEqual(stmt.name, "x")

    def test_typed_assignment(self):
        prog = parse("kaam mukhya() { x: Sankhya = 0 }")
        stmt = prog.functions[0].body.stmts[0]
        self.assertIsInstance(stmt, AssignStmt)
        self.assertIsNotNone(stmt.type_hint)


class TestParserAIBlock(unittest.TestCase):

    def test_basic_ai_block(self):
        prog = parse("""
kaam mukhya() {
    ai my_inference {
        model:   "claude-sonnet-4"
        provider: anthropic
        prompt:  "Analyze this text."
        schema:  MySchema
        max_tokens: 512
        temperature: 0.7
    }
}
""")
        stmts = prog.functions[0].body.stmts
        self.assertIsInstance(stmts[0], AIBlockStmt)
        ai = stmts[0]
        self.assertEqual(ai.name, "my_inference")
        self.assertEqual(ai.model, "claude-sonnet-4")
        self.assertEqual(ai.schema_name, "MySchema")
        self.assertEqual(ai.max_tokens, 512)
        self.assertAlmostEqual(ai.temperature, 0.7)

    def test_ai_block_with_system_prompt(self):
        prog = parse("""
kaam mukhya() {
    ai sys_test {
        model:  "claude-haiku-4"
        provider: anthropic
        system: "You are an expert analyst."
        prompt: "Analyze this."
    }
}
""")
        ai = prog.functions[0].body.stmts[0]
        self.assertEqual(ai.system_prompt, "You are an expert analyst.")

    def test_ai_block_defaults(self):
        prog = parse("""
kaam mukhya() {
    ai minimal {
        model:    "claude-haiku-4"
        provider: anthropic
        prompt:   "Test"
    }
}
""")
        ai = prog.functions[0].body.stmts[0]
        self.assertEqual(ai.retries, 1)
        self.assertEqual(ai.inject_protection, "madhyam")
        self.assertIsNone(ai.cost_limit)


class TestParserApprovalBlock(unittest.TestCase):

    def test_basic_approval_block(self):
        prog = parse("""
kaam mukhya() {
    manav_anumodan my_approval {
        message:     "Please review"
        channel:     console("test")
        samay_seema: 30s
        anumodat     { x = 1 }
        asveekar     { x = 2 }
        samay_samaapt { x = 3 }
    }
}
""")
        stmts = prog.functions[0].body.stmts
        self.assertIsInstance(stmts[0], ApprovalBlockStmt)
        appr = stmts[0]
        self.assertEqual(appr.name, "my_approval")
        self.assertEqual(appr.message, "Please review")
        self.assertEqual(appr.channel.kind, "console")
        self.assertAlmostEqual(appr.timeout_s, 30.0)


class TestParserImports(unittest.TestCase):

    def test_single_import(self):
        prog = parse("""
aao Utils se naam_sthan "stdlib.utils"
kaam mukhya() { }
""")
        self.assertEqual(len(prog.imports), 1)
        imp = prog.imports[0]
        self.assertIn("Utils", imp.names)
        self.assertEqual(imp.namespace, "stdlib.utils")

    def test_multi_import(self):
        prog = parse("""
aao Foo, Bar, Baz se naam_sthan "my.lib"
kaam mukhya() { }
""")
        imp = prog.imports[0]
        self.assertEqual(set(imp.names), {"Foo", "Bar", "Baz"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
