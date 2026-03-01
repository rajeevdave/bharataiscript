"""
Unit tests for BharatAI Script Lexer.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import unittest
from bharatai.lexer import Lexer, Token, TokenType
from bharatai.errors import UnexpectedCharacterError, UnterminatedStringError


def lex(source: str) -> list:
    return [t for t in Lexer(source, "<test>").tokenize()
            if t.type != TokenType.EOF]


class TestKeywords(unittest.TestCase):
    def test_hindi_control_flow(self):
        toks = lex("yadi warna jabtak pratyek mein karo wapas todna agla milaan")
        expected = [TokenType.KW_YADI, TokenType.KW_WARNA, TokenType.KW_JABTAK,
                    TokenType.KW_PRATYEK, TokenType.KW_MEIN, TokenType.KW_KARO,
                    TokenType.KW_WAPAS, TokenType.KW_TODNA, TokenType.KW_AGLA,
                    TokenType.KW_MILAAN]
        self.assertEqual([t.type for t in toks], expected)

    def test_hindi_error_handling(self):
        toks = lex("sambhaal pakad ant_mein phenko kya")
        expected = [TokenType.KW_SAMBHAAL, TokenType.KW_PAKAD,
                    TokenType.KW_ANT_MEIN, TokenType.KW_PHENKO, TokenType.KW_KYA]
        self.assertEqual([t.type for t in toks], expected)

    def test_hindi_approval_keywords(self):
        toks = lex("manav_anumodan anumodat asveekar samay_samaapt samay_seema")
        expected = [TokenType.KW_MANAV_ANUMODAN, TokenType.KW_ANUMODAT,
                    TokenType.KW_ASVEEKAR, TokenType.KW_SAMAY_SAMAAPT,
                    TokenType.KW_SAMAY_SEEMA]
        self.assertEqual([t.type for t in toks], expected)

    def test_english_technical(self):
        toks = lex("agent schema ai mcp_tool model provider max_tokens temperature")
        expected = [TokenType.KW_AGENT, TokenType.KW_SCHEMA, TokenType.KW_AI,
                    TokenType.KW_MCP_TOOL, TokenType.KW_MODEL,
                    TokenType.KW_PROVIDER, TokenType.KW_MAX_TOKENS,
                    TokenType.KW_TEMPERATURE]
        self.assertEqual([t.type for t in toks], expected)

    def test_type_keywords(self):
        toks = lex("Sankhya Dasha Vakya Bool Suchi Naksha Vikalp Parinam")
        expected = [TokenType.KW_SANKHYA, TokenType.KW_DASHA, TokenType.KW_VAKYA,
                    TokenType.KW_BOOL, TokenType.KW_SUCHI, TokenType.KW_NAKSHA,
                    TokenType.KW_VIKALP, TokenType.KW_PARINAM]
        self.assertEqual([t.type for t in toks], expected)

    def test_boolean_literals(self):
        toks = lex("sach jhooth")
        self.assertEqual(toks[0].type, TokenType.LIT_SACH)
        self.assertEqual(toks[1].type, TokenType.LIT_JHOOTH)

    def test_identifier_vs_keyword(self):
        toks = lex("myVar kaam myKaam")
        self.assertEqual(toks[0].type, TokenType.IDENT)
        self.assertEqual(toks[1].type, TokenType.KW_KAAM)
        self.assertEqual(toks[2].type, TokenType.IDENT)

    def test_result_keywords(self):
        toks = lex("safal asafal")
        self.assertEqual(toks[0].type, TokenType.KW_SAFAL)
        self.assertEqual(toks[1].type, TokenType.KW_ASAFAL)

    def test_non_keyword_similar_names(self):
        toks = lex("yadi_nahi yakam")
        self.assertTrue(all(t.type == TokenType.IDENT for t in toks))


class TestLiterals(unittest.TestCase):
    def test_integers(self):
        toks = lex("0 42 100")
        self.assertEqual([t.value for t in toks], [0, 42, 100])
        self.assertTrue(all(t.type == TokenType.LIT_INTEGER for t in toks))

    def test_floats(self):
        toks = lex("3.14 0.5 1.0")
        self.assertTrue(all(t.type == TokenType.LIT_FLOAT for t in toks))
        self.assertAlmostEqual(toks[0].value, 3.14)

    def test_string_double_quoted(self):
        toks = lex('"hello world"')
        self.assertEqual(toks[0].type, TokenType.LIT_STRING)
        self.assertEqual(toks[0].value, "hello world")

    def test_string_single_quoted(self):
        toks = lex("'namaste'")
        self.assertEqual(toks[0].type, TokenType.LIT_STRING)
        self.assertEqual(toks[0].value, "namaste")

    def test_string_escape_newline(self):
        toks = lex(r'"line1\nline2"')
        self.assertEqual(toks[0].value, "line1\nline2")

    def test_string_empty(self):
        toks = lex('""')
        self.assertEqual(toks[0].type, TokenType.LIT_STRING)
        self.assertEqual(toks[0].value, "")

    def test_triple_string(self):
        toks = lex('"""hello\nworld"""')
        self.assertEqual(toks[0].type, TokenType.LIT_TRIPLESTR)
        self.assertIn("hello", toks[0].value)
        self.assertIn("world", toks[0].value)

    def test_string_with_hindi(self):
        toks = lex('"नमस्ते भारत"')
        self.assertEqual(toks[0].value, "नमस्ते भारत")

    def test_unterminated_string_raises(self):
        with self.assertRaises(UnterminatedStringError):
            lex('"not closed')

    def test_unterminated_string_newline_raises(self):
        with self.assertRaises(UnterminatedStringError):
            lex('"broken\n"')


class TestOperators(unittest.TestCase):
    def test_arithmetic(self):
        toks = lex("+ - * / %")
        types = {t.type for t in toks}
        self.assertIn(TokenType.OP_PLUS, types)
        self.assertIn(TokenType.OP_MINUS, types)
        self.assertIn(TokenType.OP_STAR, types)
        self.assertIn(TokenType.OP_SLASH, types)
        self.assertIn(TokenType.OP_PERCENT, types)

    def test_comparison(self):
        toks = lex("== != < > <= >=")
        types = {t.type for t in toks}
        for expected in [TokenType.OP_EQ, TokenType.OP_NEQ, TokenType.OP_LT,
                         TokenType.OP_GT, TokenType.OP_LTE, TokenType.OP_GTE]:
            self.assertIn(expected, types)

    def test_logical(self):
        toks = lex("&& || !")
        types = {t.type for t in toks}
        self.assertIn(TokenType.OP_AND, types)
        self.assertIn(TokenType.OP_OR, types)
        self.assertIn(TokenType.OP_NOT, types)

    def test_inference_operator(self):
        toks = lex("~~>")
        self.assertEqual(toks[0].type, TokenType.OP_INFER)

    def test_arrow_operators(self):
        toks = lex("=> ->")
        self.assertEqual(toks[0].type, TokenType.OP_ARROW)
        self.assertEqual(toks[1].type, TokenType.OP_THIN_ARROW)

    def test_range_operator(self):
        toks = lex("0.0..1.0")
        types = [t.type for t in toks]
        self.assertIn(TokenType.OP_DOTDOT, types)

    def test_assign_vs_equality(self):
        toks = lex("x = 1")
        self.assertEqual(toks[1].type, TokenType.OP_ASSIGN)
        toks2 = lex("x == 1")
        self.assertEqual(toks2[1].type, TokenType.OP_EQ)

    def test_decorator(self):
        toks = lex("@rate_limit")
        self.assertEqual(toks[0].type, TokenType.OP_AT)


class TestComments(unittest.TestCase):
    def test_comment_stripped(self):
        toks = lex("x // comment\ny")
        idents = [t for t in toks if t.type == TokenType.IDENT]
        self.assertEqual(len(idents), 2)
        self.assertEqual(idents[0].value, "x")
        self.assertEqual(idents[1].value, "y")

    def test_comment_only(self):
        toks = lex("// entire line")
        idents = [t for t in toks if t.type == TokenType.IDENT]
        self.assertEqual(len(idents), 0)


class TestSourceSpans(unittest.TestCase):
    def test_line_numbers(self):
        toks = lex("x\ny\nz")
        idents = [t for t in toks if t.type == TokenType.IDENT]
        self.assertEqual(idents[0].span.line_start, 1)
        self.assertEqual(idents[1].span.line_start, 2)
        self.assertEqual(idents[2].span.line_start, 3)

    def test_col_numbers(self):
        toks = lex("abc def")
        idents = [t for t in toks if t.type == TokenType.IDENT]
        self.assertEqual(idents[0].span.col_start, 1)
        self.assertEqual(idents[1].span.col_start, 5)

    def test_filename_in_span(self):
        lexer = Lexer("x", filename="myfile.bai")
        toks = lexer.tokenize()
        self.assertEqual(toks[0].span.filename, "myfile.bai")

    def test_eof_always_present(self):
        all_toks = Lexer("x").tokenize()
        self.assertEqual(all_toks[-1].type, TokenType.EOF)


if __name__ == "__main__":
    unittest.main(verbosity=2)
