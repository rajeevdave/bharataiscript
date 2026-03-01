"""
bharatai.cli
~~~~~~~~~~~~
Command-line interface: bharat run | check | ast | tokens

Usage:
    bharat run   script.bai           # Execute a BAS script
    bharat check script.bai           # Type-check only
    bharat ast   script.bai           # Print AST
    bharat tokens script.bai          # Print token stream
    bharat run   script.bai --mock    # Force mock AI backend
    bharat run   script.bai --verbose # Verbose execution logging
"""

from __future__ import annotations
import sys
import os
import argparse
import json
import traceback
from pathlib import Path

from bharatai.lexer import Lexer
from bharatai.parser import Parser
from bharatai.compiler.pipeline import CompilerPipeline
from bharatai.runtime import Interpreter
from bharatai.telemetry import TelemetryCollector
from bharatai.errors import BASError
from bharatai import __version__


BANNER = """
╔══════════════════════════════════════════════════════╗
║   BharatAI Script  भारतAI स्क्रिप्ट                ║
║   Enterprise AI-Native Scripting Language            ║
║   v{version:<47}║
╚══════════════════════════════════════════════════════╝
""".format(version=__version__)


def cmd_run(args: argparse.Namespace) -> int:
    """Execute a .bai script."""
    source_path = Path(args.file)
    if not source_path.exists():
        print(f"❌ Error: File not found: {args.file}", file=sys.stderr)
        return 1

    source = source_path.read_text(encoding="utf-8")

    if not args.quiet:
        print(BANNER)
        print(f"  📄 Running: {args.file}")
        print()

    # Compile
    pipeline = CompilerPipeline()
    result = pipeline.compile(source, filename=str(source_path))

    if not result.success:
        print("❌ Compilation failed:\n", file=sys.stderr)
        for err in result.errors:
            print(f"  {err}", file=sys.stderr)
        return 1

    if not args.quiet:
        print("  ✅ Compilation successful\n")

    # Setup telemetry
    telemetry_mode = "silent" if args.quiet else ("pretty" if args.verbose else "silent")
    telemetry = TelemetryCollector(
        workflow=source_path.stem,
        output_mode=telemetry_mode,
    )

    # Run
    try:
        interpreter = Interpreter(
            program=result.program,
            schema_registry=result.schema_registry,
            telemetry=telemetry,
            use_mock=args.mock,
            verbose=args.verbose,
        )
        interpreter.run()

        if not args.quiet:
            print()
            print(telemetry.summary())
        return 0

    except BASError as e:
        print(f"\n❌ Runtime error: {e}", file=sys.stderr)
        if args.verbose:
            traceback.print_exc()
        return 1
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user")
        return 130
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}", file=sys.stderr)
        if args.verbose:
            traceback.print_exc()
        return 1


def cmd_check(args: argparse.Namespace) -> int:
    """Type-check a .bai script without executing."""
    source_path = Path(args.file)
    if not source_path.exists():
        print(f"❌ Error: File not found: {args.file}", file=sys.stderr)
        return 1

    source = source_path.read_text(encoding="utf-8")
    pipeline = CompilerPipeline()
    result = pipeline.compile(source, filename=str(source_path))

    if result.success:
        schema_count = len(result.program.schemas)
        agent_count  = len(result.program.agents)
        func_count   = len(result.program.functions)
        print(f"✅ {args.file}: OK")
        print(f"   Schemas: {schema_count}  Agents: {agent_count}  "
              f"Functions: {func_count}")
        return 0
    else:
        print(f"❌ {args.file}: {len(result.errors)} error(s)\n")
        for err in result.errors:
            print(f"  {err}")
        return 1


def cmd_ast(args: argparse.Namespace) -> int:
    """Print the AST of a .bai script."""
    source_path = Path(args.file)
    if not source_path.exists():
        print(f"❌ Error: File not found: {args.file}", file=sys.stderr)
        return 1

    source = source_path.read_text(encoding="utf-8")
    pipeline = CompilerPipeline()
    result = pipeline.compile(source, filename=str(source_path))

    if not result.success:
        print("❌ Compilation failed:", file=sys.stderr)
        for err in result.errors:
            print(f"  {err}", file=sys.stderr)
        return 1

    _print_ast_node(result.program, 0)
    return 0


def _print_ast_node(node, depth: int) -> None:
    indent = "  " * depth
    name = node.__class__.__name__
    extras = ""

    # Show key identifiers
    for attr in ("name", "rol", "model", "op", "value"):
        val = getattr(node, attr, None)
        if val is not None and isinstance(val, (str, int, float, bool)):
            extras = f" [{attr}={val!r}]"
            break

    print(f"{indent}{name}{extras}")
    for child in node.children():
        _print_ast_node(child, depth + 1)


def cmd_tokens(args: argparse.Namespace) -> int:
    """Print the token stream of a .bai script."""
    source_path = Path(args.file)
    if not source_path.exists():
        print(f"❌ Error: File not found: {args.file}", file=sys.stderr)
        return 1

    source = source_path.read_text(encoding="utf-8")

    try:
        lexer = Lexer(source, filename=str(source_path))
        tokens = lexer.tokenize()
        for tok in tokens:
            print(f"  {tok.type.name:<25} {str(tok.value)!r:<40} {tok.span}")
        return 0
    except BASError as e:
        print(f"❌ Lexer error: {e}", file=sys.stderr)
        return 1


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="bharat",
        description="BharatAI Script — Enterprise AI-Native Scripting Language",
    )
    parser.add_argument("--version", action="version", version=f"BharatAI Script {__version__}")

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    # run
    run_p = subparsers.add_parser("run", help="Execute a .bai script")
    run_p.add_argument("file", help="Path to .bai script")
    run_p.add_argument("--mock",    action="store_true", default=True,
                        help="Use mock AI backend (default: True)")
    run_p.add_argument("--real",    action="store_true",
                        help="Use real AI backend (requires API key)")
    run_p.add_argument("--verbose", action="store_true",
                        help="Enable verbose output")
    run_p.add_argument("--quiet",   action="store_true",
                        help="Suppress banner and telemetry summary")

    # check
    check_p = subparsers.add_parser("check", help="Type-check a .bai script")
    check_p.add_argument("file", help="Path to .bai script")

    # ast
    ast_p = subparsers.add_parser("ast", help="Print AST of a .bai script")
    ast_p.add_argument("file", help="Path to .bai script")

    # tokens
    tok_p = subparsers.add_parser("tokens", help="Print token stream")
    tok_p.add_argument("file", help="Path to .bai script")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    # Patch: if --real flag, disable mock
    if hasattr(args, 'real') and args.real:
        args.mock = False

    dispatch = {
        "run":    cmd_run,
        "check":  cmd_check,
        "ast":    cmd_ast,
        "tokens": cmd_tokens,
    }

    handler = dispatch.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    sys.exit(handler(args))


if __name__ == "__main__":
    main()
