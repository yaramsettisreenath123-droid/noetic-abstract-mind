"""Automated verification tests for generated application."""
import ast
from pathlib import Path

def test_server_syntax():
    src = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    ast.parse(src)
