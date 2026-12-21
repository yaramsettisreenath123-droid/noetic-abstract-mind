"""
Isolated Offline Code Execution Sandbox.

Runs user or generated Python snippets in an isolated subprocess (`python -I`)
inside a temporary directory with a strict timeout, blocking dangerous imports
(`os`, `subprocess`, `socket`, `urllib`, `shutil`, `pathlib`) via AST pre-check.
"""

import ast
from dataclasses import dataclass
import os
import subprocess
import sys
import tempfile
from typing import Set


_BLOCKED_MODULES: Set[str] = {
    "os", "subprocess", "socket", "urllib", "http", "ftplib",
    "shutil", "pathlib", "ctypes", "multiprocessing", "webbrowser",
}


@dataclass
class SandboxResult:
    success: bool
    stdout: str
    stderr: str
    blocked_reason: str = ""

    def format_english(self) -> str:
        if self.blocked_reason:
            return f"🛡️ **Sandbox Blocked Execution:** {self.blocked_reason}"
        if self.success:
            out = self.stdout.strip() or "(no output)"
            return f"🧪 **Sandbox Execution Succeeded:**\n```text\n{out}\n```"
        err = self.stderr.strip() or "Unknown execution error"
        return f"🧪 **Sandbox Execution Failed:**\n```text\n{err}\n```"


_BLOCKED_ATTRS: Set[str] = {
    "__subclasses__", "__bases__", "__mro__", "__globals__",
    "__builtins__", "__code__", "__closure__", "__dict__",
    "__import__", "__class__",
}


class OfflineCodeSandbox:
    """AST-guarded, timeout-enforced subprocess sandbox for Python snippets."""

    def __init__(self, timeout_seconds: float = 3.0):
        self.timeout_seconds = timeout_seconds

    def _check_ast_safety(self, code: str) -> str:
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return f"SyntaxError on line {e.lineno}: {e.msg}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in _BLOCKED_MODULES:
                        return f"Blocked import `{root}` inside sandbox."
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".")[0]
                    if root in _BLOCKED_MODULES:
                        return f"Blocked import from `{root}` inside sandbox."
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in ("eval", "exec", "__import__", "open", "compile", "getattr", "setattr", "delattr", "globals", "locals", "vars"):
                    return f"Blocked builtin `{node.func.id}()` inside sandbox."
            elif isinstance(node, ast.Attribute) and node.attr in _BLOCKED_ATTRS:
                return f"Blocked attribute access `{node.attr}` inside sandbox."
        return ""

    def run_with_tests(self, code: str, test_code: str = "") -> SandboxResult:
        """Execute ``code`` optionally followed by assertion-based ``test_code`` in isolation."""
        combined = code.strip()
        if test_code.strip():
            combined = f"{combined}\n\n# --- Verification Tests ---\n{test_code.strip()}\n"
        return self.run(combined)

    def run(self, code: str) -> SandboxResult:
        cleaned = code.strip()
        if not cleaned:
            return SandboxResult(False, "", "", blocked_reason="No Python code provided.")

        reason = self._check_ast_safety(cleaned)
        if reason:
            return SandboxResult(False, "", "", blocked_reason=reason)

        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = os.path.join(tmpdir, "sandbox_run.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(cleaned)

            env = {"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-B", script_path],
                    cwd=tmpdir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                )
                return SandboxResult(
                    success=(proc.returncode == 0),
                    stdout=proc.stdout[:2000],
                    stderr=proc.stderr[:2000],
                )
            except subprocess.TimeoutExpired:
                return SandboxResult(
                    False, "", "",
                    blocked_reason=f"Execution timed out after {self.timeout_seconds:.1f}s.",
                )
