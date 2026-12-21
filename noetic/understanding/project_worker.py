"""Permission-bounded tools for inspecting and testing a software workspace."""

from __future__ import annotations

import ast
import difflib
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple


_IGNORED_DIRECTORIES = {
    ".git",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    "node_modules",
    "venv",
}
_SECRET_NAMES = {
    ".env",
    ".env.local",
    ".env.production",
    "credentials.json",
    "secrets.json",
    "id_rsa",
    "id_ed25519",
}
_SECRET_DIRECTORIES = {".aws", ".ssh"}
_SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx")
_SENSITIVE_ASSIGNMENT = re.compile(
    r"(?im)^([ \t]*[\"']?[A-Z0-9_]*(?:API[_-]?KEY|ACCESS[_-]?TOKEN|TOKEN|SECRET|PASSWORD|"
    r"CREDENTIAL|PRIVATE[_-]?KEY|AUTHORIZATION)[A-Z0-9_]*[\"']?[ \t]*[:=][ \t]*)(.*)$"
)
_SEARCH_SUFFIXES = {
    ".c", ".cfg", ".cpp", ".cs", ".css", ".go", ".h", ".hpp", ".html",
    ".ini", ".java", ".js", ".json", ".md", ".py", ".rb", ".rs", ".toml",
    ".ts", ".tsx", ".txt", ".xml", ".yaml", ".yml",
}
_MAX_FILE_BYTES = 128_000
_MAX_RESULTS = 100
_MAX_TEST_OUTPUT = 12_000
_TEST_TIMEOUT_SECONDS = 300
_TEST_FAILURE_HEADER = re.compile(r"(?m)^(FAIL|ERROR): (.+)$")
_TRACE_FRAME = re.compile(r'(?m)^\s*File "([^"]+)", line (\d+), in (.+)$')
_EXCEPTION_LINE = re.compile(r"^(?:[\w.]+(?:Error|Exception)|AssertionError):")


@dataclass
class ProjectWorkerPermissions:
    allow_read: bool = False
    allow_edit: bool = False
    allow_test_execution: bool = False
    allow_create_file: bool = False
    allow_git_ops: bool = False
    require_approval_for_destructive: bool = True


AUTONOMOUS_SWE_STAGES: tuple = (
    "UNDERSTAND",
    "PLAN",
    "DESIGN",
    "CODE",
    "EXECUTE",
    "DEBUG",
    "VERIFY",
    "REVISE",
    "COMPLETE",
)


class SoftwareProjectWorker:
    """Local project tools that never resolve file paths outside one configured root."""

    def __init__(self) -> None:
        self.workspace_root: Optional[Path] = None
        self.permissions = ProjectWorkerPermissions()
        self._edit_backups: List[Tuple[str, str]] = []
        self.last_repair_report: Dict[str, Any] = {}
        self.experience_log: List[Dict[str, Any]] = []
        self.tool_call_log: List[Dict[str, Any]] = []

    def tool_schemas(self) -> List[Dict[str, Any]]:
        """Return structured schemas for all permission-gated coding/SWE tools."""
        return [
            {"name": "list_files", "permission": "read", "destructive": False, "args": {}},
            {"name": "read_file", "permission": "read", "destructive": False, "args": {"path": "str"}},
            {"name": "search", "permission": "read", "destructive": False, "args": {"query": "str"}},
            {"name": "create_file", "permission": "create", "destructive": False, "args": {"path": "str", "content": "str"}},
            {"name": "replace_text", "permission": "edit", "destructive": True, "args": {"path": "str", "old_text": "str", "new_text": "str"}},
            {"name": "rollback_last_edit", "permission": "edit", "destructive": True, "args": {}},
            {"name": "run_tests", "permission": "test", "destructive": False, "args": {}},
            {"name": "diagnose_failures", "permission": "test", "destructive": False, "args": {}},
            {"name": "autonomous_repair", "permission": "edit+test", "destructive": True, "args": {"max_attempts": "int"}},
            {"name": "git_status", "permission": "git", "destructive": False, "args": {}},
            {"name": "git_diff", "permission": "git", "destructive": False, "args": {}},
            {"name": "sandbox_run", "permission": "sandbox", "destructive": False, "args": {"code": "str"}},
        ]

    def grant_permission(self, name: str) -> str:
        """Explicitly grant one workspace capability."""
        key = (name or "").strip().lower()
        mapping = {
            "read": "allow_read",
            "edit": "allow_edit",
            "edits": "allow_edit",
            "create": "allow_create_file",
            "create_file": "allow_create_file",
            "test": "allow_test_execution",
            "tests": "allow_test_execution",
            "git": "allow_git_ops",
        }
        attr = mapping.get(key)
        if not attr:
            return f"Unknown permission `{name}`. Valid options: read, edit, create, test, git."
        if attr != "allow_read" and self.workspace_root is None:
            return "Configure a workspace root before granting write/test/git permissions."
        setattr(self.permissions, attr, True)
        return f"Granted permission `{key}` on workspace `{self.workspace_root}`."

    def revoke_permission(self, name: str) -> str:
        """Explicitly revoke one workspace capability."""
        key = (name or "").strip().lower()
        mapping = {
            "read": "allow_read",
            "edit": "allow_edit",
            "edits": "allow_edit",
            "create": "allow_create_file",
            "create_file": "allow_create_file",
            "test": "allow_test_execution",
            "tests": "allow_test_execution",
            "git": "allow_git_ops",
        }
        attr = mapping.get(key)
        if not attr:
            return f"Unknown permission `{name}`. Valid options: read, edit, create, test, git."
        setattr(self.permissions, attr, False)
        return f"Revoked permission `{key}`."

    def git_status(self) -> str:
        """Run read-only `git status --short` inside the workspace root when git permission is enabled."""
        if not self.permissions.allow_git_ops:
            return "Git inspection is disabled; grant `git` permission first."
        root = self._require_root()
        try:
            proc = subprocess.run(
                ["git", "status", "--short"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=15,
                shell=False,
            )
            out = (proc.stdout or proc.stderr or "(clean working tree)").strip()
            return f"**Git Status:**\n```text\n{out[:4000]}\n```"
        except OSError as exc:
            return f"Could not run git status: {exc}"

    def git_diff(self) -> str:
        """Run read-only `git diff --stat` inside the workspace root when git permission is enabled."""
        if not self.permissions.allow_git_ops:
            return "Git diff is disabled; grant `git` permission first."
        root = self._require_root()
        try:
            proc = subprocess.run(
                ["git", "diff", "--stat"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=15,
                shell=False,
            )
            out = (proc.stdout or proc.stderr or "(no unstaged changes)").strip()
            return f"**Git Diff Summary:**\n```text\n{out[:4000]}\n```"
        except OSError as exc:
            return f"Could not run git diff: {exc}"

    def call_tool(
        self,
        tool_name: str,
        args: Optional[Dict[str, Any]] = None,
        *,
        mind: Any = None,
        approved: bool = False,
    ) -> Dict[str, Any]:
        """Single audited, permission-checked tool-calling entrypoint for autonomous SWE."""
        name = (tool_name or "").strip().lower()
        params = dict(args or {})
        schema = next((t for t in self.tool_schemas() if t["name"] == name), None)
        if schema is None:
            rec = {"ok": False, "status": "UNKNOWN_TOOL", "tool": name, "result": f"Unknown tool `{name}`."}
            self.tool_call_log.append(rec)
            return rec

        perm = schema["permission"]
        perm_ok = (
            (perm == "read" and self.permissions.allow_read)
            or (perm == "edit" and self.permissions.allow_edit)
            or (perm == "create" and (self.permissions.allow_create_file or self.permissions.allow_edit))
            or (perm == "test" and self.permissions.allow_test_execution)
            or (perm == "edit+test" and self.permissions.allow_edit and self.permissions.allow_test_execution)
            or (perm == "git" and self.permissions.allow_git_ops)
            or (perm == "sandbox")
        )
        if not perm_ok:
            rec = {
                "ok": False,
                "status": "PERMISSION_DENIED",
                "tool": name,
                "result": f"Permission `{perm}` is required before calling `{name}`.",
            }
            self.tool_call_log.append(rec)
            return rec

        if schema["destructive"] and self.permissions.require_approval_for_destructive and not approved:
            rec = {
                "ok": False,
                "status": "APPROVAL_REQUIRED",
                "tool": name,
                "result": f"Tool `{name}` modifies workspace state and requires explicit approval (`approved=True`).",
            }
            self.tool_call_log.append(rec)
            return rec

        try:
            if name == "list_files":
                res = self.list_files()
            elif name == "read_file":
                res = self.read_file(str(params.get("path", "")))
            elif name == "search":
                res = self.search(str(params.get("query", "")))
            elif name == "create_file":
                res = self.create_file(str(params.get("path", "")), str(params.get("content", "")))
            elif name == "replace_text":
                res = self.replace_text(
                    str(params.get("path", "")),
                    str(params.get("old_text", "")),
                    str(params.get("new_text", "")),
                )
            elif name == "rollback_last_edit":
                res = self.rollback_last_edit()
            elif name == "run_tests":
                res = self.run_tests()
            elif name == "diagnose_failures":
                diags = self.diagnose_failures()
                res = "\n".join(
                    f"- `{d['file']}:{d['line']}` ({d['function']}): `{d['exception']}`" for d in diags
                ) or "No failing tests detected."
            elif name == "autonomous_repair":
                res = self.autonomous_repair_cycle(max_attempts=int(params.get("max_attempts", 3)), mind=mind)
            elif name == "git_status":
                res = self.git_status()
            elif name == "git_diff":
                res = self.git_diff()
            elif name == "sandbox_run":
                if mind is not None and getattr(mind, "sandbox", None) is not None:
                    res = mind.sandbox.run(str(params.get("code", ""))).format_english()
                else:
                    from .sandbox import OfflineCodeSandbox
                    res = OfflineCodeSandbox().run(str(params.get("code", ""))).format_english()
            else:
                res = f"Tool `{name}` not implemented."
            rec = {"ok": True, "status": "OK", "tool": name, "result": res}
        except Exception as exc:
            rec = {"ok": False, "status": "ERROR", "tool": name, "result": f"Tool `{name}` failed: {exc}"}
        self.tool_call_log.append(rec)
        return rec

    def configure(
        self,
        workspace_root: str,
        *,
        allow_edits: bool = False,
        allow_test_execution: bool = False,
        allow_create_file: bool = False,
        allow_git_ops: bool = False,
    ) -> None:
        root = Path(workspace_root).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(f"Workspace root is not a directory: {root}")
        self.workspace_root = root
        self.permissions = ProjectWorkerPermissions(
            allow_read=True,
            allow_edit=allow_edits,
            allow_test_execution=allow_test_execution,
            allow_create_file=allow_create_file,
            allow_git_ops=allow_git_ops,
            require_approval_for_destructive=True,
        )

    def status(self) -> str:
        if self.workspace_root is None:
            return "Software project worker is not configured; no project files can be accessed."
        return (
            f"Project workspace: `{self.workspace_root}`\n"
            f"Read files: {'enabled' if self.permissions.allow_read else 'disabled'}; "
            f"edit files: {'enabled' if self.permissions.allow_edit else 'disabled'}; "
            f"create files: {'enabled' if self.permissions.allow_create_file else 'disabled'}; "
            f"run project tests: {'enabled' if self.permissions.allow_test_execution else 'disabled'}; "
            f"git ops: {'enabled' if self.permissions.allow_git_ops else 'disabled'}.\n"
            f"Rollback checkpoints: {len(self._edit_backups)} | "
            f"Destructive action approval: {'required' if self.permissions.require_approval_for_destructive else 'off'}.\n"
            "Network access is not granted by this worker."
        )

    def _require_root(self) -> Path:
        if self.workspace_root is None:
            raise PermissionError("The software project worker has no configured workspace.")
        return self.workspace_root

    @staticmethod
    def _is_inside(root: Path, candidate: Path) -> bool:
        try:
            return os.path.normcase(os.path.commonpath((str(root), str(candidate)))) == os.path.normcase(str(root))
        except ValueError:
            return False

    @staticmethod
    def _is_secret(path: Path) -> bool:
        name = path.name.lower()
        return (
            any(part.lower() in _SECRET_NAMES | _SECRET_DIRECTORIES for part in path.parts)
            or name.startswith(".env.")
            or name.endswith(_SECRET_SUFFIXES)
        )

    @staticmethod
    def _redact_sensitive_text(content: str) -> str:
        return _SENSITIVE_ASSIGNMENT.sub(r"\1[REDACTED]", content)

    def _resolve_file(self, relative_path: str, *, must_exist: bool) -> Path:
        root = self._require_root()
        supplied = Path(relative_path).expanduser()
        if supplied.is_absolute():
            raise ValueError("Use a path relative to the configured project workspace.")
        candidate = (root / supplied).resolve(strict=must_exist)
        if not self._is_inside(root, candidate):
            raise PermissionError("That path is outside the configured project workspace.")
        if self._is_secret(candidate):
            raise PermissionError("Access to credential and key files is blocked.")
        return candidate

    def _files(self) -> Tuple[List[Path], bool]:
        root = self._require_root()
        files: List[Path] = []
        truncated = False
        for current, directories, names in os.walk(root, followlinks=False):
            directories[:] = sorted(
                name for name in directories
                if name.lower() not in _IGNORED_DIRECTORIES
            )
            for name in sorted(names):
                path = Path(current, name)
                try:
                    resolved = path.resolve(strict=True)
                except OSError:
                    continue
                if not self._is_inside(root, resolved) or self._is_secret(resolved):
                    continue
                if not resolved.is_file():
                    continue
                files.append(resolved)
                if len(files) > 500:
                    truncated = True
                    return files[:500], truncated
        return files, truncated

    def inspect(self) -> str:
        if not self.permissions.allow_read:
            return "Project inspection is disabled; grant read permission to the configured workspace first."
        root = self._require_root()
        files, truncated = self._files()
        python_files = [path for path in files if path.suffix.lower() == ".py"]
        syntax_errors: List[str] = []
        for path in python_files:
            try:
                if path.stat().st_size > _MAX_FILE_BYTES:
                    continue
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path.relative_to(root)))
            except SyntaxError as exc:
                syntax_errors.append(f"{path.relative_to(root)}:{exc.lineno}: {exc.msg}")
            except (OSError, UnicodeError):
                continue
        lines = [
            f"**Project:** `{root}`",
            f"**Files found:** {len(files)} ({len(python_files)} Python files)",
        ]
        if truncated:
            lines.append("File listing was capped at 500 entries.")
        if syntax_errors:
            lines.append("**Python syntax issues:**\n" + "\n".join(f"- {item}" for item in syntax_errors[:20]))
        elif python_files:
            lines.append("All checked Python files parse successfully. This is a syntax check, not a runtime test.")
        return "\n".join(lines)

    def list_files(self) -> str:
        if not self.permissions.allow_read:
            return "Project file listing is disabled; grant read permission to the configured workspace first."
        root = self._require_root()
        files, truncated = self._files()
        entries = [str(path.relative_to(root)) for path in files[:_MAX_RESULTS]]
        result = "**Project files:**\n" + ("\n".join(f"- `{entry}`" for entry in entries) or "- No files found.")
        if len(files) > _MAX_RESULTS or truncated:
            result += "\n(Showing a capped list; generated, dependency, and credential files are excluded.)"
        return result

    def read_file(self, relative_path: str) -> str:
        if not self.permissions.allow_read:
            return "Reading project files is disabled; grant read permission to the configured workspace first."
        try:
            path = self._resolve_file(relative_path, must_exist=True)
            if not path.is_file():
                return "That project path is not a file."
            if path.stat().st_size > _MAX_FILE_BYTES:
                return f"File is larger than the {_MAX_FILE_BYTES}-byte read limit."
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError, ValueError, PermissionError) as exc:
            return f"Could not read project file: {exc}"
        safe_content = self._redact_sensitive_text(content)
        return f"**{path.relative_to(self._require_root())}**\n```text\n{safe_content[:_MAX_FILE_BYTES]}\n```"

    def search(self, query: str) -> str:
        if not self.permissions.allow_read:
            return "Project search is disabled; grant read permission to the configured workspace first."
        clean_query = query.strip()
        if not clean_query:
            return "Provide text to search for."
        root = self._require_root()
        files, _ = self._files()
        matches: List[str] = []
        for path in files:
            if path.suffix.lower() not in _SEARCH_SUFFIXES:
                continue
            try:
                if path.stat().st_size > _MAX_FILE_BYTES:
                    continue
                lines = path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError):
                continue
            for line_number, line in enumerate(lines, start=1):
                if clean_query.casefold() in line.casefold():
                    safe_line = self._redact_sensitive_text(line)
                    matches.append(f"{path.relative_to(root)}:{line_number}: {safe_line.strip()[:300]}")
                    if len(matches) >= _MAX_RESULTS:
                        return "**Project search results (capped):**\n" + "\n".join(f"- `{item}`" for item in matches)
        if not matches:
            return f"No matches found for `{clean_query}` in readable project text files."
        return "**Project search results:**\n" + "\n".join(f"- `{item}`" for item in matches)

    def replace_text(self, relative_path: str, old_text: str, new_text: str) -> str:
        if not self.permissions.allow_edit:
            return "Project edits are disabled; grant edit permission to the configured workspace first."
        if not old_text:
            return "The text to replace must not be empty."
        try:
            path = self._resolve_file(relative_path, must_exist=True)
            if not path.is_file():
                return "That project path is not a file."
            if path.stat().st_size > _MAX_FILE_BYTES:
                return f"File is larger than the {_MAX_FILE_BYTES}-byte edit limit."
            original = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError, ValueError, PermissionError) as exc:
            return f"Could not edit project file: {exc}"
        occurrences = original.count(old_text)
        if occurrences != 1:
            return f"Edit refused: the exact old text must occur once, but it occurs {occurrences} times."
        updated = original.replace(old_text, new_text, 1)
        if updated == original:
            return "No change made; replacement text is identical."

        temporary_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(path.parent),
                prefix=f".{path.name}.",
                suffix=".noetic-tmp",
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                handle.write(updated)
            os.replace(temporary_path, path)
        except OSError as exc:
            return f"Could not save project edit: {exc}"
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
        return f"Applied one exact replacement in `{path.relative_to(self._require_root())}`."

    def create_file(self, relative_path: str, content: str) -> str:
        """Create a new file strictly inside the workspace root when create permission is granted."""
        if not (self.permissions.allow_create_file or self.permissions.allow_edit):
            return "File creation is disabled; grant create/edit permission to the configured workspace first."
        try:
            path = self._resolve_file(relative_path, must_exist=False)
            if path.exists():
                return f"Refused: `{relative_path}` already exists. Use `replace_text` to modify existing files."
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        except (OSError, ValueError, PermissionError) as exc:
            return f"Could not create project file: {exc}"
        return f"Created `{path.relative_to(self._require_root())}` ({len(content)} byte(s))."

    def _backup_and_write(self, path: Path, new_content: str) -> None:
        """Snapshot original bytes in memory and write updated content atomically."""
        root = self._require_root()
        original = path.read_text(encoding="utf-8")
        rel = str(path.relative_to(root))
        self._edit_backups.append((rel, original))
        temporary_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(path.parent),
                prefix=f".{path.name}.",
                suffix=".noetic-tmp",
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                handle.write(new_content)
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def rollback_last_edit(self) -> str:
        """Restore the most recent file modified by the autonomous loop."""
        if not self._edit_backups:
            return "No rollback checkpoints available."
        if not self.permissions.allow_edit:
            return "Rollback requires edit permission on the configured workspace."
        rel, original = self._edit_backups.pop()
        path = self._resolve_file(rel, must_exist=False)
        path.write_text(original, encoding="utf-8")
        return f"Rolled back `{rel}` to its previous checkpoint."

    def rollback_all(self) -> str:
        """Restore all files in reverse order back to their initial checkpoint."""
        if not self._edit_backups:
            return "No rollback checkpoints available."
        count = 0
        while self._edit_backups:
            self.rollback_last_edit()
            count += 1
        return f"Rolled back {count} edit checkpoint(s)."

    def _run_tests_raw(self) -> Tuple[int, str, int, int]:
        """Run `unittest discover -s tests` and return (exit_code, output, ran, failed)."""
        root = self._require_root()
        tests_dir = self._resolve_file("tests", must_exist=True)
        if not tests_dir.is_dir():
            return (2, "No `tests` directory exists in the configured project workspace.", 0, 0)
        command = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"]
        completed = subprocess.run(
            command,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=_TEST_TIMEOUT_SECONDS,
            shell=False,
        )
        output = self._redact_sensitive_text(
            "\n".join(part for part in (completed.stdout, completed.stderr) if part)
        )
        ran_m = re.search(r"Ran\s+(\d+)\s+tests?", output)
        ran = int(ran_m.group(1)) if ran_m else 0
        fail_m = re.search(r"failures=(\d+)", output)
        err_m = re.search(r"errors=(\d+)", output)
        failed = (int(fail_m.group(1)) if fail_m else 0) + (int(err_m.group(1)) if err_m else 0)
        return (completed.returncode, output, ran, failed)

    def diagnose_failures(self, output: Optional[str] = None) -> List[Dict[str, Any]]:
        """Extract structured failure records (test, error, application file:line, snippet)."""
        root = self._require_root()
        if output is None:
            if not self.permissions.allow_test_execution:
                return []
            _, output, _, _ = self._run_tests_raw()
        failures = list(_TEST_FAILURE_HEADER.finditer(output))
        records: List[Dict[str, Any]] = []
        for index, failure in enumerate(failures[:10]):
            end = failures[index + 1].start() if index + 1 < len(failures) else len(output)
            block = output[failure.start():end]
            exception = next(
                (line.strip() for line in reversed(block.splitlines()) if _EXCEPTION_LINE.match(line.strip())),
                "",
            )
            frames: List[Tuple[Path, int, str]] = []
            for frame in _TRACE_FRAME.finditer(block):
                fp = Path(frame.group(1))
                if not fp.is_absolute():
                    fp = root / fp
                try:
                    fp = fp.resolve(strict=True)
                except OSError:
                    continue
                if self._is_inside(root, fp) and not self._is_secret(fp):
                    frames.append((fp, int(frame.group(2)), frame.group(3)))
            app_frames = [
                f for f in frames if f[0].relative_to(root).parts[0].lower() != "tests"
            ]
            call_chain = [
                {
                    "file": str(fp.relative_to(root)),
                    "line": ln,
                    "function": fn,
                }
                for fp, ln, fn in frames
            ]
            app_chain = [
                {
                    "file": str(fp.relative_to(root)),
                    "line": ln,
                    "function": fn,
                }
                for fp, ln, fn in app_frames
            ]
            target_file = ""
            target_line = 0
            target_fn = ""
            snippet = ""
            if frames:
                src_path, line_no, fn_name = (app_frames or frames)[-1]
                target_file = str(src_path.relative_to(root))
                target_line = line_no
                target_fn = fn_name
                try:
                    src_lines = src_path.read_text(encoding="utf-8").splitlines()
                    start = max(1, line_no - 3)
                    finish = min(len(src_lines), line_no + 3)
                    snippet = "\n".join(f"{n}: {src_lines[n - 1]}" for n in range(start, finish + 1))
                except (OSError, UnicodeError):
                    pass
            records.append(
                {
                    "kind": failure.group(1),
                    "test": failure.group(2),
                    "exception": exception,
                    "file": target_file,
                    "line": target_line,
                    "function": target_fn,
                    "snippet": snippet,
                    "call_chain": call_chain,
                    "app_chain": app_chain,
                    "cross_file_depth": len({c["file"] for c in app_chain}),
                }
            )
        return records

    @staticmethod
    def _propose_general_repair(source: str, failure: Dict[str, Any]) -> Tuple[Optional[str], str]:
        """Generate a conservative, general (non-hardcoded) repair for common real Python bugs."""
        exc = str(failure.get("exception") or "")
        line_no = int(failure.get("line") or 0)
        lines = source.splitlines()

        # 1. ZeroDivisionError on `sum(seq) / len(seq)` or `num / len(seq)`
        if "ZeroDivisionError" in exc and 1 <= line_no <= len(lines):
            orig_line = lines[line_no - 1]
            m_sum = re.match(
                r"^(\s*return\s+)(sum\(([a-zA-Z_][a-zA-Z0-9_]*)\)\s*/\s*len\(\3\))(.*)$",
                orig_line,
            )
            if m_sum:
                lines[line_no - 1] = f"{m_sum.group(1)}({m_sum.group(2)}) if {m_sum.group(3)} else 0.0{m_sum.group(4)}"
                return ("\n".join(lines) + ("\n" if source.endswith("\n") else ""), "Guarded empty-sequence ZeroDivisionError on sum/len.")
            m_div = re.match(r"^(\s*return\s+)(.+?)\s*/\s*(len\(([a-zA-Z_][a-zA-Z0-9_]*)\))(.*)$", orig_line)
            if m_div:
                lines[line_no - 1] = f"{m_div.group(1)}({m_div.group(2)} / {m_div.group(3)}) if {m_div.group(4)} else 0.0{m_div.group(5)}"
                return ("\n".join(lines) + ("\n" if source.endswith("\n") else ""), "Guarded empty-sequence ZeroDivisionError on division by len().")

        # 2. Safe AST repairs (mutable default args, bare except:, == None / == bool)
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return (None, "SyntaxError requires manual inspection or explicit syntax repair.")

        changed = False

        class _RepairTransformer(ast.NodeTransformer):
            def visit_FunctionDef(self, node: ast.FunctionDef):
                nonlocal changed
                self.generic_visit(node)
                params = list(node.args.posonlyargs) + list(node.args.args)
                offset = len(params) - len(node.args.defaults)
                prefix = []
                for i, val in enumerate(node.args.defaults):
                    if isinstance(val, (ast.List, ast.Dict, ast.Set)):
                        prefix.append((params[offset + i].arg, val))
                        node.args.defaults[i] = ast.Constant(None)
                        changed = True
                if prefix:
                    guards = [
                        ast.If(
                            test=ast.Compare(left=ast.Name(id=n, ctx=ast.Load()), ops=[ast.Is()], comparators=[ast.Constant(None)]),
                            body=[ast.Assign(targets=[ast.Name(id=n, ctx=ast.Store())], value=v)],
                            orelse=[],
                        )
                        for n, v in prefix
                    ]
                    node.body[0:0] = guards
                return node

            def visit_ExceptHandler(self, node: ast.ExceptHandler):
                nonlocal changed
                self.generic_visit(node)
                if node.type is None:
                    node.type = ast.Name(id="Exception", ctx=ast.Load())
                    changed = True
                return node

            def visit_Compare(self, node: ast.Compare):
                nonlocal changed
                self.generic_visit(node)
                new_ops = []
                for op, comp in zip(node.ops, node.comparators):
                    if isinstance(comp, ast.Constant) and (comp.value is None or isinstance(comp.value, bool)):
                        if isinstance(op, ast.Eq):
                            new_ops.append(ast.Is())
                            changed = True
                            continue
                        if isinstance(op, ast.NotEq):
                            new_ops.append(ast.IsNot())
                            changed = True
                            continue
                    new_ops.append(op)
                node.ops = new_ops
                return node

        new_tree = _RepairTransformer().visit(tree)
        if changed:
            ast.fix_missing_locations(new_tree)
            candidate = ast.unparse(new_tree) + "\n"
            ast.parse(candidate)
            return (candidate, "Applied safe AST repair (mutable defaults / bare except / identity comparison).")

        return (None, "No safe automatic patch matched this failure; root cause located for human review.")

    def autonomous_repair_cycle(self, max_attempts: int = 3, mind: Any = None) -> str:
        """Execute the 9-stage Autonomous Software Engineering Loop on the configured repo.

        UNDERSTAND -> PLAN -> DESIGN -> CODE -> EXECUTE -> DEBUG -> VERIFY -> REVISE -> COMPLETE
        Automatically rolls back any edit that fails verification or introduces regressions.
        """
        trace: List[str] = []
        if self.workspace_root is None or not self.permissions.allow_read or not self.permissions.allow_test_execution:
            return (
                "Autonomous repair requires a configured workspace with `allow_read=True` "
                "and `allow_test_execution=True` (plus `allow_edit=True` to apply patches)."
            )
        root = self._require_root()
        trace.append("UNDERSTAND")
        trace.append("PLAN")

        rc0, out0, ran0, fail0 = self._run_tests_raw()
        trace.append("EXECUTE")
        if rc0 == 0:
            trace.append("VERIFY")
            trace.append("COMPLETE")
            self.last_repair_report = {
                "status": "ALREADY_PASSING",
                "stages": trace,
                "tests_ran": ran0,
                "failures_before": 0,
                "failures_after": 0,
                "rolled_back": False,
            }
            return (
                f"**Autonomous SWE Loop — COMPLETE (Already Passing)**\n"
                f"  • **Stages:** `{' -> '.join(trace)}`\n"
                f"  • **Result:** All {ran0} test(s) passed with 0 failures. No edits required."
            )

        failures = self.diagnose_failures(out0)
        trace.append("DEBUG")
        if not failures:
            trace.append("COMPLETE")
            return (
                f"**Autonomous SWE Loop — NEEDS REVIEW**\n"
                f"  • **Stages:** `{' -> '.join(trace)}`\n"
                f"  • **Baseline:** {ran0} test(s) ran, {fail0} failure(s), but no traceback frame mapped inside workspace."
            )

        primary = failures[0]
        target_rel = primary.get("file") or ""
        diag_summary = (
            f"Located `{target_rel}:{primary.get('line')}` in `{primary.get('function')}` "
            f"— `{primary.get('exception')}`"
        )
        trace.append("DESIGN")

        if not self.permissions.allow_edit or not target_rel:
            trace.append("COMPLETE")
            self.last_repair_report = {
                "status": "DIAGNOSED_ONLY",
                "stages": trace,
                "target": target_rel,
                "exception": primary.get("exception"),
                "tests_ran": ran0,
                "failures_before": fail0,
            }
            return (
                f"**Autonomous SWE Loop — DIAGNOSED (Read-Only Mode)**\n"
                f"  • **Stages:** `{' -> '.join(trace)}`\n"
                f"  • **Root cause evidence:** {diag_summary}\n"
                f"  • **Baseline:** {ran0} ran, {fail0} failed. Grant `allow_edit=True` to apply safe verified fixes."
            )

        diffs: List[str] = []
        strategies: List[str] = []
        rolled_back = False
        final_rc, final_ran, final_fail = rc0, ran0, fail0

        for attempt in range(1, max(1, int(max_attempts)) + 1):
            cur_failures = self.diagnose_failures(out0 if attempt == 1 else out_last)
            if not cur_failures:
                break
            f_item = cur_failures[0]
            # Cross-file root-cause selection: walk deepest -> shallowest application frame
            # to locate the exact module where a safe repair applies.
            chain_candidates = list(reversed(f_item.get("app_chain") or [])) or [
                {"file": f_item.get("file") or "", "line": f_item.get("line") or 0, "function": f_item.get("function") or ""}
            ]
            chosen_frame = None
            patched_src = None
            reason = "No safe automatic patch matched this failure; root cause located for human review."
            original_src = ""
            abs_path: Optional[Path] = None
            for cand in chain_candidates:
                c_rel = cand.get("file") or ""
                if not c_rel:
                    continue
                c_abs = self._resolve_file(c_rel, must_exist=True)
                c_src = c_abs.read_text(encoding="utf-8")
                c_item = dict(f_item, file=c_rel, line=cand.get("line", 0), function=cand.get("function", ""))
                c_patch, c_reason = self._propose_general_repair(c_src, c_item)
                if c_patch is not None and c_patch != c_src:
                    chosen_frame = cand
                    patched_src, reason = c_patch, c_reason
                    original_src = c_src
                    abs_path = c_abs
                    break
            strategies.append(reason)
            if chosen_frame is None or abs_path is None or patched_src is None:
                break
            rel_path = chosen_frame.get("file") or ""

            trace.append("CODE")
            self._backup_and_write(abs_path, patched_src)
            diff_lines = list(
                difflib.unified_diff(
                    original_src.splitlines(),
                    patched_src.splitlines(),
                    fromfile=f"a/{rel_path}",
                    tofile=f"b/{rel_path}",
                    lineterm="",
                )
            )
            diffs.append("\n".join(diff_lines[:40]))

            trace.append("EXECUTE")
            rc_new, out_last, ran_new, fail_new = self._run_tests_raw()
            trace.append("VERIFY")

            if rc_new == 0:
                final_rc, final_ran, final_fail = rc_new, ran_new, fail_new
                break
            if fail_new > final_fail or ran_new < final_ran:
                # Regression detected -> rollback immediately!
                self.rollback_last_edit()
                rolled_back = True
                trace.append("REVISE")
                break
            final_rc, final_ran, final_fail = rc_new, ran_new, fail_new
            if fail_new == fail0:
                # No improvement -> rollback cleanly
                self.rollback_last_edit()
                rolled_back = True
                trace.append("REVISE")
                break

        trace.append("COMPLETE")
        status = "FIXED_AND_VERIFIED" if final_rc == 0 else ("ROLLED_BACK" if rolled_back else "UNRESOLVED")
        call_chain_str = " -> ".join(
            f"{c['file']}:{c['line']}({c['function']})" for c in (primary.get("call_chain") or [])
        )
        self.last_repair_report = {
            "status": status,
            "stages": trace,
            "target": target_rel,
            "exception": primary.get("exception"),
            "call_chain": primary.get("call_chain") or [],
            "cross_file_depth": primary.get("cross_file_depth", 1),
            "strategies": strategies,
            "tests_ran": final_ran,
            "failures_before": fail0,
            "failures_after": final_fail,
            "rolled_back": rolled_back,
            "diff": "\n\n".join(diffs),
        }
        self.experience_log.append(dict(self.last_repair_report))
        if mind is not None and hasattr(mind, "experience_episode"):
            try:
                mind.experience_episode(
                    context_cue=f"Autonomous SWE repair ({status}): {target_rel}",
                    narrative=f"{diag_summary} | before={fail0} failed, after={final_fail} failed",
                    focal_concepts=["software_engineering"],
                    emotional_valence=0.6 if status == "FIXED_AND_VERIFIED" else -0.2,
                )
            except Exception:
                pass

        diff_section = f"\n  • **Patch Diff:**\n```diff\n{diffs[0]}\n```" if diffs and not rolled_back else ""
        chain_line = f"\n  • **Call Chain:** `{call_chain_str}`" if call_chain_str else ""
        return (
            f"**Autonomous SWE Loop — {status}**\n"
            f"  • **Stages:** `{' -> '.join(trace)}`\n"
            f"  • **Located:** {diag_summary}{chain_line}\n"
            f"  • **Strategy:** {strategies[0] if strategies else 'none'}\n"
            f"  • **Tests:** {fail0} failed / {ran0} ran  →  {final_fail} failed / {final_ran} ran"
            + (" (rolled back to clean checkpoint)" if rolled_back else "")
            + diff_section
        )

    def _format_test_failures(self, output: str, root: Path) -> str:
        failures = list(_TEST_FAILURE_HEADER.finditer(output))
        if not failures:
            return ""
        details = ["**Failure analysis from test output:**"]
        for index, failure in enumerate(failures[:10]):
            end = failures[index + 1].start() if index + 1 < len(failures) else len(output)
            block = output[failure.start():end]
            exception = next(
                (line.strip() for line in reversed(block.splitlines()) if _EXCEPTION_LINE.match(line.strip())),
                "",
            )
            details.append(f"- {failure.group(1)}: `{failure.group(2)}`")
            if exception:
                details.append(f"  - Reported error: `{exception[:300]}`")

            frames: List[Tuple[Path, int, str]] = []
            for frame in _TRACE_FRAME.finditer(block):
                frame_path = Path(frame.group(1))
                if not frame_path.is_absolute():
                    frame_path = root / frame_path
                try:
                    frame_path = frame_path.resolve(strict=True)
                except OSError:
                    continue
                if self._is_inside(root, frame_path) and not self._is_secret(frame_path):
                    frames.append((frame_path, int(frame.group(2)), frame.group(3)))
            if not frames:
                continue

            application_frames = [
                frame for frame in frames
                if frame[0].relative_to(root).parts[0].lower() != "tests"
            ]
            source_path, line_number, function_name = (application_frames or frames)[-1]
            relative_path = source_path.relative_to(root)
            details.append(f"  - Trace location: `{relative_path}:{line_number}` in `{function_name}`")
            try:
                source_lines = source_path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError):
                continue
            start = max(1, line_number - 2)
            finish = min(len(source_lines), line_number + 2)
            snippet = "\n".join(
                f"{number}: {self._redact_sensitive_text(source_lines[number - 1])}"
                for number in range(start, finish + 1)
            )
            details.append(f"  - Nearby code:\n```text\n{snippet}\n```")

        details.append(
            "This is traceback-based evidence, not a confirmed root cause or an automatic fix."
        )
        return "\n".join(details)

    def run_tests(self) -> str:
        if not self.permissions.allow_test_execution:
            return "Project test execution is disabled; grant test permission to the configured workspace first."
        root = self._require_root()
        try:
            tests_dir = self._resolve_file("tests", must_exist=True)
        except (OSError, ValueError, PermissionError) as exc:
            return f"Could not access the project tests directory: {exc}"
        if not tests_dir.is_dir():
            return "No `tests` directory exists in the configured project workspace."
        command = [
            sys.executable,
            "-B",
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
        ]
        try:
            completed = subprocess.run(
                command,
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=_TEST_TIMEOUT_SECONDS,
                shell=False,
            )
        except subprocess.TimeoutExpired as exc:
            partial = "\n".join(
                part for part in (str(exc.stdout or ""), str(exc.stderr or "")) if part
            )
            return (
                f"Project tests exceeded the {_TEST_TIMEOUT_SECONDS}-second timeout.\n"
                f"{partial[-_MAX_TEST_OUTPUT:]}\n"
                "Tests run as a normal Python process with this user's permissions; this is not a security sandbox."
            )
        except OSError as exc:
            return f"Could not start project tests: {exc}"

        output = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
        output = self._redact_sensitive_text(output)
        status = "PASSED" if completed.returncode == 0 else f"FAILED (exit code {completed.returncode})"
        failure_analysis = self._format_test_failures(output, root) if completed.returncode else ""
        return (
            f"Project tests {status}.\n"
            + (f"{failure_analysis}\n" if failure_analysis else "")
            + f"```text\n{output[-_MAX_TEST_OUTPUT:] or '(no test output)'}\n```\n"
            "Tests run as a normal Python process with this user's permissions; this is not a security sandbox."
        )
