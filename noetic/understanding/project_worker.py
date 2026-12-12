"""Permission-bounded tools for inspecting and testing a software workspace."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import List, Optional, Tuple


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


class SoftwareProjectWorker:
    """Local project tools that never resolve file paths outside one configured root."""

    def __init__(self) -> None:
        self.workspace_root: Optional[Path] = None
        self.permissions = ProjectWorkerPermissions()

    def configure(
        self,
        workspace_root: str,
        *,
        allow_edits: bool = False,
        allow_test_execution: bool = False,
    ) -> None:
        root = Path(workspace_root).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(f"Workspace root is not a directory: {root}")
        self.workspace_root = root
        self.permissions = ProjectWorkerPermissions(
            allow_read=True,
            allow_edit=allow_edits,
            allow_test_execution=allow_test_execution,
        )

    def status(self) -> str:
        if self.workspace_root is None:
            return "Software project worker is not configured; no project files can be accessed."
        return (
            f"Project workspace: `{self.workspace_root}`\n"
            f"Read files: {'enabled' if self.permissions.allow_read else 'disabled'}; "
            f"edit files: {'enabled' if self.permissions.allow_edit else 'disabled'}; "
            f"run project tests: {'enabled' if self.permissions.allow_test_execution else 'disabled'}.\n"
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
