"""Deterministic local actions for reminders, note triage, and folder organization."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
import webbrowser
from typing import Any, Dict, Generator, List, TYPE_CHECKING

if TYPE_CHECKING:
    from ..core import NoeticMind


_CATEGORY_RULES = (
    ("Finance", (".csv",), ("invoice", "receipt", "bill", "tax", "budget", "expense")),
    ("Career", (), ("resume", "cv", "cover_letter", "portfolio")),
    ("Code", (".py", ".js", ".ts", ".java", ".cpp", ".c", ".go", ".rs", ".html", ".css"), ()),
    ("Docs", (".md", ".txt", ".pdf", ".docx", ".doc"), ()),
)


class ActionDispatcher:
    """Executes deterministic local reminders, note, and file-organization actions."""

    def __init__(self, mind: "NoeticMind", notes_root: str | None = None) -> None:
        self.mind = mind
        self.notes_root = notes_root or os.path.join(os.getcwd(), "noetic_notes")
        self.last_action_result: Dict[str, Any] | None = None
        self._pending_approvals: Dict[str, str] = {}

    @staticmethod
    def supports_desktop_command(text: str) -> bool:
        """Preflight the action grammar before executing a requested sequence."""
        value = text.strip().strip(" .!?")
        patterns = (
            r"^(?:please\s+)?(?:open|show)\s+(?:my\s+)?(?:downloads?|documents?|desktop|pictures|music|videos?)(?:\s+folder)?$",
            r"^(?:please\s+)?(?:open|launch|start)\s+(?:the\s+)?(?:calculator|calc|notepad|text editor|paint|task manager|file explorer|explorer)$",
            r"^(?:please\s+)?(?:search (?:the web )?for|google|look up online)\s+.+$",
            r"^(?:please\s+)?(?:(?:play|watch)\s+(?:(?:the\s+)?video\s+)?\S.*|start\s+(?:the\s+)?video(?:\s+.*)?)$",
            r"^(?:please\s+)?(?:look at|read|describe|what(?:'s| is) on)\s+(?:my\s+)?screen$",
            r"^(?:please\s+)?(?:click|tap)\s+(?:on\s+)?(?:the\s+)?\S.*$",
            r"^(?:please\s+)?type\s+(?:the\s+text\s+)?\S.*$",
            r"^(?:please\s+)?press\s+(?:enter|return|tab|escape|esc|backspace|delete|space|up|down|left|right|home|end|pgup|pgdn|f(?:[1-9]|1[0-2]))$",
            r"^(?:please\s+)?(?:open|check|show|find|select).+\b(?:email|mail|inbox)\b.*$",
            r"^(?:please\s+)?(?:open|go to|visit)\s+(?:https?://\S+|youtube|google|wikipedia|github)(?:\s+and\s+search\s+for\s+.+)?$",
        )
        return any(re.fullmatch(pattern, value, re.IGNORECASE) for pattern in patterns)

    @staticmethod
    def _browser_action(url: str, description: str) -> Dict[str, Any]:
        """Open a user-requested public browser destination in the default browser."""
        try:
            opened = webbrowser.open(url, new=2)
        except Exception as exc:
            return {"action": "OPEN_BROWSER", "error": f"Could not open the browser: {exc}"}
        if not opened:
            return {"action": "OPEN_BROWSER", "error": "Windows did not report a browser launch. Check the default browser."}
        return {"action": "OPEN_BROWSER", "description": description, "url": url}

    def play_video(self, request: str) -> Dict[str, Any]:
        """Open a direct video URL, or find the named video on YouTube."""
        target = request.strip().strip("\"'")
        if not target:
            return {"action": "PLAY_VIDEO", "error": "Tell me which video to play."}
        if re.match(r"^https?://", target, re.IGNORECASE):
            return self._browser_action(target, f"Opened video URL: {target}")
        from urllib.parse import quote_plus
        url = "https://www.youtube.com/results?search_query=" + quote_plus(target)
        opened = self._browser_action(url, f"Opened YouTube results for ‘{target}’.")
        if opened.get("error"):
            return {"action": "PLAY_VIDEO", "error": opened["error"]}
        try:
            import pyautogui  # type: ignore[import-not-found]
            import pytesseract  # type: ignore[import-not-found]
        except ImportError:
            return {"action": "PLAY_VIDEO", "error": f"Opened YouTube results for ‘{target}’, but automatic selection needs the desktop OCR packages and Tesseract."}
        time.sleep(5)
        clicked = self.click_visible_text(target)
        if clicked.get("error"):
            return {"action": "PLAY_VIDEO", "error": f"Opened YouTube results for ‘{target}’, but couldn't safely identify its result: {clicked['error']}"}
        return {"action": "PLAY_VIDEO", "description": f"Started the visible YouTube result matching ‘{target}’."}

    def open_email(self, query: str | None = None) -> Dict[str, Any]:
        """Open Gmail inbox or a safely URL-encoded Gmail search query."""
        from urllib.parse import quote
        search = (query or "").strip()
        url = "https://mail.google.com/mail/u/0/#inbox"
        description = "Opened the Gmail inbox."
        if search:
            url = "https://mail.google.com/mail/u/0/#search/" + quote(search, safe="")
            description = f"Opened Gmail search for ‘{search}’. Review the results and choose the intended message."
        result = self._browser_action(url, description)
        result["action"] = "OPEN_EMAIL"
        return result

    @staticmethod
    def open_application(name: str) -> Dict[str, Any]:
        """Launch a small allowlist of common applications by natural name."""
        aliases = {
            "calculator": "calc.exe", "calc": "calc.exe",
            "notepad": "notepad.exe", "text editor": "notepad.exe",
            "paint": "mspaint.exe", "task manager": "taskmgr.exe",
            "file explorer": "explorer.exe", "explorer": "explorer.exe",
        }
        key = name.strip().lower()
        executable = aliases.get(key)
        if not executable:
            return {"action": "OPEN_APPLICATION", "error": f"I don't have a launcher for ‘{name}’. Supported apps: Calculator, Notepad, Paint, Task Manager, and File Explorer."}
        if sys.platform != "win32":
            return {"action": "OPEN_APPLICATION", "error": "These built-in app shortcuts are available on Windows only."}
        try:
            subprocess.Popen([executable], close_fds=True)
        except OSError as exc:
            return {"action": "OPEN_APPLICATION", "error": f"Could not launch {name}: {exc}"}
        return {"action": "OPEN_APPLICATION", "description": f"Opened {name.title()}."}

    @staticmethod
    def open_folder(name: str) -> Dict[str, Any]:
        """Open common user folders without creating or modifying them."""
        key = name.strip().lower()
        folders = {
            "downloads": "Downloads", "download": "Downloads",
            "documents": "Documents", "document": "Documents",
            "desktop": "Desktop", "pictures": "Pictures", "music": "Music", "videos": "Videos",
        }
        folder = folders.get(key)
        if not folder:
            return {"action": "OPEN_FOLDER", "error": f"I don't recognize that folder. Try Downloads, Documents, Desktop, Pictures, Music, or Videos."}
        path = os.path.join(os.path.expanduser("~"), folder)
        if not os.path.isdir(path):
            return {"action": "OPEN_FOLDER", "error": f"The existing {folder} folder was not found at {path}; I did not create it."}
        try:
            if sys.platform == "win32":
                os.startfile(path)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path], close_fds=True)
            else:
                subprocess.Popen(["xdg-open", path], close_fds=True)
        except OSError as exc:
            return {"action": "OPEN_FOLDER", "error": f"Could not open {path}: {exc}"}
        return {"action": "OPEN_FOLDER", "description": f"Opened the existing {folder} folder."}

    def web_search(self, query: str) -> Dict[str, Any]:
        """Open a search query in the browser without claiming to inspect results."""
        clean = query.strip().strip(" .?!")
        if not clean:
            return {"action": "WEB_SEARCH", "error": "Tell me what to search for."}
        from urllib.parse import quote_plus
        url = "https://www.google.com/search?q=" + quote_plus(clean)
        result = self._browser_action(url, f"Opened Google results for ‘{clean}’. Review the results in your browser.")
        result["action"] = "WEB_SEARCH"
        return result

    def read_screen(self) -> Dict[str, Any]:
        """Capture the display and return locally recognized text with line boxes."""
        try:
            import pyautogui  # type: ignore[import-not-found]
            import pytesseract  # type: ignore[import-not-found]
        except ImportError:
            return {
                "action": "READ_SCREEN",
                "error": "Screen reading is unavailable: install Pillow, pyautogui, pytesseract, and the Tesseract OCR engine, then restart Noetic.",
            }
        try:
            if not shutil.which("tesseract"):
                for candidate in (
                    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                    os.path.join(os.path.expanduser("~"), "AppData", "Local", "Programs", "Tesseract-OCR", "tesseract.exe"),
                ):
                    if os.path.isfile(candidate):
                        pytesseract.pytesseract.tesseract_cmd = candidate
                        break
            image = pyautogui.screenshot()
            data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        except Exception as exc:
            return {"action": "READ_SCREEN", "error": f"Could not capture or read the screen: {exc}"}
        lines: Dict[tuple, Dict[str, Any]] = {}
        for index, word in enumerate(data.get("text", [])):
            token = str(word).strip()
            try:
                confidence = float(data["conf"][index])
            except (ValueError, TypeError, KeyError):
                confidence = -1
            if not token or confidence < 20:
                continue
            key = (data["block_num"][index], data["par_num"][index], data["line_num"][index])
            line = lines.setdefault(key, {"words": [], "x0": data["left"][index], "y0": data["top"][index], "x1": 0, "y1": 0})
            x, y, width, height = (int(data[k][index]) for k in ("left", "top", "width", "height"))
            line["words"].append(token)
            line["x0"] = min(line["x0"], x)
            line["y0"] = min(line["y0"], y)
            line["x1"] = max(line["x1"], x + width)
            line["y1"] = max(line["y1"], y + height)
        boxes = [{
            "text": " ".join(line["words"]), "x": line["x0"], "y": line["y0"],
            "width": line["x1"] - line["x0"], "height": line["y1"] - line["y0"],
        } for line in sorted(lines.values(), key=lambda item: (item["y0"], item["x0"]))]
        text = "\n".join(box["text"] for box in boxes)
        controls = self._read_accessibility_tree()
        return {
            "action": "READ_SCREEN",
            "text": text or "I captured the screen but could not read any text.",
            "boxes": boxes,
            "controls": controls,
            "screen": {"width": image.width, "height": image.height},
        }

    @staticmethod
    def _read_accessibility_tree() -> List[Dict[str, Any]]:
        """Read visible Windows UI Automation controls with parent/geometry data."""
        try:
            import uiautomation as auto  # type: ignore[import-not-found]
            root = auto.GetForegroundControl()
            if not root:
                return []
            found: List[Dict[str, Any]] = []
            stack = [(root, "", 0)]
            while stack and len(found) < 500:
                control, parent_name, depth = stack.pop()
                try:
                    name = str(control.Name or "").strip()
                    control_type = str(control.ControlTypeName or "UnknownControl")
                    rect = control.BoundingRectangle
                    bounds = {"x": int(rect.left), "y": int(rect.top), "width": int(rect.right - rect.left), "height": int(rect.bottom - rect.top)}
                    offscreen = bool(control.IsOffscreen)
                    enabled = bool(control.IsEnabled)
                    if name and not offscreen:
                        found.append({"name": name, "type": control_type, "parent": parent_name, "depth": depth, "bounds": bounds, "enabled": enabled, "_control": control})
                    if depth < 7:
                        children = control.GetChildren()
                        for child in reversed(children):
                            stack.append((child, name or parent_name, depth + 1))
                except Exception:
                    continue
            return found
        except Exception:
            return []

    def request_action_approval(self, command: str) -> Dict[str, Any]:
        approval_id = uuid.uuid4().hex[:8]
        self._pending_approvals[approval_id] = command.strip()
        return {"approval_id": approval_id, "command": command.strip()}

    def approve_action(self, approval_id: str) -> Dict[str, Any]:
        command = self._pending_approvals.pop(approval_id.strip().lower(), None)
        if not command:
            return {"action": "APPROVE_ACTION", "error": "That approval is missing, expired, or already used."}
        match = re.match(r"^(?:click|tap)\s+(?:on\s+)?(?:the\s+)?(.+?)\s*[.!?]*$", command, re.IGNORECASE)
        if match:
            return self.click_visible_text(match.group(1), approved=True)
        key_match = re.match(r"^press\s+(enter|return)\s*[.!?]*$", command, re.IGNORECASE)
        if key_match:
            return self.press_key(key_match.group(1))
        return {"action": "APPROVE_ACTION", "error": "This approval cannot be executed by the available UI action handler."}

    def click_visible_text(self, target: str, *, approved: bool = False) -> Dict[str, Any]:
        """Click a uniquely OCR-matched visible text line in the active window."""
        from difflib import SequenceMatcher
        request = re.sub(r"\s+", " ", target.strip().lower())
        if not request:
            return {"action": "CLICK_TEXT", "error": "Tell me which visible text to click."}
        if not approved and re.search(r"\b(send|delete|remove|purchase|buy|pay|checkout|submit|confirm)\b", request):
            approval = self.request_action_approval(f"click {target}")
            return {"action": "CLICK_TEXT", "approval_required": approval, "error": f"Approval required before clicking ‘{target}’. Say ‘approve action {approval['approval_id']}’ to continue."}
        scan = self.read_screen()
        if scan.get("error"):
            return {"action": "CLICK_TEXT", "error": scan["error"]}
        lines = scan.get("boxes", [])
        controls = scan.get("controls", [])
        exact_controls = [
            item for item in controls
            if item.get("enabled") and request in str(item.get("name", "")).lower()
        ]
        if len(exact_controls) == 1:
            control = exact_controls[0]["_control"]
            try:
                control.Click()
                time.sleep(0.4)
                after = self.read_screen()
                changed = bool(after.get("text")) and after.get("text") != scan.get("text")
                return {
                    "action": "CLICK_TEXT",
                    "description": f"Clicked {exact_controls[0]['type']} ‘{exact_controls[0]['name']}’ under ‘{exact_controls[0]['parent']}’." if changed else "The control was invoked, but I could not verify a visible change.",
                    "verified": changed,
                    "control_type": exact_controls[0]["type"],
                    "parent": exact_controls[0]["parent"],
                }
            except Exception:
                pass
        scored = []
        for box in lines:
            candidate = re.sub(r"[^a-z0-9]+", " ", box["text"].lower()).strip()
            wanted = re.sub(r"[^a-z0-9]+", " ", request).strip()
            score = 1.0 if wanted and wanted in candidate else SequenceMatcher(None, wanted, candidate).ratio()
            if score >= 0.72:
                scored.append((score, box))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        if not scored or (len(scored) > 1 and scored[0][0] - scored[1][0] < 0.08):
            return {"action": "CLICK_TEXT", "error": f"I couldn't identify one unambiguous visible match for ‘{target}’; nothing was clicked."}
        box = scored[0][1]
        try:
            import pyautogui  # type: ignore[import-not-found]
            pyautogui.click(box["x"] + box["width"] // 2, box["y"] + box["height"] // 2)
        except Exception as exc:
            return {"action": "CLICK_TEXT", "error": f"Could not click the matched text: {exc}"}
        time.sleep(0.4)
        after = self.read_screen()
        changed = bool(after.get("text")) and after.get("text") != scan.get("text")
        return {"action": "CLICK_TEXT", "description": f"Clicked visible text ‘{box['text']}’." if changed else "The click was sent, but I could not verify a visible change.", "verified": changed}

    @staticmethod
    def type_into_focused_app(text: str) -> Dict[str, Any]:
        """Type literal user-provided text into the currently focused control."""
        try:
            import pyautogui  # type: ignore[import-not-found]
            pyautogui.write(text, interval=0.01)
        except Exception as exc:
            return {"action": "TYPE_TEXT", "error": f"Could not type into the focused app: {exc}"}
        return {"action": "TYPE_TEXT", "description": f"Typed {len(text)} characters into the focused control."}

    @staticmethod
    def press_key(key: str) -> Dict[str, Any]:
        """Press a recognized keyboard key in the active application."""
        aliases = {"return": "enter", "escape": "esc", "control": "ctrl", "windows": "win"}
        normalized = aliases.get(key.strip().lower(), key.strip().lower())
        allowed = {"enter", "tab", "esc", "backspace", "delete", "space", "up", "down", "left", "right", "home", "end", "pgup", "pgdn"}
        allowed.update(f"f{index}" for index in range(1, 13))
        allowed.update({"ctrl", "shift", "alt", "win"})
        if normalized not in allowed:
            return {"action": "PRESS_KEY", "error": f"Key ‘{key}’ is not in the supported key list."}
        try:
            import pyautogui  # type: ignore[import-not-found]
            pyautogui.press(normalized)
        except Exception as exc:
            return {"action": "PRESS_KEY", "error": f"Could not press {key}: {exc}"}
        return {"action": "PRESS_KEY", "description": f"Pressed {normalized}."}

    @staticmethod
    def verify_action_result(step: Any, result: Dict[str, Any] | None, before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
        """Verify a step from OCR-visible state before and after the action."""
        if not result:
            return {"verified": False, "reason": "Action handler returned no structured result."}
        if result.get("error"):
            return {"verified": False, "reason": result["error"]}
        if result.get("verified") is not None:
            return {"verified": bool(result["verified"]), "reason": "Action handler's visual check."}
        if step.kind == "read_screen":
            verified = bool(result.get("text")) and not str(result.get("text", "")).startswith("Action skipped:")
            return {"verified": verified, "reason": "OCR returned screen text." if verified else "OCR returned no text."}
        if before.get("error") or after.get("error"):
            return {"verified": False, "reason": "Could not capture both before and after screen states."}
        before_text = str(before.get("text", ""))
        after_text = str(after.get("text", ""))
        if step.kind == "type":
            match = re.match(r"type\s+(?:the\s+text\s+)?[\"']?(.+?)[\"']?\s*[.!?]*$", step.command, re.IGNORECASE)
            expected = match.group(1).strip(" \"'") if match else ""
            verified = bool(expected and expected.lower() in after_text.lower())
            return {"verified": verified, "reason": "Typed text is visible after input." if verified else "Typed text was not visible in the follow-up screen capture."}
        verified = bool(after_text and after_text != before_text)
        return {"verified": verified, "reason": "Visible screen content changed after the action." if verified else "No visible screen change could be confirmed."}

    def _experience_db(self) -> sqlite3.Connection:
        os.makedirs(self.notes_root, exist_ok=True)
        connection = sqlite3.connect(os.path.join(self.notes_root, "desktop_action_experiences.sqlite3"), timeout=5.0)
        connection.execute(
            """CREATE TABLE IF NOT EXISTS experiences (
                goal_key TEXT PRIMARY KEY, goal TEXT NOT NULL, steps_json TEXT NOT NULL,
                outcomes_json TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                success_count INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL
            )"""
        )
        return connection

    @staticmethod
    def _experience_key(goal: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", goal.lower()).strip()

    def find_action_experience(self, goal: str) -> Dict[str, Any] | None:
        key = self._experience_key(goal)
        connection = None
        try:
            connection = self._experience_db()
            row = connection.execute(
                "SELECT goal, steps_json, outcomes_json, attempts, success_count, updated_at FROM experiences WHERE goal_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None
            return {"goal": row[0], "steps": json.loads(row[1]), "outcomes": json.loads(row[2]), "attempts": row[3], "success_count": row[4], "updated_at": row[5]}
        except (OSError, sqlite3.Error, json.JSONDecodeError):
            return None
        finally:
            if connection is not None:
                connection.close()

    def record_action_experience(self, goal: str, steps: List[Any], results: List[Dict[str, Any]], success: bool) -> None:
        key = self._experience_key(goal)
        if not key:
            return
        clean_steps = [step.command for step in steps]
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        connection = None
        try:
            connection = self._experience_db()
            connection.execute(
                """INSERT INTO experiences(goal_key, goal, steps_json, outcomes_json, attempts, success_count, updated_at)
                   VALUES (?, ?, ?, ?, 1, ?, ?)
                   ON CONFLICT(goal_key) DO UPDATE SET goal=excluded.goal, steps_json=excluded.steps_json,
                     outcomes_json=excluded.outcomes_json, attempts=experiences.attempts+1,
                     success_count=experiences.success_count+excluded.success_count, updated_at=excluded.updated_at""",
                (key, goal, json.dumps(clean_steps), json.dumps(results), int(success), now),
            )
            connection.commit()
        except (OSError, sqlite3.Error):
            return
        finally:
            if connection is not None:
                connection.close()

    def select_today_email(self) -> Dict[str, Any]:
        """Open Gmail's today-only search and click the top visible result row."""
        today = date.today()
        tomorrow = today.fromordinal(today.toordinal() + 1)
        query = f"after:{today:%Y/%m/%d} before:{tomorrow:%Y/%m/%d}"
        opened = self.open_email(query)
        if opened.get("error"):
            return {"action": "SELECT_TODAY_EMAIL", "error": opened["error"]}
        try:
            import pyautogui  # type: ignore[import-not-found]
            import pytesseract  # type: ignore[import-not-found]
        except ImportError:
            return {"action": "SELECT_TODAY_EMAIL", "error": "Opened today's Gmail search, but UI selection needs the desktop OCR packages and Tesseract OCR engine."}
        time.sleep(5)
        scan = self.read_screen()
        if scan.get("error"):
            return {"action": "SELECT_TODAY_EMAIL", "error": scan["error"]}
        visible = scan.get("text", "")
        if re.search(r"\b(sign in|choose an account|verify it.?s you|captcha)\b", visible, re.IGNORECASE):
            return {"action": "SELECT_TODAY_EMAIL", "error": "Gmail requires sign-in or verification. Sign in in the browser, then ask again; no message was clicked."}
        accessible_rows = [
            item for item in scan.get("controls", [])
            if item.get("enabled")
            and re.search(r"(?:DataItem|ListItem|TableItem|Row)Control", item.get("type", ""), re.IGNORECASE)
            and re.search(r"\b(?:\d{1,2}:\d{2}\s*(?:am|pm)|\d{1,2}\s*(?:am|pm))\b", item.get("name", ""), re.IGNORECASE)
            and item.get("bounds", {}).get("y", 0) > 120
        ]
        if accessible_rows:
            row = min(accessible_rows, key=lambda item: item["bounds"]["y"])
            try:
                row["_control"].Click()
                time.sleep(0.5)
                after = self.read_screen()
                changed = bool(after.get("text")) and after.get("text") != visible
                if changed:
                    return {"action": "SELECT_TODAY_EMAIL", "description": f"Opened the top visible Gmail {row['type']} result: {row['name']}", "verified": True}
            except Exception:
                pass
        time_lines = [box for box in scan.get("boxes", []) if re.search(r"\b(?:\d{1,2}:\d{2}\s*(?:am|pm)|\d{1,2}\s*(?:am|pm))\b", box["text"], re.IGNORECASE) and box["y"] > 120]
        if not time_lines:
            return {"action": "SELECT_TODAY_EMAIL", "error": "Gmail opened the today-only results, but I couldn't locate a visible message timestamp to select. No message was clicked."}
        row = min(time_lines, key=lambda item: item["y"])
        try:
            pyautogui.click(int(scan["screen"]["width"] * 0.55), row["y"] + max(8, row["height"] // 2))
        except Exception as exc:
            return {"action": "SELECT_TODAY_EMAIL", "error": f"Could not open the visible email result: {exc}"}
        return {"action": "SELECT_TODAY_EMAIL", "description": "Opened the top visible email in Gmail's today-only search."}

    @contextmanager
    def _reminder_connection(self) -> Generator[sqlite3.Connection, None, None]:
        os.makedirs(self.notes_root, exist_ok=True)
        db_path = os.path.join(self.notes_root, "reminders.sqlite3")
        connection = sqlite3.connect(db_path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    description TEXT NOT NULL CHECK (length(trim(description)) > 0),
                    due_at TEXT,
                    status TEXT NOT NULL DEFAULT 'open'
                        CHECK (status IN ('open', 'completed')),
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                )
                """
            )
            yield connection
            connection.commit()
        finally:
            connection.close()

    @staticmethod
    def _validate_reminder_due(due_at: str | None) -> str | None:
        if due_at is None:
            return None
        now = datetime.now().astimezone()
        try:
            if "T" in due_at:
                due_datetime = datetime.fromisoformat(due_at)
                if due_datetime.tzinfo is None:
                    due_datetime = due_datetime.replace(tzinfo=now.tzinfo)
                if due_datetime <= now:
                    return "Reminder time must be in the future."
            elif date.fromisoformat(due_at) < now.date():
                return "Reminder date must be today or later."
        except ValueError:
            return "Use an ISO date (YYYY-MM-DD) or local date-time for the reminder."
        return None

    def create_reminder(self, description: str, due_at: str | None = None) -> Dict[str, Any]:
        clean_description = description.strip()
        if not clean_description:
            return {"action": "CREATE_REMINDER", "error": "A reminder needs a description."}
        if len(clean_description) > 500:
            return {"action": "CREATE_REMINDER", "error": "Reminder descriptions are limited to 500 characters."}
        due_error = self._validate_reminder_due(due_at)
        if due_error:
            return {"action": "CREATE_REMINDER", "error": due_error}

        created_at = datetime.now().astimezone().isoformat(timespec="seconds")
        with self._reminder_connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO reminders (description, due_at, status, created_at)
                VALUES (?, ?, 'open', ?)
                """,
                (clean_description, due_at, created_at),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return an ID for the new reminder.")
            reminder_id = cursor.lastrowid

        if hasattr(self.mind, "world_state"):
            self.mind.world_state.record_claim(
                f"Created local reminder #{reminder_id}: {clean_description}",
                "OBSERVATION",
                "User-authorized local action",
                confidence=0.95,
                category="user_profile",
                domain="local_actions",
            )
        return {
            "action": "CREATE_REMINDER",
            "reminder": {
                "id": reminder_id,
                "description": clean_description,
                "due_at": due_at,
                "status": "open",
                "created_at": created_at,
            },
        }

    def list_reminders(
        self,
        include_completed: bool = False,
        completed_only: bool = False,
    ) -> Dict[str, Any]:
        query = """
            SELECT id, description, due_at, status, created_at, completed_at
            FROM reminders
        """
        if completed_only:
            query += " WHERE status = 'completed'"
        elif not include_completed:
            query += " WHERE status = 'open'"
        query += " ORDER BY CASE WHEN due_at IS NULL THEN 1 ELSE 0 END, due_at, id"
        with self._reminder_connection() as connection:
            rows = connection.execute(query).fetchall()
        return {
            "action": "LIST_REMINDERS",
            "reminders": [dict(row) for row in rows],
        }

    def _set_reminder_status(self, reminder_id: str | int, status: str) -> Dict[str, Any]:
        try:
            numeric_id = int(reminder_id)
        except (TypeError, ValueError):
            return {"action": "UPDATE_REMINDER", "error": "Reminder ID must be a number."}
        if numeric_id < 1:
            return {"action": "UPDATE_REMINDER", "error": "Reminder ID must be positive."}

        with self._reminder_connection() as connection:
            row = connection.execute(
                "SELECT id, description, status FROM reminders WHERE id = ?",
                (numeric_id,),
            ).fetchone()
            if row is None:
                return {"action": "UPDATE_REMINDER", "error": f"Reminder #{numeric_id} was not found."}
            if row["status"] == status:
                return {
                    "action": "UPDATE_REMINDER",
                    "error": f"Reminder #{numeric_id} is already {status}.",
                }
            completed_at = datetime.now().astimezone().isoformat(timespec="seconds") if status == "completed" else None
            connection.execute(
                "UPDATE reminders SET status = ?, completed_at = ? WHERE id = ?",
                (status, completed_at, numeric_id),
            )

        if hasattr(self.mind, "world_state"):
            action = "Completed" if status == "completed" else "Reopened"
            self.mind.world_state.record_claim(
                f"{action} local reminder #{numeric_id}: {row['description']}",
                "OBSERVATION",
                "User-authorized local action",
                confidence=0.95,
                category="user_profile",
                domain="local_actions",
            )
        return {
            "action": "UPDATE_REMINDER",
            "id": numeric_id,
            "description": row["description"],
            "status": status,
        }

    def complete_reminder(self, reminder_id: str | int) -> Dict[str, Any]:
        return self._set_reminder_status(reminder_id, "completed")

    def reopen_reminder(self, reminder_id: str | int) -> Dict[str, Any]:
        return self._set_reminder_status(reminder_id, "open")

    @staticmethod
    def classify_filename(filename: str) -> str:
        low = filename.lower()
        _, ext = os.path.splitext(low)
        for category, exts, keywords in _CATEGORY_RULES:
            if any(kw in low for kw in keywords) or ext in exts:
                return category
        return "Misc"

    def append_note(self, topic: str, content: str, base_dir: str | None = None) -> Dict[str, Any]:
        clean_topic = re.sub(r"[^a-zA-Z0-9_-]+", "_", topic.strip()).strip("_") or "general"
        root = base_dir or self.notes_root
        os.makedirs(root, exist_ok=True)
        note_path = os.path.join(root, f"{clean_topic}.md")
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        entry = f"- [{ts}] {content.strip()}\n"
        with open(note_path, "a", encoding="utf-8") as f:
            f.write(entry)
        if hasattr(self.mind, "rag_index"):
            self.mind.rag_index.index_document(f"note_{clean_topic}", f"{topic}: {content.strip()}")
        if hasattr(self.mind, "world_state"):
            self.mind.world_state.record_claim(
                f"Saved note on {topic} to {note_path}: {content.strip()}",
                "OBSERVATION",
                "User-provided action",
                confidence=0.95,
                supports=True,
            )
        return {"action": "APPEND_NOTE", "topic": clean_topic, "path": note_path, "entry": entry.strip()}

    def organize_folder(self, folder_path: str) -> Dict[str, Any]:
        target_dir = os.path.abspath(folder_path.strip().strip("\"'"))
        if not os.path.isdir(target_dir):
            return {"action": "ORGANIZE_FOLDER", "error": f"Directory not found: {target_dir}", "moved": []}
        moved: List[Dict[str, str]] = []
        for name in sorted(os.listdir(target_dir)):
            src = os.path.join(target_dir, name)
            if not os.path.isfile(src) or name.startswith("."):
                continue
            category = self.classify_filename(name)
            dest_dir = os.path.join(target_dir, category)
            os.makedirs(dest_dir, exist_ok=True)
            dest = os.path.join(dest_dir, name)
            shutil.move(src, dest)
            moved.append({"file": name, "category": category, "destination": dest})
            if hasattr(self.mind, "world_state"):
                self.mind.world_state.record_claim(
                    f"Moved {name} into {category}/ ({dest}).",
                    "OBSERVATION",
                    "User-provided action",
                    confidence=0.98,
                    supports=True,
                )
        return {"action": "ORGANIZE_FOLDER", "directory": target_dir, "count": len(moved), "moved": moved}

    def format_result(self, result: Dict[str, Any]) -> str:
        self.last_action_result = result
        if result.get("error"):
            if result.get("approval_required"):
                return result["error"]
            return f"Action skipped: {result['error']}"
        if result.get("action") == "CREATE_REMINDER":
            reminder = result["reminder"]
            due = f" (due {reminder['due_at']})" if reminder["due_at"] else ""
            return (
                f"Saved local reminder **#{reminder['id']}: {reminder['description']}**{due}. "
                "This version stores and lists reminders but does not send notifications."
            )
        if result.get("action") == "LIST_REMINDERS":
            reminders = result["reminders"]
            if not reminders:
                return "You have no open local reminders."
            lines = [
                f"- **#{item['id']}** {item['description']}"
                + (f" — due {item['due_at']}" if item["due_at"] else "")
                + f" ({item['status']})"
                for item in reminders
            ]
            return "Your local reminders:\n" + "\n".join(lines)
        if result.get("action") == "UPDATE_REMINDER":
            verb = "Completed" if result["status"] == "completed" else "Reopened"
            return f"{verb} reminder **#{result['id']}: {result['description']}**."
        if result.get("action") == "OPEN_BROWSER":
            return result.get("description", "Opened the requested page in your default browser.")
        if result.get("action") == "PLAY_VIDEO":
            return result.get("description", "Opened the requested video destination.")
        if result.get("action") == "OPEN_EMAIL":
            return result.get("description", "Opened email in your default browser.")
        if result.get("action") in {"OPEN_APPLICATION", "OPEN_FOLDER", "WEB_SEARCH"}:
            return result.get("description", "Completed the requested action.")
        if result.get("action") == "READ_SCREEN":
            return result.get("text", "No readable text was found on the screen.")
        if result.get("action") == "SELECT_TODAY_EMAIL":
            return result.get("description", "")
        if result.get("action") in {"CLICK_TEXT", "TYPE_TEXT", "PRESS_KEY"}:
            return result.get("description", "Completed the requested UI action.")
        if result.get("action") == "APPROVE_ACTION":
            return result.get("description", "")
        return f"Executed **{result['action']}**:\n```json\n{json.dumps(result, indent=2)}\n```"
