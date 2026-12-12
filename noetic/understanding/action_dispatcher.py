"""Deterministic local actions for reminders, note triage, and folder organization."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime
import json
import os
import re
import shutil
import sqlite3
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

    @staticmethod
    def format_result(result: Dict[str, Any]) -> str:
        if result.get("error"):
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
        return f"Executed **{result['action']}**:\n```json\n{json.dumps(result, indent=2)}\n```"
