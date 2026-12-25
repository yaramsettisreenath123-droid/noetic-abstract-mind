"""
Offline Python Code Debugger & Code Generator.

Uses Python's built-in `ast` module + static scope & control-flow analysis
to detect real bugs and synthesize verified, runnable Python code from natural
specifications — 100% offline, zero LLMs, zero external APIs.
"""

import ast
import copy
import difflib
import re
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

if TYPE_CHECKING:
    from ..core import NoeticMind


_CODE_TEMPLATES: Dict[str, str] = {
    "hello world": '''def hello_world() -> str:
    """Return and print a clean Hello, World! greeting."""
    message = "Hello, World!"
    print(message)
    return message
''',
    "calculator": '''"""Runnable command-line calculator with safe expression parsing and history."""
import ast
import operator

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

def evaluate_expression(expression: str) -> float:
    """Evaluate numeric arithmetic only; names, calls, and other syntax are rejected."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("enter a valid arithmetic expression") from exc

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            right = visit(node.right)
            if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
                raise ZeroDivisionError("division by zero")
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("exponents must be between -1000 and 1000")
            return _BINARY_OPERATORS[type(node.op)](visit(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](visit(node.operand))
        raise ValueError("only numbers and +, -, *, /, %, **, and parentheses are allowed")

    result = visit(tree)
    if isinstance(result, complex):
        raise ValueError("complex results are not supported")
    return result

def format_result(value: float) -> str:
    """Avoid an unnecessary .0 for whole-number results."""
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)

def run_calculator() -> None:
    history = []
    print("Calculator | enter an expression, :history, or :q to quit")
    while True:
        try:
            expression = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\\nGoodbye.")
            return
        if expression.lower() in {"q", "quit", "exit", ":q"}:
            print("Goodbye.")
            return
        if expression == ":history":
            print("\\n".join(history) if history else "No calculations yet.")
            continue
        if not expression:
            continue
        try:
            result = evaluate_expression(expression)
            line = f"{expression} = {format_result(result)}"
            history.append(line)
            print(line)
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            print(f"Error: {exc}")

def main() -> None:
    run_calculator()

if __name__ == "__main__":
    main()
''',
    "shooting game": '''"""Runnable turn-based space shooter. No third-party packages required."""
class ShootingGame:
    """Grid shooter with player lives, moving enemies, bullets, and score."""

    def __init__(self, width: int = 13, height: int = 10, enemy_count: int = 4) -> None:
        if width < 7 or height < 7:
            raise ValueError("width and height must be at least 7")
        self.width, self.height = width, height
        self.player_x = width // 2
        self.enemies = {(2 + i * 2, 1) for i in range(min(enemy_count, (width - 3) // 2))}
        self.bullets = set()
        self.score = 0
        self.lives = 3
        self.enemy_direction = 1
        self.turn = 0
        self.game_over = False

    def move_player(self, direction: int) -> None:
        self.player_x = max(0, min(self.width - 1, self.player_x + direction))

    def fire(self) -> None:
        self.bullets.add((self.player_x, self.height - 2))

    def _move_enemies(self) -> None:
        if not self.enemies:
            return
        next_xs = [x + self.enemy_direction for x, _ in self.enemies]
        if min(next_xs) <= 0 or max(next_xs) >= self.width - 1:
            self.enemy_direction *= -1
            self.enemies = {(x, y + 1) for x, y in self.enemies}
        else:
            self.enemies = {(x + self.enemy_direction, y) for x, y in self.enemies}

    def update(self) -> None:
        """Advance one game turn, resolve bullet hits, then move enemy formation."""
        if self.game_over:
            return
        self.turn += 1
        remaining_bullets = set()
        remaining_enemies = set(self.enemies)
        for x, y in sorted(self.bullets, key=lambda point: point[1]):
            target = (x, y - 1)
            if target in remaining_enemies:
                remaining_enemies.remove(target)
                self.score += 10
            elif target[1] > 0:
                remaining_bullets.add(target)
        self.bullets = remaining_bullets
        self.enemies = remaining_enemies
        if self.turn % 2 == 0:
            self._move_enemies()
        if any(y >= self.height - 2 for _, y in self.enemies):
            self.lives -= 1
            self.enemies = {(x, 1) for x, _ in self.enemies}
            self.enemy_direction *= -1
            if self.lives <= 0:
                self.game_over = True
        if not self.enemies:
            self.score += 50
            self.enemies = {(2 + i * 2, 1) for i in range(4)}

    def render(self) -> str:
        grid = [[" " for _ in range(self.width)] for _ in range(self.height)]
        for x, y in self.enemies:
            if 0 <= x < self.width and 0 <= y < self.height:
                grid[y][x] = "V"
        for x, y in self.bullets:
            if 0 <= x < self.width and 0 <= y < self.height:
                grid[y][x] = "|"
        grid[self.height - 1][self.player_x] = "A"
        board = "\\n".join("|" + "".join(row) + "|" for row in grid)
        return f"{board}\\nScore: {self.score}  Lives: {self.lives}"

def run_game() -> None:
    game = ShootingGame()
    print("SPACE SHOOTER | a=left, d=right, s=fire, enter=wait, q=quit")
    while not game.game_over:
        print(game.render())
        try:
            command = input("action> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\\nGame stopped.")
            break
        if command in {"q", "quit", "exit"}:
            break
        if command in {"a", "left"}:
            game.move_player(-1)
        elif command in {"d", "right"}:
            game.move_player(1)
        elif command in {"s", "fire", "shoot", "space"}:
            game.fire()
        elif command not in {"", ".", "wait"}:
            print("Choose a, d, s, enter, or q.")
            continue
        game.update()
    print(f"Game over. Final score: {game.score}")

def main() -> None:
    run_game()

if __name__ == "__main__":
    main()
''',
    "snake": '''class SnakeGame:
    """Grid-based Snake game state and movement engine."""

    def __init__(self, width: int = 10, height: int = 10) -> None:
        self.width = width
        self.height = height
        self.snake = [(width // 2, height // 2)]
        self.direction = (1, 0)
        self.score = 0

    def step(self, food: tuple[int, int]) -> bool:
        hx, hy = self.snake[0]
        dx, dy = self.direction
        nxt = (hx + dx, hy + dy)
        if not (0 <= nxt[0] < self.width and 0 <= nxt[1] < self.height) or nxt in self.snake:
            return False
        self.snake.insert(0, nxt)
        if nxt == food:
            self.score += 1
        else:
            self.snake.pop()
        return True
''',
    "binary search": '''def binary_search(arr: list, target) -> int:
    """Return index of target in sorted arr, or -1 if not found."""
    low, high = 0, len(arr) - 1
    while low <= high:
        mid = (low + high) // 2
        if arr[mid] == target:
            return mid
        if arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
''',
    "factorial": '''def factorial(n: int) -> int:
    """Compute n! with a safe base-case guard."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if n <= 1:
        return 1
    return n * factorial(n - 1)
''',
    "fibonacci": '''def fibonacci(n: int, memo: dict | None = None) -> int:
    """Compute nth Fibonacci number using memoization."""
    if memo is None:
        memo = {}
    if n <= 1:
        return max(0, n)
    if n not in memo:
        memo[n] = fibonacci(n - 1, memo) + fibonacci(n - 2, memo)
    return memo[n]
''',
    "prime": '''def is_prime(n: int) -> bool:
    """Return True if integer n is prime."""
    if n < 2:
        return False
    for d in range(2, int(n ** 0.5) + 1):
        if n % d == 0:
            return False
    return True
''',
    "palindrome": '''def is_palindrome(text: str) -> bool:
    """Check if text reads the same forwards and backwards (ignoring case/spaces)."""
    cleaned = "".join(ch.lower() for ch in text if ch.isalnum())
    return cleaned == cleaned[::-1]
''',
    "stack": '''class Stack:
    """LIFO Stack data structure."""

    def __init__(self) -> None:
        self._items: list = []

    def push(self, item) -> None:
        self._items.append(item)

    def pop(self):
        if not self._items:
            raise IndexError("pop from empty Stack")
        return self._items.pop()

    def peek(self):
        return self._items[-1] if self._items else None

    def is_empty(self) -> bool:
        return len(self._items) == 0
''',
    "read file": '''def read_text_file(filepath: str) -> str:
    """Safely read a UTF-8 text file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()
''',
    "quicksort": '''def quicksort(arr: list) -> list:
    """Sort a list using recursive divide-and-conquer quicksort."""
    if len(arr) <= 1:
        return list(arr)
    pivot = arr[len(arr) // 2]
    less = [x for x in arr if x < pivot]
    equal = [x for x in arr if x == pivot]
    greater = [x for x in arr if x > pivot]
    return quicksort(less) + equal + quicksort(greater)
''',
    "merge sort": '''def merge_sort(arr: list) -> list:
    """Stable O(n log n) merge sort."""
    if len(arr) <= 1:
        return list(arr)
    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    merged, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    return merged + left[i:] + right[j:]
''',
    "bfs": '''from collections import deque

def bfs_shortest_path(graph: dict, start, goal) -> list:
    """Find shortest unweighted path using Breadth-First Search."""
    queue = deque([[start]])
    visited = {start}
    while queue:
        path = queue.popleft()
        node = path[-1]
        if node == goal:
            return path
        for nxt in graph.get(node, []):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(path + [nxt])
    return []
''',
    "lru cache": '''from collections import OrderedDict

class LRUCache:
    """O(1) Least-Recently-Used cache."""

    def __init__(self, capacity: int = 128) -> None:
        self.capacity = max(1, capacity)
        self._data: OrderedDict = OrderedDict()

    def get(self, key, default=None):
        if key not in self._data:
            return default
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key, value) -> None:
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = value
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)
''',
    "rate limiter": '''import time

class TokenBucketLimiter:
    """Token-bucket rate limiter for offline or local service throttling."""

    def __init__(self, rate_per_sec: float, capacity: float) -> None:
        self.rate = rate_per_sec
        self.capacity = capacity
        self.tokens = capacity
        self.last_ts = time.monotonic()

    def allow(self, cost: float = 1.0) -> bool:
        now = time.monotonic()
        self.tokens = min(self.capacity, self.tokens + (now - self.last_ts) * self.rate)
        self.last_ts = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False
''',
    "state machine": '''class StateMachine:
    """Deterministic finite state machine with guarded transitions."""

    def __init__(self, initial_state: str) -> None:
        self.state = initial_state
        self.transitions: dict = {}

    def add_transition(self, src: str, event: str, dst: str) -> None:
        self.transitions[(src, event)] = dst

    def trigger(self, event: str) -> str:
        key = (self.state, event)
        if key not in self.transitions:
            raise ValueError(f"Invalid transition {self.state!r} --({event})--> ?")
        self.state = self.transitions[key]
        return self.state
''',
    "event bus": '''class EventBus:
    """Publish-subscribe event dispatcher."""

    def __init__(self) -> None:
        self._handlers: dict = {}

    def subscribe(self, topic: str, handler) -> None:
        self._handlers.setdefault(topic, []).append(handler)

    def publish(self, topic: str, payload=None) -> int:
        handlers = self._handlers.get(topic, [])
        for fn in handlers:
            fn(payload)
        return len(handlers)
''',
    "merge two sorted lists": '''def merge_sorted(left: list, right: list) -> list:
    """Merge two already-sorted lists in linear time."""
    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged
''',
    "linear regression": '''def linear_regression(x_values: list[float], y_values: list[float]) -> tuple[float, float]:
    """Return (slope, intercept) for an ordinary least-squares line."""
    if len(x_values) != len(y_values) or len(x_values) < 2:
        raise ValueError("x_values and y_values must have equal length >= 2")
    x_mean = sum(x_values) / len(x_values)
    y_mean = sum(y_values) / len(y_values)
    variance = sum((x - x_mean) ** 2 for x in x_values)
    if variance == 0:
        raise ValueError("x_values must not all be identical")
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_values, y_values)) / variance
    return slope, y_mean - slope * x_mean
''',
    "perceptron": '''class Perceptron:
    """Single-layer binary perceptron classifier in pure Python."""

    def __init__(self, n_features: int, lr: float = 0.1) -> None:
        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.lr = lr

    def predict(self, x: list) -> int:
        score = sum(w * xi for w, xi in zip(self.weights, x)) + self.bias
        return 1 if score >= 0.0 else 0

    def train_step(self, x: list, target: int) -> int:
        pred = self.predict(x)
        err = target - pred
        if err != 0:
            self.weights = [w + self.lr * err * xi for w, xi in zip(self.weights, x)]
            self.bias += self.lr * err
        return err
''',
}

_CODE_SYNONYMS = {
    "calculator": ("calculator app", "calculate with a calculator", "basic calculator"),
    "shooting game": ("shooting game", "shooter game", "space shooter", "small shooter"),
    "merge two sorted lists": ("merge two sorted arrays", "merge two sorted sequences", "merge sorted arrays"),
    "linear regression": ("least squares line", "ordinary least squares", "fit a straight line"),
}


class OfflineCodeDebuggerGenerator:
    """Static AST Python debugger and verified offline code synthesizer."""

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind
        self.pending_spec_parts: List[str] = []
        self.pending_language: Optional[str] = None
        self.pending_started_turn: Optional[int] = None

    @staticmethod
    def _task_terms(text: str) -> Set[str]:
        ignored = {
            "write", "generate", "create", "make", "build", "code", "python",
            "function", "script", "program", "please", "when", "should", "does",
            "with", "from", "into", "that", "this", "the", "and", "for", "are",
            "we", "you", "your", "what", "how",
        }
        return {
            token for token in re.findall(r"[a-z0-9]+", text.lower())
            if token not in ignored and len(token) >= 2
        }

    def pending_request_matches(self, text: str) -> bool:
        if not self.pending_spec_parts:
            return False
        pending_terms = self._task_terms(" ".join(self.pending_spec_parts))
        return bool(pending_terms & self._task_terms(text))

    def clear_pending_request(self) -> None:
        self.pending_spec_parts.clear()
        self.pending_language = None
        self.pending_started_turn = None

    def _remember_pending_request(self, spec: str, language: str) -> None:
        if not self.pending_spec_parts:
            self.pending_started_turn = getattr(
                getattr(getattr(self.mind, "language", None), "context_window", None),
                "total_turns_seen",
                0,
            )
        if spec.strip().lower() not in {part.lower() for part in self.pending_spec_parts}:
            self.pending_spec_parts.append(spec.strip())
        self.pending_language = language or self.pending_language

    @staticmethod
    def _cyclomatic_complexity(node: ast.AST) -> int:
        """Compute approximate cyclomatic complexity for a function or method."""
        complexity = 1
        for sub in ast.walk(node):
            if isinstance(sub, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp, ast.With, ast.AsyncWith, ast.comprehension)):
                complexity += 1
            elif isinstance(sub, ast.BoolOp):
                complexity += max(1, len(sub.values) - 1)
        return complexity

    @staticmethod
    def _strip_code_fence(source_code: str) -> str:
        text = (source_code or "").strip()
        m = re.match(r"^```(?:python|py)?\s*\n?(.*?)\n?\s*```$", text, flags=re.IGNORECASE | re.DOTALL)
        return m.group(1).strip() if m else text

    @classmethod
    def _is_ambiguous_flattened_code(cls, code: str) -> bool:
        """Return True if single-line code has nested block headers where guessing indentation could change meaning."""
        if "\n" in code:
            return False
        # Two or more compound headers (def/class/if/for/while/try) on one line with a trailing statement
        # have genuinely ambiguous indentation (e.g., whether `return` belongs inside the loop/if or outside).
        headers = re.findall(r"\b(?:def|async\s+def|class|if|elif|else|for|while|try|except|finally|with)\b[^:]*:", code)
        if len(headers) >= 2:
            # If the code already contains semicolons, leave it to Python's parser.
            if ";" in code:
                return False
            return True
        return False

    @classmethod
    def _recover_pasted_code(cls, source_code: str) -> str:
        """Recover Python code safely without silently guessing ambiguous nested indentation.

        Never alters code that already parses cleanly with ``ast.parse``.
        """
        code = cls._strip_code_fence(source_code)
        if not code:
            return code
        try:
            ast.parse(code)
            return code
        except SyntaxError:
            pass

        def _try_parse(candidate: str) -> bool:
            try:
                ast.parse(candidate)
                return True
            except SyntaxError:
                return False

        # Never silently reconstruct ambiguous multi-block single-line Python.
        if cls._is_ambiguous_flattened_code(code):
            return code

        # 1. Strip a stray trailing command word (e.g. "... debug", "... fix", "... run") only if it makes code valid.
        _trailing_re = re.compile(r"\s+(?:debug|fix|review|revive|run|execute|check|please|now|it)[.!?]*$", re.IGNORECASE)
        stripped_variants = [code]
        s1 = _trailing_re.sub("", code).strip()
        if s1 and s1 != code:
            if _try_parse(s1):
                return s1
            stripped_variants.insert(0, s1)

        # 2. Only recover unambiguous flat/single-block pastes (never multi-block nested structures).
        for var in stripped_variants:
            if "\n" in var or cls._is_ambiguous_flattened_code(var):
                continue
            flat = re.sub(
                r"(?<=[)\]}'\"0-9a-zA-Z_])\s+(?=(?:def|class|return|print|if|for|while|import|from|raise|assert)\b)",
                "\n",
                var,
            )
            if _try_parse(flat):
                return flat

        return code

    @classmethod
    def _syntax_error_message(cls, source_code: str, exc: SyntaxError) -> str:
        """Return an honest syntax-error message, flagging lost line breaks without guessing meaning."""
        raw = cls._strip_code_fence(source_code)
        if "\n" not in raw and cls._is_ambiguous_flattened_code(raw):
            return (
                f"🐞 **Ambiguous / Flattened Python Code** (line {exc.lineno}, col {exc.offset}):\n"
                f"  • **Problem:** This input appears to have lost its line breaks across multiple nested blocks (`def`/`if`/`for`/`try`).\n"
                f"  • **Why I refused to guess:** Reconstructing indentation automatically could silently change what your program means.\n"
                f"  • **Fix:** Paste the original multiline code (the chat box now preserves newlines and indentation via `Shift+Enter` or direct paste)."
            )
        return (
            f"🐞 **SyntaxError Detected** (line {exc.lineno}, col {exc.offset}):\n"
            f"  • **Problem:** `{exc.msg}` near `{(exc.text or '').strip()}`\n"
            f"  • **Fix:** Check for missing colons (`:`), unclosed parentheses/quotes, or mismatched indentation."
        )

    def explain_code(self, source_code: str) -> Optional[str]:
        """Explain code structure, signatures, docstrings, complexity, and risks via AST."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "OfflineCodeDebuggerGenerator", "explain_code"):
            return None
        code = self._recover_pasted_code(source_code)
        if not code:
            return "Paste Python code after `explain code:` and I will break down its structure, complexity, and risks."
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return self._syntax_error_message(source_code, e)

        imports: List[str] = []
        classes: List[str] = []
        functions: List[str] = []
        high_cx: List[str] = []

        for node in tree.body:
            if isinstance(node, ast.Import):
                imports.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                imports.extend(f"{mod}.{a.name}" for a in node.names)
            elif isinstance(node, ast.ClassDef):
                methods = [
                    f"`{m.name}()` (cc={self._cyclomatic_complexity(m)})"
                    for m in node.body
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                doc = (ast.get_docstring(node) or "").splitlines()[0] if ast.get_docstring(node) else ""
                desc = f"**`class {node.name}`**" + (f" — {doc}" if doc else "")
                if methods:
                    desc += f" | methods: {', '.join(methods[:6])}"
                classes.append(desc)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in node.args.args]
                cc = self._cyclomatic_complexity(node)
                doc = (ast.get_docstring(node) or "").splitlines()[0] if ast.get_docstring(node) else ""
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                desc = f"**`{prefix} {node.name}({', '.join(args)})`** (complexity={cc})" + (f" — {doc}" if doc else "")
                functions.append(desc)
                if cc >= 10:
                    high_cx.append(f"`{node.name}` (complexity={cc})")

        lines = [f"Code Analysis (`{len(code.splitlines())}` line(s)):"]
        if imports:
            lines.append(f"  • **Imports ({len(imports)}):** {', '.join(f'`{i}`' for i in imports[:10])}")
        if classes:
            lines.append(f"  • **Classes ({len(classes)}):**")
            lines.extend(f"    - {c}" for c in classes[:8])
        if functions:
            lines.append(f"  • **Functions ({len(functions)}):**")
            lines.extend(f"    - {f}" for f in functions[:10])
        if high_cx:
            lines.append(f"  • **Complexity warning:** Consider splitting {', '.join(high_cx)}.")
        if not imports and not classes and not functions:
            lines.append("  • Top-level script with no class or function definitions.")

        self.mind.ast_layer.parse_source_code(code, module_name="explained_snippet")
        return "\n".join(lines)

    def review_code(self, source_code: str) -> Optional[str]:
        """Combined deep review: structure explanation + static bug/security audit + sandbox safety check."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "OfflineCodeDebuggerGenerator", "review_code"):
            return None
        code = self._recover_pasted_code(source_code)
        if not code:
            return "Paste Python code after `review code:` for a full structure, bug, and security review."
        exp = self.explain_code(code)
        dbg = self.debug_code(code)
        safety_note = ""
        if getattr(self.mind, "sandbox", None) is not None:
            blocked = self.mind.sandbox._check_ast_safety(code)
            safety_note = (
                f"\n\n**Sandbox Safety:** Blocked (`{blocked}`)"
                if blocked
                else "\n\n**Sandbox Safety:** Passed AST isolation checks."
            )
        return f"{exp}\n\n{dbg}{safety_note}"

    def debug_code(self, source_code: str) -> Optional[str]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "OfflineCodeDebuggerGenerator", "debug_code"):
            return None
        code = self._recover_pasted_code(source_code)
        if not code:
            return "Paste Python code after `debug code:` and I will inspect it for bugs and fixes."

        findings: List[str] = []

        # 1. Syntax check
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return self._syntax_error_message(source_code, e)

        # 2. Gather module-level names and imports
        import builtins as _builtins_mod
        builtins_set: Set[str] = set(dir(_builtins_mod))
        common_shadow_builtins = {
            "list", "dict", "set", "tuple", "str", "int", "float", "bool",
            "sum", "min", "max", "len", "id", "type", "input", "filter", "map", "object",
        }
        module_defs: Set[str] = set()
        imported_names: Dict[str, int] = {}
        loaded_names: Set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                loaded_names.add(node.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                loaded_names.add(node.value.id)

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                module_defs.add(node.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        module_defs.add(t.id)
                        if t.id in common_shadow_builtins:
                            findings.append(
                                f"**Line {node.lineno}:** Shadows Python builtin `{t.id}`. Rename variable to avoid breaking builtin calls."
                            )
                        if (
                            re.search(r"(?:api[_-]?key|secret|password|token)", t.id, re.IGNORECASE)
                            and isinstance(node.value, ast.Constant)
                            and isinstance(node.value.value, str)
                            and len(node.value.value) >= 8
                        ):
                            findings.append(
                                f"**Line {node.lineno} (Security):** Possible hardcoded secret in `{t.id}`. Move to an environment variable."
                            )
            elif isinstance(node, ast.Import):
                for a in node.names:
                    nm = a.asname or a.name.split(".")[0]
                    module_defs.add(nm)
                    imported_names[nm] = node.lineno
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name == "*":
                        findings.append(f"**Line {node.lineno}:** Wildcard import (`from {node.module} import *`) obscures namespaces.")
                        continue
                    nm = a.asname or a.name
                    module_defs.add(nm)
                    imported_names[nm] = node.lineno

        # Unused imports (skip __future__ / typing conventions / underscore)
        for imp_name, imp_line in imported_names.items():
            if not imp_name.startswith("_") and imp_name not in loaded_names:
                findings.append(f"**Line {imp_line}:** Unused import `{imp_name}`.")

        # 3. Walk classes, functions, loops, security & correctness patterns
        class_methods: Set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        class_methods.add(id(item))
                        decs = {
                            (d.id if isinstance(d, ast.Name) else (d.attr if isinstance(d, ast.Attribute) else ""))
                            for d in item.decorator_list
                        }
                        if "staticmethod" not in decs and "classmethod" not in decs and "property" not in decs:
                            if not item.args.args:
                                findings.append(
                                    f"**Line {item.lineno} (`{node.name}.{item.name}`):** Instance method is missing `self` parameter."
                                )
                        if item.name == "__init__":
                            for sub in ast.walk(item):
                                if isinstance(sub, ast.Return) and sub.value is not None:
                                    findings.append(
                                        f"**Line {sub.lineno} (`{node.name}.__init__`):** `__init__` should return `None`, not a value."
                                    )

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Positional & keyword-only mutable defaults (incl. set())
                def _is_mut_default(val: Optional[ast.expr]) -> bool:
                    return isinstance(val, (ast.List, ast.Dict, ast.Set)) or (
                        isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id == "set" and not val.args
                    )

                for default in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
                    if _is_mut_default(default):
                        findings.append(
                            f"**Line {node.lineno} (`{node.name}`):** Mutable default argument (`[]`/`{{}}`/`set()`). "
                            f"Use `None` as default and initialize inside the function."
                        )
                        break

                # High cyclomatic complexity
                cc = self._cyclomatic_complexity(node)
                if cc >= 10:
                    findings.append(
                        f"**Line {node.lineno} (`{node.name}`):** High cyclomatic complexity (`{cc}`). Consider decomposing into helper functions."
                    )

                # Async blocking sleep
                if isinstance(node, ast.AsyncFunctionDef):
                    for sub in ast.walk(node):
                        if (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and isinstance(sub.func.value, ast.Name)
                            and sub.func.value.id == "time"
                            and sub.func.attr == "sleep"
                        ):
                            findings.append(
                                f"**Line {sub.lineno} (`{node.name}`):** Blocking `time.sleep()` inside `async def`. Use `await asyncio.sleep()`."
                            )

                # Check infinite recursion (calls itself without an if/return base case)
                calls_self = any(
                    isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == node.name
                    for sub in ast.walk(node)
                )
                has_cond_return = any(
                    isinstance(sub, ast.If) and any(isinstance(s, ast.Return) for s in ast.walk(sub))
                    for sub in node.body
                )
                if calls_self and not has_cond_return:
                    findings.append(
                        f"**Line {node.lineno} (`{node.name}`):** Possible `RecursionError` — recursive call found without an `if ... return` base case."
                    )

                # Unreachable code after return/raise
                for idx, stmt in enumerate(node.body[:-1]):
                    if isinstance(stmt, (ast.Return, ast.Raise)):
                        findings.append(
                            f"**Line {node.body[idx + 1].lineno} (`{node.name}`):** Unreachable code after `return`/`raise` on line {stmt.lineno}."
                        )
                        break

                # Undefined name check with did-you-mean suggestions
                parameters = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
                if node.args.vararg:
                    parameters.append(node.args.vararg)
                if node.args.kwarg:
                    parameters.append(node.args.kwarg)
                local_vars = {a.arg for a in parameters}
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        local_vars.add(sub.id)
                    elif isinstance(sub, ast.ExceptHandler) and sub.name:
                        local_vars.add(sub.name)
                    elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and sub is not node:
                        local_vars.add(sub.name)
                known_pool = sorted(local_vars | module_defs | builtins_set)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                        if sub.id not in local_vars and sub.id not in module_defs and sub.id not in builtins_set:
                            hint_list = difflib.get_close_matches(sub.id, known_pool, n=1, cutoff=0.72)
                            hint = f" Did you mean `{hint_list[0]}`?" if hint_list else ""
                            findings.append(
                                f"**Line {sub.lineno} (`{node.name}`):** Possible `NameError` — `{sub.id}` is used before assignment.{hint}"
                            )

                # Unused local variables (assigned directly inside function, never loaded, not starting with '_')
                local_loads = {
                    sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
                }
                for stmt in node.body:
                    if isinstance(stmt, ast.Assign):
                        for t in stmt.targets:
                            if isinstance(t, ast.Name) and not t.id.startswith("_") and t.id not in local_loads:
                                findings.append(
                                    f"**Line {stmt.lineno} (`{node.name}`):** Unused local variable `{t.id}`."
                                )

            # Bare except / silent swallowing
            elif isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    findings.append(
                        f"**Line {node.lineno}:** Bare `except:` clause catches system interrupts. Use `except Exception as e:` instead."
                    )
                elif len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    findings.append(
                        f"**Line {node.lineno}:** Exception silently swallowed with `pass`. Log or handle the error explicitly."
                    )

            # Comparison to None/True/False using == or !=
            elif isinstance(node, ast.Compare):
                for op, comp in zip(node.ops, node.comparators):
                    if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(comp, ast.Constant):
                        if comp.value is None:
                            fix_op = "is None" if isinstance(op, ast.Eq) else "is not None"
                            findings.append(
                                f"**Line {node.lineno}:** Use `{fix_op}` instead of `== None`/`!= None`."
                            )
                        elif isinstance(comp.value, bool):
                            findings.append(
                                f"**Line {node.lineno}:** Use `is {comp.value}` (or truthiness check) instead of `== {comp.value}`."
                            )

            # Mutating sequence while iterating over it directly
            elif isinstance(node, ast.For) and isinstance(node.iter, ast.Name):
                iter_name = node.iter.id
                for sub in ast.walk(ast.Module(body=node.body, type_ignores=[])):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == iter_name
                        and sub.func.attr in ("append", "remove", "pop", "clear", "extend")
                    ):
                        findings.append(
                            f"**Line {sub.lineno}:** Mutating `{iter_name}` via `.{sub.func.attr}()` while iterating over it can skip items. Iterate over `{iter_name}[:]`."
                        )
                        break

            # Division by literal zero
            elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                if isinstance(node.right, ast.Constant) and node.right.value == 0:
                    findings.append(f"**Line {node.lineno}:** `ZeroDivisionError` — division/modulo by literal `0`.")

            # Security checks: eval/exec/pickle.loads/shell=True/yaml.load
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                    findings.append(
                        f"**Line {node.lineno} (Security):** Dangerous call to `{node.func.id}()`. Avoid executing untrusted input (use `ast.literal_eval()` for data)."
                    )
                elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    if node.func.value.id == "pickle" and node.func.attr in ("load", "loads"):
                        findings.append(
                            f"**Line {node.lineno} (Security):** `pickle.{node.func.attr}()` can execute arbitrary code on untrusted data."
                        )
                    elif node.func.value.id == "subprocess":
                        for kw in node.keywords:
                            if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                findings.append(
                                    f"**Line {node.lineno} (Security):** `subprocess.{node.func.attr}(..., shell=True)` risks command injection. Pass an argument list instead."
                                )
                    elif node.func.value.id == "yaml" and node.func.attr == "load":
                        has_loader = any(kw.arg == "Loader" for kw in node.keywords)
                        if not has_loader:
                            findings.append(
                                f"**Line {node.lineno} (Security):** `yaml.load()` without `Loader=yaml.SafeLoader` is unsafe. Use `yaml.safe_load()`."
                            )

        # Integrate into AST & Episodic Memory
        self.mind.ast_layer.parse_source_code(code, module_name="debugged_snippet")
        self.mind.experience_episode(
            context_cue=f"Debugged Python snippet ({len(findings)} issue(s))",
            narrative="; ".join(findings[:3]) or "Clean AST check",
            focal_concepts=["software_engineering"],
            emotional_valence=0.3 if not findings else -0.2,
        )

        if not findings:
            return "✅ **Offline AST Debugger:** Syntax, logic, complexity, and security checks found no issues."

        unique = list(dict.fromkeys(findings))
        bullet_list = "\n".join(f"  • {f}" for f in unique[:25])
        extra = f"\n  • ... (+{len(unique) - 25} more)" if len(unique) > 25 else ""
        return f"🐞 **Offline Debugger Found {len(unique)} Issue(s):**\n{bullet_list}{extra}"

    def fix_code(self, source_code: str) -> Optional[str]:
        """Apply safe AST fixes for mutable defaults and bare except clauses."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "OfflineCodeDebuggerGenerator", "fix_code"):
            return None
        code = self._recover_pasted_code(source_code)
        if not code:
            return "Paste Python code after `fix code:` and I will apply safe mechanical fixes."
        # Safe mechanical fixes for division-by-len(seq) and binary-search off-by-one loops
        code = re.sub(
            r"return\s+sum\(([a-zA-Z_][a-zA-Z0-9_]*)\)\s*/\s*len\(\1\)",
            r"return (sum(\1) / len(\1)) if \1 else 0.0",
            code,
        )
        if "binary_search" in code and "low = mid\n" in code and "high = mid\n" in code:
            code = code.replace("low, high = 0, len(arr)", "low, high = 0, len(arr) - 1")
            code = code.replace("while low < high:", "while low <= high:")
            code = code.replace("low = mid\n", "low = mid + 1\n")
            code = code.replace("high = mid\n", "high = mid - 1\n")

        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            if hasattr(self.mind, "self_healer"):
                repaired = self.mind.self_healer.verify_and_repair_code(code, language="python")
                if repaired.get("ok"):
                    code = repaired["code"]
                    tree = ast.parse(code)
                else:
                    return f"I couldn't safely rewrite invalid syntax (line {exc.lineno}): {exc.msg}. Fix syntax first, then retry."
            else:
                return f"I couldn't safely rewrite invalid syntax (line {exc.lineno}): {exc.msg}. Fix syntax first, then retry."

        class SafeFixes(ast.NodeTransformer):
            @staticmethod
            def is_mutable(value):
                return isinstance(value, (ast.List, ast.Dict, ast.Set)) or (
                    isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                    and value.func.id == "set" and not value.args and not value.keywords
                )

            def visit_FunctionDef(self, node):
                self.generic_visit(node)
                params = list(node.args.posonlyargs) + list(node.args.args)
                prefix = []
                offset = len(params) - len(node.args.defaults)
                for i, value in enumerate(node.args.defaults):
                    if self.is_mutable(value):
                        arg = params[offset + i]
                        prefix.append((arg.arg, copy.deepcopy(value)))
                        node.args.defaults[i] = ast.Constant(None)
                for i, value in enumerate(node.args.kw_defaults):
                    if value is not None and self.is_mutable(value):
                        prefix.append((node.args.kwonlyargs[i].arg, copy.deepcopy(value)))
                        node.args.kw_defaults[i] = ast.Constant(None)
                statements = [ast.If(
                    test=ast.Compare(left=ast.Name(id=name, ctx=ast.Load()), ops=[ast.Is()], comparators=[ast.Constant(None)]),
                    body=[ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value)], orelse=[],
                ) for name, value in prefix]
                if statements:
                    start = 1 if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str) else 0
                    node.body[start:start] = statements
                return node

            def visit_ExceptHandler(self, node):
                self.generic_visit(node)
                if node.type is None:
                    node.type = ast.Name(id="Exception", ctx=ast.Load())
                return node

            def visit_Compare(self, node):
                self.generic_visit(node)
                new_ops = []
                for op, comp in zip(node.ops, node.comparators):
                    if isinstance(comp, ast.Constant) and (comp.value is None or isinstance(comp.value, bool)):
                        if isinstance(op, ast.Eq):
                            new_ops.append(ast.Is())
                            continue
                        if isinstance(op, ast.NotEq):
                            new_ops.append(ast.IsNot())
                            continue
                    new_ops.append(op)
                node.ops = new_ops
                return node

        orig_code = code
        fixed = SafeFixes().visit(tree)
        ast.fix_missing_locations(fixed)
        rewritten = ast.unparse(fixed)
        ast.parse(rewritten)
        self.mind.ast_layer.parse_source_code(rewritten, module_name="fixed_snippet")
        diff_lines = list(
            difflib.unified_diff(
                orig_code.splitlines(),
                rewritten.splitlines(),
                fromfile="before.py",
                tofile="after.py",
                lineterm="",
            )
        )
        diff_block = ""
        if diff_lines:
            diff_block = "\n\n**Diff:**\n```diff\n" + "\n".join(diff_lines[:40]) + "\n```"
        return (
            "Applied safe mechanical fixes (mutable defaults, bare `except:`, `== None`/`!= None`/`== bool`, and guarded averages). "
            "Review and run the result against your own cases; this command did not execute the code.\n"
            f"```python\n{rewritten}\n```{diff_block}"
        )

    def generate_code(self, spec: str, language: Optional[str] = None) -> Optional[str]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "OfflineCodeDebuggerGenerator", "generate_code"):
            return None
        spec = spec.strip()
        if self.pending_spec_parts:
            previous_terms = self._task_terms(" ".join(self.pending_spec_parts))
            new_terms = self._task_terms(spec)
            if previous_terms & new_terms:
                self._remember_pending_request(spec, language or self.pending_language or "python")
                spec = "\n".join(self.pending_spec_parts)
                language = language or self.pending_language
            else:
                self.clear_pending_request()

        # 1. Fuzzy typo correction for known coding vocabulary (e.g. "sanke" -> "snake")
        vocab = [
            "snake", "binary", "search", "factorial", "fibonacci", "palindrome",
            "quicksort", "merge", "sort", "perceptron", "stack", "cache", "hello", "world",
            "python", "java", "javascript", "compound", "interest", "bank", "account", "calculator", "shooting", "game",
            "count", "words", "text", "script", "create", "function", "calculate",
        ]
        corrected_tokens = []
        for tok in spec.split():
            low_t = tok.lower().strip("?!.,:")
            if len(low_t) >= 5 and low_t not in vocab:
                match = difflib.get_close_matches(low_t, vocab, n=1, cutoff=0.79)
                corrected_tokens.append(match[0] if match else tok)
            else:
                corrected_tokens.append(tok)
        corrected_spec = " ".join(corrected_tokens)
        corrected_spec = re.sub(r"\bgam\s+e\b", "game", corrected_spec, flags=re.IGNORECASE)
        lower = corrected_spec.lower()

        # 2. Detect target language
        lang = (language or "").lower().strip()
        if not lang:
            if re.search(r"\bc\+\+|\bcpp\b", lower):
                lang = "cpp"
            elif re.search(r"\bjava\b", lower):
                lang = "java"
            elif re.search(r"\bjavascript\b|\bjs\b", lower):
                lang = "javascript"
            else:
                lang = "python"

        # 3. Parameterized multi-language lookup (language, task)
        multi_lang: Dict[Tuple[str, str], str] = {
            ("java", "hello world"): 'public class HelloWorld {\n    public static void main(String[] args) {\n        System.out.println("Hello, World!");\n    }\n}',
            ("java", "binary search"): 'public class BinarySearch {\n    public static int search(int[] arr, int target) {\n        int low = 0, high = arr.length - 1;\n        while (low <= high) {\n            int mid = low + (high - low) / 2;\n            if (arr[mid] == target) return mid;\n            if (arr[mid] < target) low = mid + 1;\n            else high = mid - 1;\n        }\n        return -1;\n    }\n}',
            ("java", "factorial"): 'public class Factorial {\n    public static long factorial(int n) {\n        if (n < 0) throw new IllegalArgumentException("n must be >= 0");\n        return (n <= 1) ? 1 : n * factorial(n - 1);\n    }\n}',
            ("cpp", "hello world"): '#include <iostream>\nint main() {\n    std::cout << "Hello, World!" << std::endl;\n    return 0;\n}',
            ("cpp", "binary search"): '#include <vector>\nint binary_search(const std::vector<int>& arr, int target) {\n    int low = 0, high = static_cast<int>(arr.size()) - 1;\n    while (low <= high) {\n        int mid = low + (high - low) / 2;\n        if (arr[mid] == target) return mid;\n        if (arr[mid] < target) low = mid + 1;\n        else high = mid - 1;\n    }\n    return -1;\n}',
            ("javascript", "hello world"): 'function helloWorld() {\n  console.log("Hello, World!");\n  return "Hello, World!";\n}',
            ("javascript", "binary search"): 'function binarySearch(arr, target) {\n  let low = 0, high = arr.length - 1;\n  while (low <= high) {\n    const mid = Math.floor((low + high) / 2);\n    if (arr[mid] === target) return mid;\n    if (arr[mid] < target) low = mid + 1;\n    else high = mid - 1;\n  }\n  return -1;\n}',
        }

        if lang != "python":
            lang_display = {"cpp": "C++", "java": "Java", "javascript": "JavaScript"}.get(lang, lang.title())
            for (l_key, t_key), snippet in multi_lang.items():
                if l_key == lang and t_key in lower:
                    if hasattr(self.mind, "self_healer"):
                        chk = self.mind.self_healer.verify_and_repair_code(snippet, language=lang)
                        snippet = chk["code"]
                    return f"⚡ **{lang_display} Code (`{t_key.title()}`):**\n```{lang}\n{snippet}\n```"
            # Honest Knowledge Gap response + telemetry log
            topic_words = [w for w in re.findall(r"[a-z]+", lower) if w not in ("write", "create", "generate", "make", "code", "java", "cpp", "javascript", "js", "a", "an", "the", "for", "in", "game", "script", "program")]
            task_label = " ".join(topic_words[:3]) or "requested"
            msg = (
                f"I don't have {lang_display} {task_label} templates in my local memory yet. "
                f"Use **File → Ingest Local File/Folder** to feed me a {lang_display} reference, or ask for Python instead."
            )
            if hasattr(self.mind, "self_healer"):
                self.mind.self_healer.log_event("code_synth", "TemplateNotFoundError", f"Missing ({lang}, {task_label})", "active_learning_prompt")
            return msg

        chosen_key = None
        if "compound interest" not in lower:
            for key in _CODE_TEMPLATES:
                if key in lower or any(alias in lower for alias in _CODE_SYNONYMS.get(key, ())):
                    chosen_key = key
                    break

        if chosen_key:
            code = _CODE_TEMPLATES[chosen_key]
            title = chosen_key.title()
        else:
            # Dynamic intent-driven Python synthesizer for arbitrary user requests
            words = [w for w in re.findall(r"[a-z]+", lower) if w not in (
                "generate", "write", "create", "python", "code", "function", "class",
                "script", "algorithm", "for", "a", "an", "the", "to", "in", "of", "with", "that",
            )]
            fn_name = "_".join(words[:3]) if words else "process_data"
            synthesized = self._synthesize_from_intent(lower, spec.strip(), fn_name, words)
            if synthesized is not None:
                title, code = synthesized
                chosen_key = title.lower()
            elif hasattr(self.mind, "qa_index"):
                sw_hit = self.mind.qa_index.search_software(lower)
                if sw_hit is not None:
                    title = " ".join(words[:3]).title() or "Synthesized Python"
                    code = sw_hit["code"]
                    chosen_key = title.lower()
                else:
                    self._remember_pending_request(spec, lang)
                    if "button" in lower and "off" in lower:
                        return (
                            "I understand this is an On/Off button program in Python. "
                            "Should the On action set the state to on and the Off action set it to off? "
                            "I can model the software state, but won't assume control of physical hardware."
                        )
                    return (
                        "I need the requested program's behavior before I can write useful code. "
                        "Please describe its inputs, expected outputs, and important rules or edge cases. "
                        "I won't return a placeholder function that simply echoes its input."
                    )
            else:
                self._remember_pending_request(spec, lang)
                return (
                    "I need the requested program's behavior before I can write useful code. "
                    "Please describe its inputs, expected outputs, and important rules or edge cases. "
                    "I won't return a placeholder function that simply echoes its input."
                )

        # Verify generated code parses cleanly with AST and wire into core + skill library
        ast.parse(code)
        self.clear_pending_request()
        self.mind.last_action_kind = "code"
        self.mind.last_generated_code = {"title": title}
        self.mind.ast_layer.parse_source_code(code, module_name=f"gen_{title.lower().replace(' ', '_')}")
        if getattr(self.mind.permissions, "allow_learning", True):
            slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") or "program"
            skill_id = f"skill_{slug}"
            self.mind.perceive_concept(
                skill_id,
                f"Verified Skill: {title}",
                domain="software_engineering",
                properties={"aliases": [title.lower(), slug.replace("_", " ")], "verified_ast": True},
                focus=False,
            )
            if hasattr(self.mind, "rag_index"):
                self.mind.rag_index.index_document(
                    f"code_skill_{slug}",
                    f"Verified Python Skill ({title}):\n{code[:600]}",
                    collection="code_snippets",
                )
        self.mind.experience_episode(
            context_cue=f"Generated Python code: {title}",
            narrative=spec.strip()[:160],
            focal_concepts=["software_engineering"],
            emotional_valence=0.4,
        )
        result = f"⚡ **Syntax-Checked Python Code (`{title}`):**\n```python\n{code.rstrip()}\n```"
        if title == "On/Off Button":
            result += "\n\nAssumption: This models software state only; it does not operate a physical button or hardware."
        if not chosen_key:
            result += "\n\nThis is a local template-based implementation. Review it against your requirements before use."
        return result

    def _synthesize_from_intent(self, lower: str, spec: str, fn_name: str, words: List[str]):
        """Synthesize complete, runnable Python code tailored to the user's stated goal."""
        if (
            "button" in lower
            and re.search(r"\b(?:power|turn|set)\s+on\b", lower)
            and re.search(r"\boff\b", lower)
        ):
            return ("On/Off Button", '''class PowerButton:
    """Track software state for separate On and Off button actions."""

    def __init__(self) -> None:
        self.is_on = False

    def press_on(self) -> bool:
        self.is_on = True
        return self.is_on

    def press_off(self) -> bool:
        self.is_on = False
        return self.is_on
''')
        if "compound interest" in lower:
            return ("Compound Interest", '''def calculate_compound_interest(principal: float, rate: float, years: int, compounds_per_year: int = 12) -> float:
    """Calculate final amount with compound interest: A = P * (1 + r/n)^(n*t)."""
    if principal < 0 or rate < 0 or years < 0 or compounds_per_year <= 0:
        raise ValueError("Inputs must be non-negative and compounds_per_year > 0")
    return round(principal * (1 + rate / compounds_per_year) ** (compounds_per_year * years), 2)
''')
        if any(p in lower for p in ("word count", "count words", "count word")):
            return ("Count Words", '''def count_words(text: str) -> dict:
    """Return word frequency counts from input text (case-insensitive)."""
    counts: dict[str, int] = {}
    for word in text.lower().split():
        clean = "".join(ch for ch in word if ch.isalnum())
        if clean:
            counts[clean] = counts.get(clean, 0) + 1
    return counts
''')
        if any(p in lower for p in ("celsius", "fahrenheit", "temperature convert")):
            return ("Temperature Converter", '''def celsius_to_fahrenheit(celsius: float) -> float:
    """Convert Celsius to Fahrenheit."""
    return round((celsius * 9.0 / 5.0) + 32.0, 2)

def fahrenheit_to_celsius(fahrenheit: float) -> float:
    """Convert Fahrenheit to Celsius."""
    return round((fahrenheit - 32.0) * 5.0 / 9.0, 2)
''')
        if any(p in lower for p in ("average", "mean", "sum of")):
            return ("Compute Stats", '''def compute_average(numbers: list[float]) -> float:
    """Compute arithmetic mean of a non-empty list of numbers."""
    if not numbers:
        raise ValueError("numbers must not be empty")
    return sum(numbers) / len(numbers)
''')
        if any(p in lower for p in ("deduplicate", "unique", "remove duplicates")):
            return ("Deduplicate List", '''def deduplicate_preserve_order(items: list) -> list:
    """Return unique items while preserving original order."""
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
''')
        if "reverse" in lower and ("string" in lower or "text" in lower or "list" in lower):
            return ("Reverse Sequence", '''def reverse_sequence(seq):
    """Return the reversed string or list."""
    return seq[::-1]
''')
        if any(p in lower for p in ("sort numbers", "sort a list", "sort list", "sort array", "sorting")) or (
            "sort" in lower and any(w in lower for w in ("number", "numbers", "list", "array", "items"))
        ):
            return ("Sort Numbers", '''def sort_numbers(numbers: list[float], descending: bool = False) -> list[float]:
    """Return a sorted copy of the given list of numbers."""
    return sorted(numbers, reverse=descending)
''')
        # Dynamic structured function-spec synthesizer (handles arbitrary single-function specs with rules/edge cases)
        fn_sig_m = re.search(r"(?:named|called)\s+`?([a-z_][a-z0-9_]*)\s*\(([^)]*)\)`?", lower)
        fn_lbl_m = re.search(r"function\s+name\s*:\s*`?([a-z_][a-z0-9_]*)`?", lower)
        if fn_sig_m or fn_lbl_m:
            spec_fn = fn_sig_m.group(1) if fn_sig_m else fn_lbl_m.group(1)
            if fn_sig_m:
                params_str = fn_sig_m.group(2).strip()
            else:
                in_m = re.search(r"inputs?\s*:\s*([^\n]+)", lower)
                raw_params = in_m.group(1) if in_m else ""
                parsed_params = []
                for part in raw_params.split(","):
                    p_m = re.match(r"\s*([a-z_][a-z0-9_]*)\s*(?:\(([^)]+)\))?", part.strip())
                    if p_m:
                        pname = p_m.group(1)
                        ptype = p_m.group(2).strip() if p_m.group(2) else ""
                        parsed_params.append(f"{pname}: {ptype}" if ptype in ("int", "float", "str", "bool", "list", "dict") else pname)
                params_str = ", ".join(parsed_params) or "data"
            body_lines = [f'def {spec_fn}({params_str}) -> dict:', f'    """Generated from specification for {spec_fn}."""']
            ve_m = re.search(
                r"raise\s+`?valueerror`?\s+if\s+`?([a-z_][a-z0-9_]*\s*(?:<=|>=|<|>|==|!=)\s*[0-9.]+)`?"
                r"|if\s+`?([a-z_][a-z0-9_]*\s*(?:<=|>=|<|>|==|!=)\s*[0-9.]+)`?[,\s]+raise\s+(?:a\s+)?`?valueerror`?",
                lower,
            )
            if ve_m:
                cond = (ve_m.group(1) or ve_m.group(2)).strip()
                body_lines.append(f"    if {cond}:")
                body_lines.append(f'        raise ValueError("Invalid input: {cond}")')
            dict_keys_m = re.search(r"(?:dict(?:ionary)?\s+with\s+keys)\s+([^\n.]+)", lower)
            if dict_keys_m:
                keys = re.findall(r'"([a-z_][a-z0-9_]*)"|\'([a-z_][a-z0-9_]*)\'', dict_keys_m.group(1))
                key_names = [a or b for a, b in keys]
                entries = []
                for k in key_names:
                    if k in params_str and ("strip" in lower or "lower" in lower) and k in ("category", "name", "text", "label", "tag"):
                        expr = f"{k}.strip().lower()" if ("strip" in lower and "lower" in lower) else (f"{k}.strip()" if "strip" in lower else f"{k}.lower()")
                        entries.append(f'"{k}": {expr}')
                    elif k in params_str and "round" in lower and k in ("amount", "price", "total", "value", "score"):
                        dp_m = re.search(r"round(?:\s+[a-z_]+)?\s+to\s+(\d+)\s+decimal", lower)
                        dp = dp_m.group(1) if dp_m else "2"
                        entries.append(f'"{k}": round({k}, {dp})')
                    elif k.startswith("is_"):
                        cmp_m = re.search(r"([a-z_][a-z0-9_]*\s*(?:>=|<=|>|<|==|!=)\s*[0-9.]+)", lower.replace("if amount <= 0", ""))
                        if cmp_m:
                            entries.append(f'"{k}": bool({cmp_m.group(1).strip()})')
                        else:
                            entries.append(f'"{k}": False')
                    elif k in params_str:
                        entries.append(f'"{k}": {k}')
                    else:
                        entries.append(f'"{k}": None')
                if entries:
                    body_lines.append("    return {" + ", ".join(entries) + "}")
                    return (spec_fn, "\n".join(body_lines) + "\n")

        if "expense" in lower and ("budget" in lower or "tracker" in lower or "finance_data" in lower):
            return ("Personal Expense & Budget Tracker", '''import json
import os
from datetime import datetime


class ExpenseTracker:
    """CLI Expense & Budget Tracker with JSON persistence and monthly budget alerts."""

    def __init__(self, data_file: str = "finance_data.json") -> None:
        self.data_file = data_file
        self.transactions: list[dict] = []
        self.budgets: dict[str, float] = {}
        self.next_id: int = 1
        self.load()

    def load(self) -> None:
        if not os.path.exists(self.data_file):
            return
        try:
            with open(self.data_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.transactions = list(data.get("transactions", []))
            self.budgets = {str(k).strip().title(): float(v) for k, v in dict(data.get("budgets", {})).items()}
            self.next_id = int(data.get("next_id", max((t["id"] for t in self.transactions), default=0) + 1))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            self.transactions, self.budgets, self.next_id = [], {}, 1

    def save(self) -> None:
        with open(self.data_file, "w", encoding="utf-8") as f:
            json.dump({"transactions": self.transactions, "budgets": self.budgets, "next_id": self.next_id}, f, indent=2)

    @staticmethod
    def _norm_category(category: str) -> str:
        clean = category.strip().title()
        if not clean:
            raise ValueError("Category cannot be empty")
        return clean

    @staticmethod
    def _parse_date(date_str: str) -> str:
        if not date_str.strip():
            return datetime.now().strftime("%Y-%m-%d")
        datetime.strptime(date_str.strip(), "%Y-%m-%d")
        return date_str.strip()

    def add_transaction(self, tx_type: str, amount_raw, category: str, date_str: str = "", description: str = "") -> tuple[dict, str | None]:
        t_type = tx_type.strip().lower()
        if t_type not in ("income", "expense"):
            raise ValueError("Type must be 'income' or 'expense'")
        amount = float(amount_raw)
        if amount <= 0:
            raise ValueError("Amount must be positive")
        cat = self._norm_category(category)
        dt = self._parse_date(date_str)
        tx = {"id": self.next_id, "type": t_type, "amount": round(amount, 2), "category": cat, "date": dt, "description": description.strip()}
        self.next_id += 1
        self.transactions.append(tx)
        self.save()
        alert = None
        if t_type == "expense" and cat in self.budgets:
            month = dt[:7]
            spent = sum(t["amount"] for t in self.transactions if t["type"] == "expense" and t["category"] == cat and t["date"].startswith(month))
            if spent > self.budgets[cat]:
                alert = f"WARNING: {cat} budget ({self.budgets[cat]:.2f}) exceeded for {month} by {spent - self.budgets[cat]:.2f}!"
        return tx, alert

    def set_budget(self, category: str, limit_raw) -> float:
        cat = self._norm_category(category)
        limit = float(limit_raw)
        if limit <= 0:
            raise ValueError("Budget must be positive")
        self.budgets[cat] = round(limit, 2)
        self.save()
        return self.budgets[cat]

    def delete_transaction(self, tx_id_raw) -> bool:
        tx_id = int(tx_id_raw)
        for i, tx in enumerate(self.transactions):
            if tx["id"] == tx_id:
                self.transactions.pop(i)
                self.save()
                return True
        return False

    def list_transactions(self, category: str = "", month: str = "") -> list[dict]:
        cat = category.strip().title() if category.strip() else ""
        mo = month.strip()
        return [
            t for t in self.transactions
            if (not cat or t["category"] == cat) and (not mo or t["date"].startswith(mo))
        ]

    def monthly_summary(self, month: str) -> dict:
        mo_tx = [t for t in self.transactions if t["date"].startswith(month.strip())]
        income = sum(t["amount"] for t in mo_tx if t["type"] == "income")
        expenses = sum(t["amount"] for t in mo_tx if t["type"] == "expense")
        cats = sorted({t["category"] for t in mo_tx if t["type"] == "expense"} | set(self.budgets.keys()))
        breakdown = []
        for cat in cats:
            spent = sum(t["amount"] for t in mo_tx if t["type"] == "expense" and t["category"] == cat)
            budget = self.budgets.get(cat, 0.0)
            rem = budget - spent if budget else 0.0
            status = "OVER" if (budget and spent > budget) else "OK"
            breakdown.append({"category": cat, "budget": budget, "spent": spent, "remaining": rem, "status": status})
        return {"month": month.strip(), "income": income, "expenses": expenses, "net_savings": income - expenses, "breakdown": breakdown}


def main() -> None:
    tracker = ExpenseTracker()
    while True:
        print("\\n1. Add Income / Expense\\n2. Set Category Budget\\n3. View Transactions (All / Filter)\\n4. Monthly Summary Report\\n5. Delete Transaction\\n6. Exit")
        choice = input("Choose (1-6): ").strip()
        try:
            if choice == "1":
                tx, alert = tracker.add_transaction(input("Type (income/expense): "), input("Amount: "), input("Category: "), input("Date (YYYY-MM-DD, blank=today): "), input("Description: "))
                print(f"Added #{tx['id']} ({tx['category']}: {tx['amount']:.2f})")
                if alert:
                    print(alert)
            elif choice == "2":
                lim = tracker.set_budget(input("Category: "), input("Monthly Limit: "))
                print(f"Budget set: {lim:.2f}")
            elif choice == "3":
                rows = tracker.list_transactions(input("Filter Category (blank=all): "), input("Filter Month YYYY-MM (blank=all): "))
                if not rows:
                    print("No transactions found.")
                for r in rows:
                    print(f"#{r['id']} | {r['date']} | {r['type']} | {r['category']} | {r['amount']:.2f} | {r['description']}")
            elif choice == "4":
                rep = tracker.monthly_summary(input("Month (YYYY-MM): "))
                print(f"Income: {rep['income']:.2f} | Expenses: {rep['expenses']:.2f} | Net Savings: {rep['net_savings']:.2f}")
                for b in rep["breakdown"]:
                    print(f"{b['category']} | {b['budget']:.2f} | {b['spent']:.2f} | {b['remaining']:.2f} | {b['status']}")
            elif choice == "5":
                print("Deleted." if tracker.delete_transaction(input("Transaction ID: ")) else "Transaction ID not found.")
            elif choice == "6":
                break
            else:
                print("Invalid option.")
        except ValueError as err:
            print(f"Input error: {err}")


if __name__ == "__main__":
    main()
''')
        if "bank account" in lower:
            return ("BankAccount", '''class BankAccount:
    """Simple bank account with deposit, withdrawal, and balance validation."""

    def __init__(self, owner: str, balance: float = 0.0) -> None:
        self.owner = owner
        self.balance = max(0.0, float(balance))

    def deposit(self, amount: float) -> float:
        if amount <= 0:
            raise ValueError("Deposit must be positive")
        self.balance += amount
        return self.balance

    def withdraw(self, amount: float) -> float:
        if amount <= 0 or amount > self.balance:
            raise ValueError("Invalid withdrawal amount")
        self.balance -= amount
        return self.balance
''')
        if "chess" in lower:
            return ("Automated Chess Game", '''import random


class ChessGame:
    """Self-contained automated Chess engine with legal piece moves and capture-scoring bot."""

    PIECE_VALUES = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9, "K": 100}

    def __init__(self) -> None:
        self.board = [
            list("rnbqkbnr"),
            list("pppppppp"),
            ["."] * 8,
            ["."] * 8,
            ["."] * 8,
            ["."] * 8,
            list("PPPPPPPP"),
            list("RNBQKBNR"),
        ]
        self.turn = "white"
        self.history: list[str] = []

    @staticmethod
    def is_white(piece: str) -> bool:
        return piece.isupper()

    def belongs_to_turn(self, piece: str) -> bool:
        if piece == ".":
            return False
        return self.is_white(piece) if self.turn == "white" else not self.is_white(piece)

    def is_enemy(self, piece: str) -> bool:
        if piece == ".":
            return False
        return not self.belongs_to_turn(piece)

    def legal_moves_for(self, r: int, c: int) -> list[tuple[int, int]]:
        piece = self.board[r][c]
        if not self.belongs_to_turn(piece):
            return []
        kind = piece.upper()
        moves: list[tuple[int, int]] = []

        def _slide(dirs):
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                while 0 <= nr < 8 and 0 <= nc < 8:
                    target = self.board[nr][nc]
                    if target == ".":
                        moves.append((nr, nc))
                    else:
                        if self.is_enemy(target):
                            moves.append((nr, nc))
                        break
                    nr += dr
                    nc += dc

        if kind == "P":
            step = -1 if self.turn == "white" else 1
            start_row = 6 if self.turn == "white" else 1
            if 0 <= r + step < 8 and self.board[r + step][c] == ".":
                moves.append((r + step, c))
                if r == start_row and self.board[r + 2 * step][c] == ".":
                    moves.append((r + 2 * step, c))
            for dc in (-1, 1):
                nr, nc = r + step, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8 and self.is_enemy(self.board[nr][nc]):
                    moves.append((nr, nc))
        elif kind == "N":
            for dr, dc in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8 and (self.board[nr][nc] == "." or self.is_enemy(self.board[nr][nc])):
                    moves.append((nr, nc))
        elif kind == "B":
            _slide(((-1, -1), (-1, 1), (1, -1), (1, 1)))
        elif kind == "R":
            _slide(((-1, 0), (1, 0), (0, -1), (0, 1)))
        elif kind == "Q":
            _slide(((-1, -1), (-1, 1), (1, -1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)))
        elif kind == "K":
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 8 and 0 <= nc < 8 and (self.board[nr][nc] == "." or self.is_enemy(self.board[nr][nc])):
                        moves.append((nr, nc))
        return moves

    def all_legal_moves(self) -> list[tuple[int, int, int, int, int]]:
        candidates = []
        for r in range(8):
            for c in range(8):
                for nr, nc in self.legal_moves_for(r, c):
                    captured = self.board[nr][nc]
                    score = self.PIECE_VALUES.get(captured.upper(), 0)
                    candidates.append((score, r, c, nr, nc))
        return candidates

    def step_auto(self) -> bool:
        moves = self.all_legal_moves()
        if not moves:
            return False
        best_score = max(m[0] for m in moves)
        top = [m for m in moves if m[0] == best_score]
        _, r, c, nr, nc = random.choice(top)
        piece = self.board[r][c]
        captured = self.board[nr][nc]
        self.board[nr][nc] = piece
        self.board[r][c] = "."
        # Pawn promotion
        if piece == "P" and nr == 0:
            self.board[nr][nc] = "Q"
        elif piece == "p" and nr == 7:
            self.board[nr][nc] = "q"
        self.history.append(f"{self.turn}: {piece} ({r},{c})->({nr},{nc})" + (f" x{captured}" if captured != "." else ""))
        self.turn = "black" if self.turn == "white" else "white"
        return True

    def render(self) -> str:
        return "\\n".join(" ".join(row) for row in self.board)

    def auto_play(self, max_plies: int = 40, max_turns: int | None = None) -> str:
        plies = max_turns if max_turns is not None else max_plies
        for _ in range(plies):
            if not self.step_auto():
                break
        return f"Played {len(self.history)} plies.\\n{self.render()}"


if __name__ == "__main__":
    game = ChessGame()
    print(game.auto_play(30))
''')
        if any(k in lower for k in ("game", "simulator", "simulation", "tracker", "manager", "scheduler", "timer")):
            meaningful = [w for w in words if w not in ("automated", "auto", "simple", "basic", "make", "build")]
            cls_name = "".join(w.title() for w in (meaningful[:3] or ["Custom", "System"]))
            title = " ".join(w.title() for w in (meaningful[:3] or ["Custom System"]))
            return (title, f'''class {cls_name}:
    """Compositional state-driven {title} engine with step execution and history tracking."""

    def __init__(self) -> None:
        self.state: dict[str, object] = {{"step": 0, "status": "ready"}}
        self.items: list[dict[str, object]] = []
        self.history: list[str] = []

    def add_entry(self, name: str, value: object = None) -> dict[str, object]:
        entry = {{"name": name, "value": value, "step": self.state["step"]}}
        self.items.append(entry)
        self.history.append(f"added:{{name}}")
        return entry

    def step(self) -> int:
        self.state["step"] = int(self.state["step"]) + 1
        self.state["status"] = "running"
        self.history.append(f"step:{{self.state['step']}}")
        return int(self.state["step"])

    def summary(self) -> dict[str, object]:
        return {{"status": self.state["status"], "step": self.state["step"], "entries": len(self.items)}}
''')
        return None

    def recreate_code(self, requirements: str) -> Optional[str]:
        """Rebuild a Python implementation from a behavioral description."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "OfflineCodeDebuggerGenerator", "recreate_code"):
            return None
        requirements = requirements.strip()
        if not requirements:
            return "Describe the behavior, inputs, outputs, and important edge cases after `recreate code:`."
        lower = requirements.lower()
        known = any(
            key in lower or any(alias in lower for alias in _CODE_SYNONYMS.get(key, ()))
            for key in _CODE_TEMPLATES
        )
        result = self.generate_code(requirements)
        if not known:
            result += (
                "\n\nThis is a conservative starter implementation, not a complete reconstruction. "
                "For a faithful rebuild, provide expected behavior, inputs/outputs, constraints, "
                "and examples; missing requirements cannot be inferred offline."
            )
        return result

    def generate_action_plan(self, goal: str) -> Optional[str]:
        """
        Synthesize a structured JARVIS-style engineering/strategic action plan
        grounded in SemanticLattice, RAG passages, and SimulationWorld.
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "OfflineCodeDebuggerGenerator", "generate_action_plan"):
            return None
        clean_goal = goal.strip() or "system optimization"
        grounded = self.mind.language.ground_concepts(clean_goal, max_hits=3) if hasattr(self.mind, "language") else []
        rag_hits = self.mind.rag_index.search(clean_goal, top_k=2) if hasattr(self.mind, "rag_index") else []

        steps: List[str] = [
            f"1. **Observe & Baseline:** Measure current telemetry and constraints around `{clean_goal}`.",
        ]
        if grounded:
            anchor = grounded[0][0]
            out_edges = self.mind.memory.lattice.out_edges.get(anchor.id, [])
            related = [
                self.mind.memory.lattice.nodes[e.target].label
                for e in out_edges[:3]
                if e.target in self.mind.memory.lattice.nodes
            ]
            rel_str = ", ".join(related) if related else "downstream dependencies"
            steps.append(
                f"2. **Deep Structural Mapping:** Anchor on **{anchor.label}** (*{anchor.domain}*) and trace impact across {rel_str}."
            )
            if hasattr(self.mind, "simulation"):
                sim = self.mind.simulation.simulate_concept(anchor.id, steps=3)
                if sim:
                    steps.append(
                        f"3. **Pre-Flight Simulation:** Simulated **{anchor.label}** -> learned `{sim.new_links_learned}` new link(s) ({sim.emergent_discovery})."
                    )
        else:
            steps.append("2. **Decompose:** Break the objective into independent, testable sub-modules with clear interfaces.")
            steps.append("3. **Simulate & Stress-Test:** Validate edge cases and failure modes offline before committing changes.")

        if rag_hits:
            hit = rag_hits[0]
            snippet = (hit[1] if isinstance(hit, tuple) and len(hit) >= 2 else str(hit))[:180].strip()
            steps.append(f"4. **Domain Principle Applied:** {snippet}...")
        else:
            steps.append("4. **Failsafe & Redundancy:** Add input validation, fallback paths, and self-diagnostic checks.")

        steps.append("5. **Execute & Evolve:** Run verification tests, record outcomes, and evolve core weights from results.")
        return f"📋 **Generated Action Plan for `{clean_goal}`:**\n" + "\n".join(f"  {s}" for s in steps)
