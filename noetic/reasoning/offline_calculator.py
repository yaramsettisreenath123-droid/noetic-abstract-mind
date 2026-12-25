"""Safe, dependency-free arithmetic and single-variable equation solving."""

import ast
import math
import re
import statistics
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Callable, Optional, Tuple


class OfflineCalculator:
    """Evaluate bounded math expressions without eval, imports, or network access."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self._last_purchase: Optional[Tuple[str, int, Decimal, Decimal, Decimal, Decimal]] = None

    _number_words = {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
        "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
        "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
        "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
        "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
        "eighty": "80", "ninety": "90",
    }
    _binary_ops = {
        ast.Add: lambda a, b: a + b,
        ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b,
        ast.FloorDiv: lambda a, b: a // b,
        ast.Mod: lambda a, b: a % b,
        ast.Pow: lambda a, b: a ** b,
    }
    _functions: dict[str, Callable[..., float]] = {
        "abs": abs, "ceil": math.ceil, "floor": math.floor,
        "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "asin": math.asin, "acos": math.acos, "atan": math.atan,
        "radians": math.radians, "degrees": math.degrees,
        "log": math.log, "log10": math.log10, "exp": math.exp,
        "factorial": lambda value: math.factorial(int(value)),
        "gcd": lambda *values: math.gcd(*(int(value) for value in values)),
        "lcm": lambda *values: math.lcm(*(int(value) for value in values)),
        "round": round, "min": min, "max": max,
        "sum": lambda *values: sum(values),
        "mean": lambda *values: statistics.mean(values),
        "median": lambda *values: statistics.median(values),
        "mode": lambda *values: statistics.mode(values),
        "stdev": lambda *values: statistics.stdev(values),
        "variance": lambda *values: statistics.variance(values),
    }
    _constants = {"pi": math.pi, "e": math.e, "tau": math.tau}

    def calculate(self, text: str) -> Optional[str]:
        """Return a result for a recognizable calculation, otherwise None."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self, "mind", None), "OfflineCalculator", "calculate"):
            return None
        expression = text.lower().strip()
        explicit = bool(re.match(r"^(?:calculate|compute|work\s+out|solve)\b", expression))
        purchase = re.search(
            r"\b(?:i\s+)?(?:bought|buy|purchased)\s+"
            r"(?P<count>\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
            r"(?P<item>[a-z][a-z -]*?)\s+for\s+\$?(?P<price>\d+(?:\.\d+)?)\s+each\b",
            expression,
        )
        payment = re.search(r"\bpaid\s+(?:with\s+)?(?:a\s+)?\$?(?P<paid>\d+(?:\.\d+)?)\b", expression)
        discount_match = re.search(
            r"\b(?P<rate>\d+(?:\.\d+)?)\s*(?:%|percent)\s*(?:off|discount)\b"
            r"|\b(?:discount|off)\s+(?:is\s+)?(?P<alternate>\d+(?:\.\d+)?)\s*(?:%|percent)(?![a-z])",
            expression,
        )
        tax_match = re.search(
            r"\b(?P<rate>\d+(?:\.\d+)?)\s*(?:%|percent)\s+tax\b"
            r"|\btax\s+(?:is\s+|of\s+)?(?P<alternate>\d+(?:\.\d+)?)\s*(?:%|percent)(?![a-z])",
            expression,
        )
        if purchase and payment:
            count = self._count_value(purchase.group("count"))
            price = Decimal(purchase.group("price"))
            paid = Decimal(payment.group("paid"))
            item = purchase.group("item").strip()
            discount = Decimal(
                (discount_match.group("rate") or discount_match.group("alternate"))
                if discount_match else "0"
            )
            tax = Decimal(
                (tax_match.group("rate") or tax_match.group("alternate"))
                if tax_match else "0"
            )
            if discount > 100 or tax > 1000:
                return "I recognized the purchase, but the discount must be at most 100% and tax at most 1000%."
            self._last_purchase = (item, count, price, paid, discount, tax)
            return self._format_money(paid - self._purchase_total(count, price, discount, tax))

        one_more = re.search(
            r"\bwhat\s+if\s+(?:i\s+)?(?:buy|bought|purchase)\s+"
            r"(?P<count>\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+more\b",
            expression,
        )
        if one_more and self._last_purchase:
            item, count, price, paid, discount, tax = self._last_purchase
            new_count = count + self._count_value(one_more.group("count"))
            self._last_purchase = (item, new_count, price, paid, discount, tax)
            return self._format_money(paid - self._purchase_total(new_count, price, discount, tax))

        expression = re.sub(
            r"^(?:calculate|compute|work\s+out|solve|what\s+is|what's)\s*[:\-]?\s*",
            "",
            expression,
        ).strip(" ?.!:=,")
        if not expression or len(expression) > 256:
            return None

        calculus_result = self._calculate_calculus(expression)
        if calculus_result is not None:
            return calculus_result

        allowed_words = set(self._number_words) | {
            "abs", "acos", "asin", "atan", "ceil", "cos", "e", "exp", "factorial",
            "floor", "gcd", "lcm", "log", "log10", "max", "mean", "median", "min",
            "mode", "pi", "round", "sin", "sqrt", "stdev", "sum", "tan", "tau",
            "variance", "radians", "degrees", "plus", "minus", "times", "multiplied", "by", "divided",
            "over", "to", "the", "power", "of", "and", "percent", "percentage",
            "degree", "square", "root", "sine", "cosine", "tangent", "logarithm",
            "average", "standard", "deviation", "std", "add", "subtract", "multiply", "divide",
            "from", "raise", "raised",
        }
        words = re.findall(r"[a-z]+", expression)
        unknown_words = [word for word in words if word not in allowed_words and len(word) != 1]
        has_math_marker = bool(
            re.search(r"\d|[+\-*/%^=()]|\b(?:pi|tau|sqrt|sin|cos|tan|log|mean)\b", expression)
            or any(word in words for word in (
                "plus", "minus", "times", "divided", "percent", "average", "mean",
                "median", "mode", "factorial", "add", "subtract", "multiply", "divide",
            ))
        )
        if unknown_words:
            if explicit and has_math_marker:
                return "I recognized a calculation but couldn't evaluate it safely. Check the expression and try again."
            return None
        if not has_math_marker:
            return None

        expression = self._normalize_expression(expression)

        if expression.count("=") == 1:
            try:
                variable, result = self._solve_equation(expression)
                return result
            except (ArithmeticError, SyntaxError, TypeError, ValueError, OverflowError):
                return "I recognized an equation, but couldn't solve it as a safe single-variable linear or quadratic equation."

        try:
            tree = ast.parse(expression, mode="eval")
            if sum(1 for _ in ast.walk(tree)) > 80:
                return "That calculation is too complex for the offline calculator's safety limit."
            value = self._evaluate(tree)
            return self._format(value)
        except (ArithmeticError, SyntaxError, TypeError, ValueError, OverflowError):
            return "I recognized a calculation but couldn't evaluate it safely. Check the expression and try again."

    @classmethod
    def _count_value(cls, value: str) -> int:
        return int(value) if value.isdigit() else int(cls._number_words[value])

    @staticmethod
    def _purchase_total(count: int, price: Decimal, discount: Decimal, tax: Decimal) -> Decimal:
        subtotal = Decimal(count) * price
        after_discount = subtotal * (Decimal(1) - discount / Decimal(100))
        return (after_discount * (Decimal(1) + tax / Decimal(100))).quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP,
        )

    @staticmethod
    def _format_money(value: Decimal) -> str:
        rounded = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return f"-${abs(rounded):,.2f}" if rounded < 0 else f"${rounded:,.2f}"

    def _normalize_expression(self, expression: str) -> str:
        # People write multiplication as "x", "×", or "·" and division as "÷".
        # Normalize the operator symbols before number words are substituted so
        # "17 x 24" and "17 × 24" reach the same safe AST path as "17 * 24".
        expression = (
            expression.replace("×", "*")
            .replace("·", "*")
            .replace("÷", "/")
        )
        expression = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", expression)
        expression = re.sub(r"(?<=\d)\s*[xX]\s*(?=\()", "*", expression)
        expression = re.sub(r"(?<=\))\s*[xX]\s*(?=\d)", "*", expression)
        tens = {
            "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
            "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
        }
        units = {word: int(value) for word, value in self._number_words.items() if value.isdigit() and int(value) < 10}
        for ten, base in tens.items():
            for unit, digit in units.items():
                if digit:
                    expression = re.sub(rf"\b{ten}\s+{unit}\b", str(base + digit), expression)

        def _hundreds(match: re.Match[str]) -> str:
            head = int(self._number_words[match.group(1)])
            tail_word = match.group(2) or "0"
            tail = tail_word if tail_word.isdigit() else self._number_words.get(tail_word, "0")
            return str(head * 100 + int(tail))

        expression = re.sub(
            r"\b(one|two|three|four|five|six|seven|eight|nine)\s+hundred(?:\s+and\s+(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety))?\b",
            _hundreds,
            expression,
        )
        for word, digit in sorted(self._number_words.items(), key=lambda item: -len(item[0])):
            expression = re.sub(rf"\b{word}\b", digit, expression)

        expression = expression.replace("^", "**")
        replacements = (
            (r"\badd\s+(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?)", r"\1+\2"),
            (r"\bsubtract\s+(\d+(?:\.\d+)?)\s+from\s+(\d+(?:\.\d+)?)", r"\2-\1"),
            (r"\bmultiply\s+(\d+(?:\.\d+)?)\s+by\s+(\d+(?:\.\d+)?)", r"\1*\2"),
            (r"\bdivide\s+(\d+(?:\.\d+)?)\s+by\s+(\d+(?:\.\d+)?)", r"\1/\2"),
            (r"\bmultiplied\s+by\b|\btimes\b", "*"),
            (r"\bdivided\s+by\b|\bover\b", "/"),
            (r"\bplus\b", "+"),
            (r"\bminus\b", "-"),
            (r"\b(?:raised|raise)\s+to\s+(?:the\s+)?power(?:\s+of)?\b|\bto\s+the\s+power\s+of\b", "**"),
            (r"\b(?:the\s+)?square\s+root\s+of\s+([0-9.]+)", r"sqrt(\1)"),
            (r"\bsquare\s+root\b", "sqrt"),
            (r"\bsquare\s+of\s+([0-9.]+)", r"(\1**2)"),
            (r"\bcube\s+of\s+([0-9.]+)", r"(\1**3)"),
            (r"\b(?:sine|sin)\s+(?:of\s+)?([0-9.]+)\s+degrees?\b", r"sin(radians(\1))"),
            (r"\b(?:cosine|cos)\s+(?:of\s+)?([0-9.]+)\s+degrees?\b", r"cos(radians(\1))"),
            (r"\b(?:tangent|tan)\s+(?:of\s+)?([0-9.]+)\s+degrees?\b", r"tan(radians(\1))"),
            (r"\b(?:sine|sin)\s+(?:of\s+)?([0-9.]+)", r"sin(\1)"),
            (r"\b(?:cosine|cos)\s+(?:of\s+)?([0-9.]+)", r"cos(\1)"),
            (r"\b(?:tangent|tan)\s+(?:of\s+)?([0-9.]+)", r"tan(\1)"),
            (r"\b(?:logarithm|log)\s+base\s+([0-9.]+)\s+of\s+([0-9.]+)", r"log(\2,\1)"),
            (r"\b(?:logarithm|log)\s+of\s+([0-9.]+)", r"log(\1)"),
            (r"\bfactorial\s+of\s+([0-9.]+)", r"factorial(\1)"),
            (r"\b(?:average|mean)\s+of\s+((?:\d+(?:\.\d+)?\s*,\s*)+\d+(?:\.\d+)?)", r"mean(\1)"),
            (r"\bmedian\s+of\s+((?:\d+(?:\.\d+)?\s*,\s*)+\d+(?:\.\d+)?)", r"median(\1)"),
            (r"\bmode\s+of\s+((?:\d+(?:\.\d+)?\s*,\s*)+\d+(?:\.\d+)?)", r"mode(\1)"),
            (r"\bsum\s+of\s+((?:\d+(?:\.\d+)?\s*,\s*)+\d+(?:\.\d+)?)", r"sum(\1)"),
            (r"\b(?:standard\s+deviation|std)\s+of\s+((?:\d+(?:\.\d+)?\s*,\s*)+\d+(?:\.\d+)?)", r"stdev(\1)"),
            (r"\bvariance\s+of\s+((?:\d+(?:\.\d+)?\s*,\s*)+\d+(?:\.\d+)?)", r"variance(\1)"),
            (r"\bpercent(?:age)?\s+of\b", "% of"),
        )
        for pattern, replacement in replacements:
            expression = re.sub(pattern, replacement, expression)
        expression = re.sub(
            r"(\d+(?:\.\d+)?)\s*%\s*(?:of\s*)?(\d+(?:\.\d+)?)",
            r"(\1/100)*\2",
            expression,
        )
        expression = re.sub(r"\s+", "", expression)
        return expression

    def _calculate_calculus(self, expression: str) -> Optional[str]:
        derivative = re.match(
            r"^(?:the\s+)?derivative\s+of\s+(.+?)\s+at\s+([a-z])\s*=\s*([-+]?\d+(?:\.\d+)?)$",
            expression,
        )
        integral = re.match(
            r"^(?:the\s+)?integral\s+of\s+(.+?)\s+from\s+([-+]?\d+(?:\.\d+)?)\s+to\s+([-+]?\d+(?:\.\d+)?)$",
            expression,
        )
        if not derivative and not integral:
            return None

        try:
            if derivative:
                body = self._normalize_expression(derivative.group(1))
                variable = derivative.group(2)
                point = float(derivative.group(3))
                tree = ast.parse(body, mode="eval")
                step = 1e-5 * max(1.0, abs(point))
                estimate = (
                    self._evaluate(tree, {variable: point + step})
                    - self._evaluate(tree, {variable: point - step})
                ) / (2 * step)
                return f"approximate derivative {variable}: {self._format(estimate)}"

            body = self._normalize_expression(integral.group(1))
            lower, upper = float(integral.group(2)), float(integral.group(3))
            tree = ast.parse(body, mode="eval")
            intervals = 1000
            width = (upper - lower) / intervals
            total = self._evaluate(tree, {"x": lower}) + self._evaluate(tree, {"x": upper})
            for index in range(1, intervals):
                x_value = lower + index * width
                total += (4 if index % 2 else 2) * self._evaluate(tree, {"x": x_value})
            return f"approximate integral: {self._format(total * width / 3)}"
        except (ArithmeticError, SyntaxError, TypeError, ValueError, OverflowError):
            return "I recognized a calculus problem but couldn't evaluate it safely."

    def _evaluate(self, node: ast.AST, variables: Optional[dict[str, float]] = None) -> float:
        variables = variables or {}
        if isinstance(node, ast.Expression):
            return self._evaluate(node.body, variables)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return self._bounded(float(node.value))
        if isinstance(node, ast.Name) and node.id in self._constants:
            return self._constants[node.id]
        if isinstance(node, ast.Name) and node.id in variables:
            return self._bounded(variables[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in self._binary_ops:
            left = self._evaluate(node.left, variables)
            right = self._evaluate(node.right, variables)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent exceeds safety limit")
            return self._bounded(self._binary_ops[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = self._evaluate(node.operand, variables)
            return self._bounded(value if isinstance(node.op, ast.UAdd) else -value)
        if isinstance(node, (ast.List, ast.Tuple)):
            raise TypeError("Lists are only permitted as function arguments")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in self._functions:
            args = []
            for arg in node.args:
                if isinstance(arg, (ast.List, ast.Tuple)):
                    args.extend(self._evaluate(item, variables) for item in arg.elts)
                else:
                    args.append(self._evaluate(arg, variables))
            if node.keywords:
                raise ValueError("Keyword arguments are not supported")
            if node.func.id == "factorial" and (len(args) != 1 or args[0] < 0 or args[0] > 1000 or not args[0].is_integer()):
                raise ValueError("Factorial input must be an integer from 0 to 1000")
            if node.func.id in ("gcd", "lcm") and any(not value.is_integer() for value in args):
                raise ValueError("gcd and lcm require integer inputs")
            result = self._functions[node.func.id](*args)
            if isinstance(result, (int, float)):
                return self._bounded(float(result))
            raise ValueError("Unsupported result type")
        raise ValueError("Unsupported expression element")

    def _polynomial(self, node: ast.AST, variable: str) -> Tuple[float, float, float]:
        """Represent a polynomial as (quadratic, linear, constant) coefficients."""
        if isinstance(node, ast.Expression):
            return self._polynomial(node.body, variable)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return 0.0, 0.0, float(node.value)
        if isinstance(node, ast.Name) and node.id == variable:
            return 0.0, 1.0, 0.0
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            coefficients = self._polynomial(node.operand, variable)
            sign = -1.0 if isinstance(node.op, ast.USub) else 1.0
            return tuple(sign * value for value in coefficients)
        if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub):
            left = self._polynomial(node.left, variable)
            right = self._polynomial(node.right, variable)
            sign = -1.0 if isinstance(node.op, ast.Sub) else 1.0
            return tuple(left[index] + sign * right[index] for index in range(3))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            left = self._polynomial(node.left, variable)
            right = self._polynomial(node.right, variable)
            product = [0.0] * 5
            left_ascending = (left[2], left[1], left[0])
            right_ascending = (right[2], right[1], right[0])
            for left_power, left_value in enumerate(left_ascending):
                for right_power, right_value in enumerate(right_ascending):
                    product[left_power + right_power] += left_value * right_value
            if any(abs(value) > 1e-12 for value in product[3:]):
                raise ValueError("Polynomial degree exceeds two")
            return product[2], product[1], product[0]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            numerator = self._polynomial(node.left, variable)
            denominator = self._polynomial(node.right, variable)
            if denominator[0] or denominator[1] or denominator[2] == 0:
                raise ValueError("Unsupported denominator")
            return tuple(value / denominator[2] for value in numerator)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if not isinstance(node.right, ast.Constant) or node.right.value not in (0, 1, 2):
                raise ValueError("Only powers up to two can be solved")
            base = self._polynomial(node.left, variable)
            exponent = int(node.right.value)
            if exponent == 0:
                return 0.0, 0.0, 1.0
            if exponent == 1:
                return base
            if base[0]:
                raise ValueError("Polynomial degree exceeds two")
            return base[1] ** 2, 2 * base[1] * base[2], base[2] ** 2
        raise ValueError("Non-linear or unsupported equation")

    def _solve_equation(self, equation: str) -> Tuple[str, str]:
        left_text, right_text = equation.split("=", 1)
        variable_names = set(re.findall(r"\b[a-z]\b", equation)) - {"e"}
        if len(variable_names) != 1:
            raise ValueError("Expected one variable")
        variable = variable_names.pop()
        left = self._polynomial(ast.parse(left_text, mode="eval"), variable)
        right = self._polynomial(ast.parse(right_text, mode="eval"), variable)
        quadratic = left[0] - right[0]
        linear = left[1] - right[1]
        constant = left[2] - right[2]
        if abs(quadratic) < 1e-12:
            if abs(linear) < 1e-12:
                raise ValueError("No unique solution")
            answer = self._bounded(-constant / linear)
            return variable, f"{variable} = {self._format(answer)}"
        discriminant = linear * linear - 4 * quadratic * constant
        if discriminant < 0:
            raise ValueError("No real roots")
        root = math.sqrt(discriminant)
        first = self._bounded((-linear + root) / (2 * quadratic))
        second = self._bounded((-linear - root) / (2 * quadratic))
        if abs(first - second) < 1e-12:
            return variable, f"{variable} = {self._format(first)}"
        return variable, f"{variable} = {self._format(first)} or {variable} = {self._format(second)}"

    @staticmethod
    def _bounded(value: float) -> float:
        if not math.isfinite(value) or abs(value) > 1e100:
            raise ValueError("Result exceeds supported numeric range")
        return value

    @staticmethod
    def _format(value: float) -> str:
        if value.is_integer():
            return str(int(value))
        return f"{value:.10g}"
