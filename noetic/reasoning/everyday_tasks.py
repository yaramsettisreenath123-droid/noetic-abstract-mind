"""Small, deterministic helpers for everyday planning requests.

These are deliberately bounded capabilities rather than open-ended templates:
a shopping list should name concrete ingredients for the requested dish, and it
should fail honestly when the request is not a shopping list.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

_CORE_STAPLES = ("Olive oil", "Salt", "Black pepper")

_DISH_ITEMS: Dict[str, List[str]] = {
    "pasta": [
        "Pasta (spaghetti, penne, or your preferred shape)",
        "Tomatoes or tomato sauce",
        "Garlic",
        "Onion",
        "Olive oil",
        "Parmesan",
        "Fresh basil",
        "Salt and black pepper",
    ],
    "spaghetti": [
        "Spaghetti",
        "Tomatoes or tomato sauce",
        "Garlic",
        "Olive oil",
        "Parmesan",
        "Fresh basil",
        "Salt and black pepper",
    ],
    "tacos": [
        "Tortillas",
        "Protein (beans, chicken, or beef)",
        "Tomatoes",
        "Onion",
        "Lettuce",
        "Cheese",
        "Lime",
        "Salsa",
    ],
    "salad": [
        "Leafy greens",
        "Tomatoes",
        "Cucumber",
        "Red onion",
        "Olive oil",
        "Lemon or vinegar",
        "Salt and black pepper",
    ],
    "curry": [
        "Rice",
        "Onion",
        "Garlic",
        "Ginger",
        "Tomatoes",
        "Curry powder or paste",
        "Coconut milk or yogurt",
        "Protein or vegetables",
    ],
    "pancakes": [
        "Flour",
        "Eggs",
        "Milk",
        "Baking powder",
        "Sugar",
        "Butter",
        "Salt",
    ],
    "sandwich": [
        "Bread",
        "Protein or filling",
        "Lettuce",
        "Tomato",
        "Cheese",
        "Condiment",
    ],
}

_SHOPPING_RE = re.compile(
    r"^(?:please\s+)?(?:create|make|write|give\s+me|build)\s+(?:a\s+|an\s+|the\s+)?"
    r"(?:shopping|grocery)\s+list\s+(?:for|to\s+make|to\s+cook)\s+(.+?)[.!?]*$",
    flags=re.IGNORECASE,
)


def parse_shopping_list_request(text: str) -> Optional[str]:
    match = _SHOPPING_RE.match((text or "").strip())
    if not match:
        return None
    dish = re.sub(r"^(?:a|an|the)\s+", "", match.group(1).strip(), flags=re.IGNORECASE)
    return dish or None


def shopping_list(text: str) -> Optional[str]:
    dish = parse_shopping_list_request(text)
    if not dish:
        return None
    key = dish.lower().strip(" .!?")
    items = _DISH_ITEMS.get(key)
    if items is None:
        # A generic list is still useful: name the dish itself plus pantry staples.
        items = [f"Main ingredient for {dish}"] + list(_CORE_STAPLES)
    lines = [f"**Shopping list for {dish}:**"]
    lines.extend(f"- {item}" for item in items)
    return "\n".join(lines)
