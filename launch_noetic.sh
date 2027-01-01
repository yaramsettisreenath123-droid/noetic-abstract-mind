#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-menu}"
PY="$(command -v python3 || command -v python)"

run_tests() {
  "$PY" -m unittest \
    tests/test_problem_reverse_engineer.py \
    tests/test_cognitive.py \
    tests/test_scenarios.py \
    tests/test_regressions.py -v
}

run_probe() {
  "$PY" -c "
from noetic import NoeticMind
m = NoeticMind(auto_seed=False, db_path=None, auto_persist=False, test_mode=True)
for q in [
    'A pump fills a tank in 6 hours and another fills it in 3 hours. Working together, how long does it take?',
    'Meeting A starts at 2:15 PM and lasts 95 minutes. When does it end?',
    'Box A weighs 12 kg. Box B weighs twice as much as Box A. Box C weighs 5 kg less than Box B. Which box is heaviest and how much does it weigh?',
    'A store sells shirts for \$20 each. It offers a 25% discount on 4 shirts, then adds 10% tax. What is the total cost?',
    'Maya had 48 stickers. She gave 1/4 to Leo, then bought 7 more. How many does she have?',
]:
    print('\nQ:', q)
    print('A:', m.converse(q))
"
}

case "$MODE" in
  --test) run_tests ;;
  --bench) "$PY" benchmarks/generalization.py ;;
  --probe) run_probe ;;
  --web) exec "$PY" -B demo.py --web --port "${PORT:-8765}" ;;
  --repl|--interactive) exec "$PY" -B demo.py --interactive ;;
  menu|*)
    echo "======================================================"
    echo "  NOETIC ABSTRACT MIND - TEST & LAUNCH SHORTCUT"
    echo "======================================================"
    echo "  1. Run verified reasoning tests (61 tests)"
    echo "  2. Run 100-probe generalization benchmark"
    echo "  3. Launch Web Dashboard (port ${PORT:-8765})"
    echo "  4. Launch Interactive REPL chat"
    echo "  5. Run quick live reasoning probe"
    echo "  0. Exit"
    echo "======================================================"
    read -rp "Choose an option [1-5, 0]: " choice
    case "$choice" in
      1) run_tests ;;
      2) "$PY" benchmarks/generalization.py ;;
      3) exec "$PY" -B demo.py --web --port "${PORT:-8765}" ;;
      4) exec "$PY" -B demo.py --interactive ;;
      5) run_probe ;;
      0) exit 0 ;;
      *) echo "Invalid choice." ; exit 1 ;;
    esac
    ;;
esac
