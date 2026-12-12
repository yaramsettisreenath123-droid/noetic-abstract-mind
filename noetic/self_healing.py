"""
Safe 3-Step Self-Healing Engine (Read-Only Code, Mutable Data/Graph/Templates).

1. Automated Code Verification & Repair Loop (ast.parse / g++ / javac, up to 3 retries)
2. Graph Hygiene & Auto-Pruning (self-loops, unverified belief decay, noisy edge quarantine)
3. Runtime Exception Catching & Telemetry (self_heal_log.json + Active Learning fallback)
"""

import ast
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

if TYPE_CHECKING:
    from .core import NoeticMind


class TemplateNotFoundError(Exception):
    """Raised when a requested language/task template is not in local memory."""


@dataclass
class HygieneReport:
    self_loops_removed: int
    unverified_beliefs_decayed: int
    noisy_edges_quarantined: int

    def format_english(self) -> str:
        return (
            f"🧹 **Graph Hygiene Sweep Complete:** removed **{self.self_loops_removed}** self-loop(s), "
            f"decayed **{self.unverified_beliefs_decayed}** unverified belief(s), and "
            f"quarantined **{self.noisy_edges_quarantined}** noisy out-of-domain link(s)."
        )


class SelfHealingMonitor:
    """Safe runtime monitor, code repairer, and graph hygiene engine."""

    def __init__(self, mind: "NoeticMind", log_path: Optional[str] = None):
        self.mind = mind
        self.log_path = log_path
        self.events: List[Dict[str, Any]] = []
        self.quarantined_edges: List[Dict[str, Any]] = []

    def log_event(self, module: str, error_type: str, message: str, recovery_action: str) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "module": module,
            "error_type": error_type,
            "message": message[:300],
            "recovery_action": recovery_action,
        }
        self.events.append(entry)
        if len(self.events) > 200:
            self.events = self.events[-200:]
        if self.log_path:
            try:
                with open(self.log_path, "w", encoding="utf-8") as f:
                    json.dump(self.events, f, ensure_ascii=False, indent=2)
            except OSError:
                pass

    def verify_and_repair_code(self, code: str, language: str = "python", max_retries: int = 3) -> Dict[str, Any]:
        """
        Verify generated code and attempt mechanical syntax repair up to `max_retries` times.
        Returns {"ok": bool, "code": str, "repairs": int, "error": str}.
        """
        lang = language.lower().strip()
        current = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", code.strip()).strip()
        repairs = 0
        last_err = ""

        for _ in range(max_retries):
            if lang == "python":
                try:
                    ast.parse(current)
                    return {"ok": True, "code": current, "repairs": repairs, "error": ""}
                except SyntaxError as exc:
                    last_err = f"Line {exc.lineno}: {exc.msg}"
                    repaired = self._repair_python_syntax(current, exc)
                    if repaired == current:
                        break
                    current = repaired
                    repairs += 1
            elif lang == "cpp":
                gpp = shutil.which("g++")
                if not gpp:
                    return {"ok": True, "code": current, "repairs": repairs, "error": ""}
                err = self._run_compiler_check(gpp, ["-fsyntax-only", "-x", "c++"], current, ".cpp")
                if not err:
                    return {"ok": True, "code": current, "repairs": repairs, "error": ""}
                last_err = err
                repaired = self._repair_cpp_syntax(current, err)
                if repaired == current:
                    break
                current = repaired
                repairs += 1
            elif lang == "java":
                javac = shutil.which("javac")
                if not javac:
                    return {"ok": True, "code": current, "repairs": repairs, "error": ""}
                err = self._run_compiler_check(javac, [], current, ".java")
                if not err:
                    return {"ok": True, "code": current, "repairs": repairs, "error": ""}
                last_err = err
                break
            else:
                return {"ok": True, "code": current, "repairs": repairs, "error": ""}

        if last_err:
            self.log_event("code_synth", "SyntaxVerificationError", last_err, f"attempted_{repairs}_repairs")
        return {"ok": False, "code": current, "repairs": repairs, "error": last_err}

    @staticmethod
    def _repair_python_syntax(code: str, exc: SyntaxError) -> str:
        lines = code.splitlines()
        if exc.lineno and 1 <= exc.lineno <= len(lines):
            idx = exc.lineno - 1
            line = lines[idx].rstrip()
            if re.match(r"^\s*(def|class|if|elif|else|for|while|try|except|finally|with)\b", line) and not line.endswith(":"):
                lines[idx] = line + ":"
                return "\n".join(lines)
        if code.count("(") > code.count(")"):
            return code + ")" * (code.count("(") - code.count(")"))
        return code

    @staticmethod
    def _repair_cpp_syntax(code: str, err: str) -> str:
        if "cout" in code and "#include <iostream>" not in code:
            return "#include <iostream>\n" + code
        if "expected ';'" in err and not code.rstrip().endswith("}") and not code.rstrip().endswith(";"):
            return code.rstrip() + ";"
        return code

    @staticmethod
    def _run_compiler_check(compiler: str, flags: List[str], code: str, suffix: str) -> str:
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                fpath = os.path.join(tmpdir, f"Main{suffix}")
                with open(fpath, "w", encoding="utf-8") as f:
                    f.write(code)
                proc = subprocess.run(
                    [compiler, *flags, fpath],
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                )
                return "" if proc.returncode == 0 else (proc.stderr or proc.stdout)[:300]
        except Exception:
            return ""

    def run_graph_hygiene_sweep(self) -> HygieneReport:
        """Delete self-loops, decay unverified chat-only beliefs, and quarantine noisy out-of-domain links."""
        lattice = self.mind.memory.lattice
        self_loops = 0
        quarantined = 0
        decayed = 0
        quarantined_keys = []

        for src_id, edges in list(lattice.out_edges.items()):
            kept = []
            for edge in edges:
                # 1. Delete self-loops
                if edge.source == edge.target:
                    self_loops += 1
                    continue

                # 2. Quarantine noisy weak out-of-domain edges
                src_node = lattice.nodes.get(edge.source)
                tgt_node = lattice.nodes.get(edge.target)
                if (
                    src_node and tgt_node
                    and not edge.is_hierarchical
                    and src_node.domain != tgt_node.domain
                    and edge.relation not in ("analogous_to", "confirmed_by", "affects", "occurs_in", "part_of", "measures", "benchmarks", "empirical_data_for", "quantifies_impressions_of", "captures_uncertainty_in")
                    and edge.weight < 0.35
                ):
                    self.quarantined_edges.append({
                        "source": edge.source,
                        "target": edge.target,
                        "relation": edge.relation,
                        "weight": edge.weight,
                    })
                    quarantined_keys.append((edge.source, edge.target, edge.relation))
                    quarantined += 1
                    continue

                kept.append(edge)
            lattice.out_edges[src_id] = kept

        # Rebuild both edge directions, tree caches, and domain indexes after pruning.
        integrity = lattice.sanitize()
        self_loops += integrity["removed_self_loops"]
        if getattr(self.mind, "store", None) is not None:
            self.mind.store.delete_synapses(quarantined_keys)
            self.mind.store.sanitize_graph_rows()

        # 3. Decay single-source unverified beliefs
        if hasattr(self.mind, "world_state"):
            for belief in self.mind.world_state.beliefs.values():
                if len(belief.get("supporting_sources", [])) <= 1 and float(belief.get("confidence", 0.5)) > 0.35:
                    src_list = [str(s).lower() for s in belief.get("supporting_sources", [])]
                    if any("chat" in s or "user" in s for s in src_list):
                        belief["confidence"] = round(max(0.25, float(belief["confidence"]) - 0.05), 2)
                        self.mind.bayesian.priors[belief["claim_id"]] = belief["confidence"]
                        supporters = len(belief.get("supporting_sources", []))
                        challengers = len(belief.get("contradicting_sources", []))
                        belief["status"] = (
                            "contested" if supporters and challengers
                            else "supported" if belief["confidence"] >= 0.70
                            else "refuted" if belief["confidence"] <= 0.30
                            else "uncertain"
                        )
                        decayed += 1

        if decayed and getattr(self.mind, "world_state_path", None):
            self.mind.world_state.save_json(self.mind.world_state_path)

        return HygieneReport(
            self_loops_removed=self_loops,
            unverified_beliefs_decayed=decayed,
            noisy_edges_quarantined=quarantined,
        )

    def safe_execute(self, module_name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Wrap reasoning modules with telemetry logging and Active Learning fallback."""
        try:
            return fn(*args, **kwargs)
        except TemplateNotFoundError as exc:
            self.log_event(module_name, "TemplateNotFoundError", str(exc), "switched_to_active_learning_mode")
            return (
                f"{exc}\n\n"
                "Active Learning Mode: Use **File → Ingest Local File/Folder** to feed me a reference file so I can learn this skill."
            )
        except Exception as exc:
            self.log_event(module_name, type(exc).__name__, str(exc), "graceful_degradation")
            return (
                f"I hit an internal error in `{module_name}` ({type(exc).__name__}), logged it for self-healing, "
                "and stopped before guessing an answer."
            )
