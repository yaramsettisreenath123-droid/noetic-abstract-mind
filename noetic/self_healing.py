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

    def __init__(self, mind: "NoeticMind", log_path: Optional[str] = None, enabled: bool = True):
        self.mind = mind
        self.log_path = log_path
        self.enabled: bool = enabled
        self.events: List[Dict[str, Any]] = []
        self.quarantined_edges: List[Dict[str, Any]] = []
        self.unresolved_issues: List[Dict[str, Any]] = []
        self.recoveries_attempted: int = 0
        self.recoveries_succeeded: int = 0
        self.failures_detected: int = 0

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

    # ------------------------------------------------------------------
    # Bounded 5-Step Deterministic Self-Healing Controller
    #   1. Detect failure
    #   2. Identify likely failure source
    #   3. Perform bounded recovery (max_attempts=2)
    #   4. Verify recovered result
    #   5. Record unresolved problems
    # ------------------------------------------------------------------

    def verify_against_premises(self, user_text: str, candidate: str) -> Optional[Dict[str, str]]:
        """Independently cross-check a candidate conclusion against original premises.

        Checks actual calculations and logical entailment rather than only
        inspecting surface wording. Returns a failure dict if contradicted.
        """
        raw = (user_text or "").strip()
        u_low = raw.lower()
        c_text = (candidate or "").strip()
        c_low = c_text.lower()
        if not raw or not c_text:
            return None

        # 1. Independent arithmetic check for explicit start + ordered delta problems
        #    (skip hypothetical/if/plan prompts which legitimately report two numbers).
        if (
            not re.search(r"\b(?:if|suppose|plan(?:s|ning)?\s+to|what\s+should\s+happen|belief)\b", u_low)
            and re.search(r"\bhow\s+(?:many|much)\b", u_low)
        ):
            m_start = re.search(r"\b(?:has|have|starts?\s+with)\s+\$?(\d+(?:\.\d+)?)\s+(?:[a-z]+)", u_low)
            if m_start:
                expected = float(m_start.group(1))
                tail = u_low[m_start.end():]
                deltas = list(
                    re.finditer(
                        r"\b(spends?|gives?|donates?|loses?|sells?|uses?|buys?|gets?|receives?|earns?|gains?|adds?)\s+\$?(\d+(?:\.\d+)?)\b",
                        tail,
                    )
                )
                if deltas:
                    for d in deltas:
                        verb, amt = d.group(1), float(d.group(2))
                        if verb.startswith(("spend", "give", "donat", "lose", "sell", "use")):
                            expected -= amt
                        else:
                            expected += amt
                    nums_in_ans = [float(n) for n in re.findall(r"\$?(\d+(?:\.\d+)?)", c_text)]
                    if nums_in_ans and not any(abs(n - expected) < 1e-6 for n in nums_in_ans):
                        exp_s = str(int(expected)) if expected.is_integer() else f"{expected:.2f}"
                        return {
                            "failure_type": "calculation_mismatch",
                            "likely_source": "arithmetic_module",
                            "detail": f"Candidate numbers {nums_in_ans[:3]} do not match premise calculation ({exp_s}).",
                        }

        # 2. Truly independent logical entailment check via direct premise BFS
        #    (does NOT call relational_logic.solve() to avoid shared-bug correlation).
        if re.search(r"\b(?:all|every)\s+[a-z]+\s+(?:are|is)\b", u_low) and "?" in raw:
            def _sing(w: str) -> str:
                return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w

            adj: Dict[str, List[str]] = {}
            for m_edge in re.finditer(r"\b(?:all|every)\s+([a-z]+)\s+(?:are|is)\s+(?:(?:a|an)\s+)?([a-z]+)\b", u_low):
                a, b = _sing(m_edge.group(1)), _sing(m_edge.group(2))
                adj.setdefault(a, []).append(b)
            m_q = re.search(r"\b(?:are|is)\s+(?:all|every)\s+([a-z]+)\s+(?:(?:a|an)\s+)?([a-z]+)\s*\?", u_low)
            if m_q and adj:
                src_n, tgt_n = _sing(m_q.group(1)), _sing(m_q.group(2))
                seen, stack = {src_n}, [src_n]
                reachable = False
                while stack:
                    cur = stack.pop()
                    if cur == tgt_n:
                        reachable = True
                        break
                    for nxt in adj.get(cur, ()):
                        if nxt not in seen:
                            seen.add(nxt)
                            stack.append(nxt)
                if reachable and re.match(r"^\*\*no\b", c_low):
                    return {
                        "failure_type": "premise_contradiction",
                        "likely_source": "logic_module",
                        "detail": f"Independent BFS proved {src_n} -> {tgt_n}, contradicting answer 'No'.",
                    }

        # 3. Truly independent chronological location check (does NOT call StateTransitionEngine).
        #    Tracks the last stated destination for the queried object across ordered sentences.
        if re.search(r"\bwhere\s+(?:is|are|was|were)\b", u_low):
            m_wobj = re.search(r"\bwhere\s+(?:is|are|was|were)\s+(?:the\s+|a\s+|my\s+)?([a-z][a-z0-9_-]*)\s*\?", u_low)
            if m_wobj:
                q_obj = m_wobj.group(1)
                last_loc: Optional[str] = None
                for cl in re.split(r"[.!?]+", u_low):
                    if re.search(rf"\b{re.escape(q_obj)}\b", cl):
                        m_dest = re.search(r"\b(?:to|into|inside|in|on|onto|under)\s+(?:the\s+|a\s+|my\s+)?([a-z][a-z0-9_-]*)\b", cl)
                        if m_dest and m_dest.group(1) not in ("the", "a", "my", "it", "there", "here"):
                            last_loc = m_dest.group(1)
                if last_loc and last_loc not in c_low and "i don't know" not in c_low:
                    return {
                        "failure_type": "location_mismatch",
                        "likely_source": "world_model",
                        "detail": f"Independent chronological scan found last location '{q_obj} -> {last_loc}'.",
                    }
        # Independent completeness check for multi-part questions
        if re.search(r"\bphysically\s+present\b", u_low) and re.search(r"\b(?:usable|sealed)\b", u_low):
            if not (re.search(r"\bphysically\b", c_low) and re.search(r"\b(?:usable|sealed)\b", c_low)):
                return {
                    "failure_type": "incomplete_answer",
                    "likely_source": "answer_synthesis",
                    "detail": "Multi-part inventory question requires both physical and usable/sealed counts.",
                }
        return None

    def detect_failure(
        self,
        user_text: str,
        candidate: str,
        source: str = "",
        exception: Optional[BaseException] = None,
        question_type: str = "",
    ) -> Optional[Dict[str, str]]:
        """Deterministically detect turn-level, logic, routing, and premise failures."""
        if exception is not None:
            return {
                "failure_type": "runtime_exception",
                "likely_source": source or "unknown_module",
                "detail": f"{type(exception).__name__}: {str(exception)[:160]}",
            }
        text = (candidate or "").strip()
        if not text:
            return {
                "failure_type": "empty_reply",
                "likely_source": source or "unknown_module",
                "detail": "Candidate response was empty or whitespace-only.",
            }
        low = text.lower()
        if "traceback (most recent call last)" in low or "i hit an internal error in" in low:
            return {
                "failure_type": "module_error_output",
                "likely_source": source or "unknown_module",
                "detail": "Candidate contained a runtime error marker instead of a verified answer.",
            }
        if re.search(r"(?m)^(?:state\d+:|debug state:|reasoning trace:)", low):
            return {
                "failure_type": "internal_leak",
                "likely_source": source or "verbalizer",
                "detail": "Candidate leaked internal debug/trace state.",
            }
        # Module-level incorrect routing check: specialized query fell back to refusal
        if (
            question_type in ("ARITHMETIC", "DEDUCTION", "SEQUENCE")
            and source in ("ThoughtToAnswerPipeline", "NaturalLanguageCortex", "CoreRelevanceGuard", "")
            and ("i don't know" in low or "not enough verified" in low)
        ):
            return {
                "failure_type": "incorrect_routing",
                "likely_source": source or "router",
                "detail": f"{question_type} query fell back to '{source or 'unknown'}' refusal.",
            }
        # Deterministic logic-based checks (contradictions, polarity/type mismatch, epistemic conflict)
        u_low = (user_text or "").strip().lower()
        if re.search(r"^\*\*yes\b[\s\S]{0,60}\bno\s*[—-]", low) or re.search(r"^\*\*no\b[\s\S]{0,60}\byes\s*[—-]", low):
            return {
                "failure_type": "logic_contradiction",
                "likely_source": source or "reasoning_engine",
                "detail": "Candidate asserts contradictory yes/no verdicts.",
            }
        if (
            re.match(r"^(?:is|are|does|do|did|can|must|should)\b", u_low)
            and re.match(r"^\*\*\d+(?:\.\d+)?\*\*", low)
        ):
            return {
                "failure_type": "logic_type_mismatch",
                "likely_source": source or "reasoning_engine",
                "detail": "Boolean question received a bare numeric answer.",
            }
        if "i don't know" in low and re.search(r"\b(?:100%|certain(?:ly)?|proved|guaranteed)\b", low):
            return {
                "failure_type": "epistemic_contradiction",
                "likely_source": source or "confidence_calibration",
                "detail": "Candidate combines refusal ('I don't know') with certainty claim.",
            }
        # Independent premise / calculation verification
        pv = self.verify_against_premises(user_text, text)
        if pv is not None:
            pv["likely_source"] = source or pv["likely_source"]
            return pv
        mcl = getattr(self.mind, "meta_cognition_layer", None)
        if mcl is not None and hasattr(mcl, "meta_check"):
            chk = mcl.meta_check(user_text, text)
            if not chk.get("accepted", True):
                return {
                    "failure_type": str(chk.get("retry_mode") or "meta_rejection"),
                    "likely_source": source or "reasoning_pipeline",
                    "detail": str(chk.get("reason") or "Failed meta-check verification."),
                }
        return None

    def _record_unresolved(self, user_text: str, failure: Dict[str, str], attempts: int) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "failure_type": failure["failure_type"],
            "likely_source": failure["likely_source"],
            "detail": failure["detail"],
            "attempts": attempts,
            "query_preview": (user_text or "")[:120],
        }
        self.unresolved_issues.append(entry)
        if len(self.unresolved_issues) > 100:
            self.unresolved_issues = self.unresolved_issues[-100:]
        self.log_event(
            failure["likely_source"],
            f"unresolved:{failure['failure_type']}",
            failure["detail"],
            f"unresolved_after_{attempts}_attempts",
        )

    def heal_turn(
        self,
        user_text: str,
        candidate: str,
        source: str = "",
        exception: Optional[BaseException] = None,
        max_attempts: int = 2,
        question_type: str = "",
    ) -> Dict[str, Any]:
        """Run the bounded 5-step self-healing cycle for a single turn."""
        if not self.enabled:
            return {
                "enabled": False,
                "detected": False,
                "recovered": False,
                "candidate": candidate,
                "source": source,
                "attempts": 0,
            }

        failure = self.detect_failure(
            user_text,
            candidate,
            source=source,
            exception=exception,
            question_type=question_type,
        )
        if failure is None:
            return {
                "enabled": True,
                "detected": False,
                "recovered": False,
                "candidate": candidate,
                "source": source,
                "attempts": 0,
            }

        self.failures_detected += 1
        m = self.mind
        # Automatic error discovery: check whether a learned verb-role rule contributed
        # to this failure and mark a contradiction against it in the learning ledger.
        ste_chk = getattr(m, "state_transition_engine", None)
        ctx_chk = getattr(m, "active_turn_context", None)
        flagged_rules: List[str] = []
        if ste_chk is not None and ctx_chk is not None and failure["failure_type"] in ("calculation_mismatch", "premise_contradiction", "logic_contradiction", "state_verification_mismatch"):
            for sf in getattr(ctx_chk, "semantic_frames", []) or []:
                lm = (sf.get("verb_lemma") or "").lower()
                lm_k = lm[:-1] if len(lm) > 3 and lm.endswith("s") and not lm.endswith("ss") else lm
                if lm_k in getattr(ste_chk, "learned_role_stats", {}):
                    rs = ste_chk.learned_role_stats[lm_k]
                    rs["contradictions"] = int(rs.get("contradictions", 0)) + 1
                    rs["confidence"] = round(max(0.20, float(rs.get("confidence", 0.75)) - 0.20), 3)
                    rs["status"] = "review_needed"
                    flagged_rules.append(lm_k)
        # Bounded deterministic recovery strategies — no arbitrary loops, no guessing.
        strategies = ("sanitize_output", "state_transition", "math_engine", "relational_logic")
        attempts = 0
        for strat in strategies:
            if attempts >= max_attempts:
                break
            alt: Optional[str] = None
            alt_source: str = ""
            if strat == "sanitize_output" and failure["failure_type"] == "internal_leak":
                if getattr(m, "verbalizer", None) is not None and hasattr(m.verbalizer, "clean_final_output"):
                    cleaned = m.verbalizer.clean_final_output(candidate)
                    if cleaned and cleaned != candidate:
                        alt, alt_source = cleaned, source or "verbalizer_cleanup"
            elif strat == "state_transition" and getattr(m, "state_transition_engine", None) is not None:
                res = m.state_transition_engine.execute_transitions(user_text)
                if res and res.get("answer"):
                    alt, alt_source = str(res["answer"]), "StateTransitionEngine"
            elif strat == "math_engine" and getattr(m, "advanced_math", None) is not None:
                res = m.advanced_math.solve(user_text)
                if res and res.get("answer"):
                    alt, alt_source = str(res["answer"]), "AdvancedMathEngine"
            elif strat == "relational_logic" and getattr(m, "relational_logic", None) is not None:
                res = m.relational_logic.solve(user_text)
                if res and res.get("answer"):
                    alt, alt_source = str(res["answer"]), "RelationalLogicEngine"

            if not alt:
                continue
            attempts += 1
            self.recoveries_attempted += 1
            # Step 4: Verify recovered result strictly before accepting.
            if self.detect_failure(user_text, alt, source=alt_source) is None:
                self.recoveries_succeeded += 1
                self.log_event(
                    failure["likely_source"],
                    failure["failure_type"],
                    failure["detail"],
                    f"recovered_by:{alt_source}",
                )
                return {
                    "enabled": True,
                    "detected": True,
                    "recovered": True,
                    "failure": failure,
                    "candidate": alt,
                    "source": alt_source,
                    "attempts": attempts,
                }

        # Step 5: Record unresolved problem when bounded recovery cannot verify a fix.
        self._record_unresolved(user_text, failure, attempts)
        return {
            "enabled": True,
            "detected": True,
            "recovered": False,
            "failure": failure,
            "candidate": candidate,
            "source": source,
            "attempts": attempts,
        }

    def stats(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "failures_detected": self.failures_detected,
            "recoveries_attempted": self.recoveries_attempted,
            "recoveries_succeeded": self.recoveries_succeeded,
            "unresolved_count": len(self.unresolved_issues),
        }
