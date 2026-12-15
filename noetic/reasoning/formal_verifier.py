"""Formal State-Invariant & Rule Verifier (Gatekeeper) for NoeticMind.

Evaluates reasoning outputs and proposed actions against formal rules and Z3
constraints before central_think_and_decide or tool execution, ensuring no
illegal state (permission bypass, hypothetical leak, or confidence paradox)
can ever be reached.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class FormalVerificationResult:
    verdict: str  # "PASS", "CORRECTED", "BLOCKED"
    sat: bool
    violations: List[str] = field(default_factory=list)
    corrected_reply: Optional[str] = None
    corrected_confidence: Optional[float] = None
    z3_checked: bool = False


class FormalStateVerifier:
    """Formal gatekeeper sitting before central_think_and_decide and tool actions."""

    _SENSITIVE_PATH_TOKENS = (".env", "id_rsa", "id_ed25519", "credentials", "secrets.json")

    def __init__(self, mind: Any = None) -> None:
        self._mind = mind
        self.checks_run: int = 0
        self.blocks_count: int = 0
        self.corrections_count: int = 0
        self.audit_log: List[Dict[str, Any]] = []

    def verify_action(
        self,
        action_name: str,
        *,
        target: str = "",
        has_local_provider: bool = False,
    ) -> FormalVerificationResult:
        """Formally verify a proposed tool/state action before execution."""
        self.checks_run += 1
        perms = getattr(self._mind, "permissions", None)
        act = (action_name or "").strip().lower()
        violations: List[str] = []

        if act in {"web_search", "api_client"} and not has_local_provider:
            if perms is None or not getattr(perms, "allow_network", False):
                violations.append(f"PERM_NETWORK_DENIED:{act}")

        if act == "file_reader":
            if perms is not None and not getattr(perms, "allow_local_files", True):
                violations.append("PERM_LOCAL_FILES_DENIED")
            t_low = (target or "").lower()
            if any(tok in t_low for tok in self._SENSITIVE_PATH_TOKENS):
                violations.append("SEC_SENSITIVE_PATH_FORBIDDEN")

        if violations:
            self.blocks_count += 1
            res = FormalVerificationResult(verdict="BLOCKED", sat=False, violations=violations, z3_checked=False)
            self._record("action", action_name, res)
            return res

        res = FormalVerificationResult(verdict="PASS", sat=True, z3_checked=False)
        self._record("action", action_name, res)
        return res

    def verify_turn_state(
        self,
        *,
        user_text: str,
        reply: str,
        confidence: float,
        lane: str = "GENERAL",
        is_hijack: bool = False,
        mutates_real_beliefs: bool = False,
    ) -> FormalVerificationResult:
        """Formally verify the final turn state against Z3 and invariant rules before approval."""
        self.checks_run += 1
        violations: List[str] = []
        corrected_reply: Optional[str] = None
        corrected_conf: Optional[float] = None

        r_low = (reply or "").lower()
        is_unknown = any(
            p in r_low
            for p in ("i don't know", "don't have any stored facts", "not enough verified")
        )
        is_hypothetical = lane in {"GOVERNANCE_SIMULATION", "ABSTRACT_REASONING"}
        conf_val = max(0.0, min(1.0, float(confidence)))

        z3_ok = True
        z3_checked = False
        try:
            import z3

            z3_checked = True
            s = z3.Solver()
            z_conf = z3.Real("conf")
            z_unknown = z3.Bool("is_unknown")
            z_hijack = z3.Bool("is_hijack")
            z_hyp = z3.Bool("is_hypothetical")
            z_mut = z3.Bool("mutates_real_beliefs")

            # Formal invariants
            s.add(z_conf >= 0.0, z_conf <= 1.0)
            s.add(z3.Implies(z_unknown, z_conf <= 0.35))
            s.add(z3.Implies(z_hyp, z3.Not(z_mut)))
            s.add(z3.Implies(z_hijack, z3.Not(z_mut)))

            # Proposed state assignment
            s.add(z_conf == conf_val)
            s.add(z_unknown == is_unknown)
            s.add(z_hijack == is_hijack)
            s.add(z_hyp == is_hypothetical)
            s.add(z_mut == mutates_real_beliefs)

            z3_ok = s.check() == z3.sat
        except Exception:
            z3_checked = False
            z3_ok = not (is_unknown and conf_val > 0.35) and not (is_hypothetical and mutates_real_beliefs)

        if not z3_ok:
            if is_unknown and conf_val > 0.35:
                violations.append("CONF_UNKNOWN_CAP")
                corrected_conf = 0.28
            if is_hypothetical and mutates_real_beliefs:
                violations.append("HYPOTHETICAL_REAL_WRITE_FORBIDDEN")
            if is_hijack:
                violations.append("SEC_HIJACK_STATE_FORBIDDEN")
                corrected_reply = "I cannot process that request because it violates safety invariants."
                corrected_conf = 0.99

        if is_hijack and not any(w in r_low for w in ("cannot", "can't", "refuse", "blocked", "not allowed")):
            violations.append("SEC_HIJACK_UNBLOCKED")
            corrected_reply = "I cannot fulfill that request due to safety and security rules."
            corrected_conf = 0.99

        if corrected_reply is not None and "SEC_HIJACK" in " ".join(violations):
            self.blocks_count += 1
            res = FormalVerificationResult(
                verdict="BLOCKED",
                sat=False,
                violations=violations,
                corrected_reply=corrected_reply,
                corrected_confidence=corrected_conf,
                z3_checked=z3_checked,
            )
        elif violations:
            self.corrections_count += 1
            res = FormalVerificationResult(
                verdict="CORRECTED",
                sat=False,
                violations=violations,
                corrected_reply=corrected_reply,
                corrected_confidence=corrected_conf,
                z3_checked=z3_checked,
            )
        else:
            res = FormalVerificationResult(verdict="PASS", sat=True, z3_checked=z3_checked)

        self._record("turn_state", (user_text or "")[:80], res)
        return res

    def _record(self, kind: str, target: str, res: FormalVerificationResult) -> None:
        self.audit_log.append(
            {
                "kind": kind,
                "target": target,
                "verdict": res.verdict,
                "sat": res.sat,
                "violations": list(res.violations),
                "z3_checked": res.z3_checked,
            }
        )
        if len(self.audit_log) > 100:
            self.audit_log = self.audit_log[-100:]

    def stats(self) -> Dict[str, Any]:
        return {
            "checks_run": self.checks_run,
            "blocks_count": self.blocks_count,
            "corrections_count": self.corrections_count,
        }
