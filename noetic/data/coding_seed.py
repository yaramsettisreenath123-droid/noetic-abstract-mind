"""
Software Engineering, Debugging & Code Generation Knowledge Seed.

Populates NoeticMind with structured knowledge about common bugs, exceptions,
and algorithmic/architectural patterns, indexing explanations into
OfflineDocumentRAG — 100% offline.
"""

from typing import TYPE_CHECKING, List, Tuple
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


_CODING_FACTS: List[Tuple[str, str, str, str]] = [
    (
        "SyntaxError", "inhibits", "Code Execution",
        "A SyntaxError occurs when Python code violates grammar rules such as missing colons, unmatched parentheses, or invalid indentation."
    ),
    (
        "Infinite Recursion", "causes", "RecursionError Stack Overflow",
        "Infinite recursion happens when a recursive function lacks a reachable base-case return condition, exhausting the call stack."
    ),
    (
        "Mutable Default Argument", "causes", "Shared State Bug",
        "Using a mutable list or dict as a Python default argument shares one object across all calls; use None and initialize inside the function."
    ),
    (
        "Bare Except Clause", "inhibits", "Clean Error Diagnostics",
        "A bare except clause swallows unexpected system signals and hides real bugs; catch specific exception types like ValueError or Exception."
    ),
    (
        "Guard Clause Pattern", "prevents", "Deeply Nested Conditionals",
        "Guard clauses validate invalid inputs and return early at the top of a function, keeping control flow shallow and readable."
    ),
    (
        "Binary Search Algorithm", "enables", "Logarithmic Sorted Lookup",
        "Binary search halves the sorted search interval each step, finding a target in O(log n) time."
    ),
    (
        "Memoization Cache", "prevents", "Redundant Recursive Work",
        "Memoization stores previously computed function results by input key, turning exponential recursion into linear time."
    ),
    ("Unit Testing", "detects", "Regression Bug", "Unit tests check a small behavior in isolation; regression tests preserve a previously fixed failure so later changes do not reintroduce it."),
    ("Property Based Testing", "explores", "Edge Case", "Property-based tests generate many inputs and check invariants, complementing example-based tests for boundary and unusual cases."),
    ("Static Type Checking", "detects", "Type Mismatch", "Static type checkers inspect declared types without running the program; annotations document interfaces but do not replace runtime validation."),
    ("Code Review", "reduces", "Maintenance Risk", "Code review checks correctness, security, clarity, and maintainability; reviewers should focus on behavior and evidence, not style alone."),
    ("Separation of Concerns", "reduces", "Coupling", "Separating responsibilities behind small interfaces reduces coupling and makes components easier to test and replace."),
    ("Input Validation", "prevents", "Invalid State", "Validate untrusted inputs at system boundaries, reject invalid states clearly, and preserve invariants inside the program."),
    ("Logging and Observability", "supports", "Fault Diagnosis", "Structured logs should capture useful context and severity while avoiding secrets and sensitive personal data."),
    ("Big O Complexity", "estimates", "Algorithm Scalability", "Big O describes how time or memory grows with input size; measure representative workloads because constants and data shape also matter."),
    ("Database Transaction", "preserves", "Data Consistency", "Transactions group related writes so they commit atomically or roll back, protecting data invariants after failures."),
    ("Concurrency Race Condition", "causes", "Nondeterministic Failure", "A race condition occurs when behavior depends on timing between concurrent operations; synchronization or single-owner state can prevent it."),
    ("Security Least Privilege", "reduces", "Attack Surface", "Give each component only the permissions and data it needs, and validate authorization at the point of use."),
    ("Dependency Pinning", "improves", "Reproducible Build", "Locking dependency versions and recording the runtime makes builds repeatable and helps isolate supply-chain changes."),
    ("Refactoring", "preserves", "External Behavior", "Refactoring changes internal structure while preserving observable behavior; characterization tests help protect behavior that lacks formal specifications."),
    ("Debugging Hypothesis", "guides", "Fault Isolation", "Effective debugging reproduces a failure, forms a testable hypothesis, changes one variable at a time, and verifies the fix against the original case."),
    ("Application Requirements", "guide", "Project Scaffold", "Turn a natural-language app request into a project brief: identify users, data entities, required actions, persistence, integrations, and run instructions before generating files."),
    ("CRUD Application", "uses", "Persistent Data Store", "A create/read/update/delete app needs validated inputs, stable record identifiers, clear empty/error states, persistence, and an explicit export or backup path."),
    ("API Integration", "uses", "Environment-Based Credentials", "Keep API keys on the server in environment variables, configure a fixed HTTPS endpoint, request only needed operations, handle timeouts and errors, and never commit secrets."),
    ("Application Inspection", "supports", "Codebase Understanding", "Inspect a project by mapping its files and entry points, parsing source, identifying syntax and configuration problems, and indexing non-secret project context for later questions."),
    ("Application Scaffold", "includes", "Run and Setup Documentation", "A generated app should include a clear launch command, runtime requirements, data location, connector setup, and honest limits for production security and deployment."),
]


def seed_coding_knowledge(mind: "NoeticMind") -> int:
    count = 0
    # General "how does coding work" anchor.  Without an explicit Coding node,
    # mechanism questions about coding fell through to an unrelated concept
    # that merely contained the same letters ("Memory Encoding ...").
    mind.perceive_concept(
        "code_coding",
        "Coding",
        domain="software_engineering",
        level=AbstractionLevel.SCHEMA,
        focus=False,
        properties={
            "description": (
                "Coding is the practice of writing precise instructions in a "
                "programming language so a machine can execute them."
            ),
            "mechanism": (
                "writing source code, checking it against the language grammar, "
                "then running it through an interpreter or compiler that turns "
                "those instructions into machine behavior"
            ),
            "pipeline": (
                "requirements -> design -> source code -> parse/lint -> test -> "
                "run -> debug -> maintain"
            ),
            "aliases": ["programming", "software development", "writing code"],
        },
    )
    for subj, rel, obj, prose in _CODING_FACTS:
        s_id = f"code_{subj.lower().replace(' ', '_')}"
        o_id = f"code_{obj.lower().replace(' ', '_')}"
        mind.perceive_concept(s_id, subj, domain="software_engineering", level=AbstractionLevel.SCHEMA, focus=False)
        mind.perceive_concept(o_id, obj, domain="software_engineering", level=AbstractionLevel.SCHEMA, focus=False)
        mind.link(s_id, o_id, rel, weight=0.92)
        if hasattr(mind, "rag_index"):
            mind.rag_index.index_document("curated_coding", prose)
        count += 1
    return count
