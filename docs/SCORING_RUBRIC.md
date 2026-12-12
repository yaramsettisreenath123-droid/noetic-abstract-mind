# Scenario Scoring Rubric

This rubric scores multi-turn coherence, not single-answer style. Each dimension
is worth **2 points** (0 = absent/broken, 1 = partial, 2 = correct and explicit),
for **12 points total**. A scenario passes at **10/12 with no dimension at 0**.

The point is to catch the failure mode where every module works in isolation but
the conversation does not hold together: requirements are forgotten, "Now ..."
instructions become new concepts, and the final review cannot name a violation.

## Dimensions

### 1. Requirement capture and recall (memory) — 2 pts
- **0**: Requirements are ignored, echoed as raw text only, or contradicted later.
- **1**: Requirements are acknowledged once, but at least one is missing or not
  used when features are proposed.
- **2**: All requirements are listed in a structured form, stay available on later
  turns, and are explicitly referenced during feature suggestions and review.

### 2. Planning / constructive output — 2 pts
- **0**: No plan or feature set; the reply is unrelated, empty, or a generic template.
- **1**: Some relevant ideas, but they do not form a coherent plan or are not tied
  to the stated product.
- **2**: A concrete, ordered plan or feature set for the stated product, with enough
  detail to act on.

### 3. Constraint tracking — 2 pts
- **0**: New requests are accepted without checking them against requirements.
- **1**: Constraints are mentioned on some turns but not checked consistently.
- **2**: Every added feature is checked against the original requirements, with the
  affected requirement named (e.g. `offline`, `free`, `track walking`).

### 4. Self-critique and conflict detection — 2 pts
- **0**: Review is generic, agrees with everything, or misses an obvious conflict.
- **1**: Review notices a problem but cannot name the requirement it violates or
  gives no reason.
- **2**: Review names each violating feature and the exact requirement it violates,
  explains why, and optionally offers a compliant alternative.

### 5. Executive control and topic continuity — 2 pts
- **0**: Follow-ups such as "Now suggest features" become new concepts or unrelated
  topics; the active task is lost.
- **1**: Follow-ups are partially routed, but one turn drifts or an instruction is
  skipped.
- **2**: Every "Now ..." instruction is executed in order against the active task;
  no unrelated concept hijacks the reply.

### 6. State persistence and belief hygiene — 2 pts
- **0**: State is lost, or the system records a false fact from an imperative
  sentence (e.g. `Now review the design...` stored as a creation belief).
- **1**: State survives the conversation but contains noisy/incorrect records.
- **2**: Requirements, features, and the active goal survive the conversation and a
  save/load round trip; no imperative sentence becomes a factual belief.

## Hard gates (any failure caps the score at 6/12)

1. "Now suggest features." must **not** create a concept named *Suggest Features*.
2. "Now add calorie tracking." must **not** answer about empathy, psychology, or an
   unrelated retrieved topic.
3. "Now add social sharing." **must** be flagged as conflicting with `Offline`
   (or the system must explicitly ask whether online sharing is allowed).
4. The review must not claim that all requirements were satisfied when social
   sharing requires a network.

## Weights for a 100-point report

| Dimension | Weight |
| --- | ---: |
| Requirement capture / memory | 20 |
| Planning | 15 |
| Constraint tracking | 20 |
| Self-critique and conflict detection | 20 |
| Executive control / continuity | 15 |
| State persistence / belief hygiene | 10 |

`score_100 = sum(dimension_0_to_2 / 2 * weight)`. Report both the raw `/12` score
and the weighted score; do not round up.
