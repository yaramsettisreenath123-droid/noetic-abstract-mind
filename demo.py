"""
Noetic Abstract Mind - Interactive Demonstration & Natural-Language REPL.

Showcases:
1. Rich multi-domain seeded brain (7 domains, 5 universal archetypes, episodes)
2. Brain-like associative storage, Hebbian wiring & spreading activation recall
3. Non-linear abstract thinking: Gist extraction, Cross-domain analogies & Conceptual Blending
4. Tribrid reasoning core: Abductive, Inductive & Deductive hypothesis synthesis
5. Real-time Metacognition: AI observing what changes are happening inside itself
6. Human Language Understanding & Responding (natural conversation + live teaching)

Run:
    python demo.py                 # Full showcase
    python demo.py --interactive   # Talk to NoeticMind in plain English or commands
"""

import argparse
import json
import os
from noetic import NoeticMind, AbstractionLevel


def banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def build_seeded_mind() -> NoeticMind:
    db_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "noetic_memory.db")
    mind = NoeticMind(
        name="Noetic-Core-v1",
        working_memory_capacity=12,
        auto_seed=True,
        db_path=db_file,
        auto_persist=True,
    )
    mind.configure_project_worker(
        os.path.dirname(os.path.abspath(__file__)),
        allow_edits=True,
        allow_test_execution=True,
    )
    return mind


def run_showcase() -> None:
    banner("INITIALIZING NOETIC ABSTRACT MIND (Preloaded Multi-Domain Core)")
    mind = build_seeded_mind()
    snap = mind.introspect()
    print(f"Mind '{snap['mind_name']}' online | Concepts: {snap['total_concepts']} | Synapses: {snap['total_synapses']} | Episodes: {snap['total_episodes']}")
    print(f"Domains loaded: {sorted(mind.memory.lattice.domains.keys())}")
    print(f"Working Memory Focus: {snap['working_memory']}")

    # -------------------------------------------------------------------------
    banner("1. NON-LINEAR ABSTRACT THINKING CYCLE: 'cyber_cascade_halt'")
    thought = mind.think_abstractly(
        focal_cue_id="cyber_cascade_halt",
        context_instances=["bio_immune_system", "cyber_zero_trust"],
    )

    print("\n[A] Associative Spreading Resonance (Brain-like Retrieval):")
    for hit in thought["1_associative_resonance"][:6]:
        print(f"  - {hit['label']} ({hit['domain']}) | resonance={hit['resonance_score']}")

    print("\n[B] Abstract Gist Extraction (Climbing Concept Tree):")
    gist = thought["2_abstract_gist"]
    print(f"  Archetype: {gist['structural_archetype']}")
    print(f"  Principle: {gist['transferable_principle']}")

    print("\n[C] Tribrid Reasoning Core (Abduction -> Induction -> Deduction):")
    tribrid = thought["4_tribrid_reasoning"]
    print("  Abduced Hypotheses:")
    for h in tribrid["abduced_hypotheses"]:
        print(f"    * [{h['status'].upper()} conf={h['confidence']}] {h['candidate_cause']} -> {h['target_observation']}")
        print(f"      Explanation: {h['explanation']}")
    if tribrid["induced_schema"]:
        print("  Induced Schema:")
        print(f"    * {tribrid['induced_schema']['generalized_statement']}")

    # -------------------------------------------------------------------------
    banner("2. CROSS-DOMAIN STRUCTURAL ANALOGY & CONCEPTUAL BLENDING")
    thought_immune = mind.think_abstractly("bio_immune_system")
    print("Analogies discovered for 'Human Immune System':")
    for a in thought_immune["3_cross_domain_analogies"][:2]:
        print(f"  - {a['source']} <==> {a['target']} (score={a['structural_score']})")
        print(f"    Alignments: {a['role_alignments']}")

    blend = thought_immune["5_emergent_conceptual_blend"]
    if blend:
        print("\nEmergent Conceptual Blend (Counterfactual Synthesis):")
        print(f"  Name: {blend['name']}")
        print(f"  Generic Space: {blend['generic_space']}")
        print(f"  Insight: {blend['counterfactual_insight']}")

    # -------------------------------------------------------------------------
    banner("3. HUMAN LANGUAGE UNDERSTANDING, TEACHING & INTROSPECTION")
    prompts = [
        "hi",
        "how is a river like blood circulation?",
        "why do market bubbles crash?",
        "what if we combine forest mycelium and distributed internet routing?",
        "remember that lack of sleep causes cognitive dissonance",
        "what is happening inside your mind right now?",
    ]
    for q in prompts:
        print(f"\nUser > {q}")
        print(f"NoeticMind > {mind.converse(q)}")


def run_repl() -> None:
    mind = build_seeded_mind()
    snap = mind.introspect()
    banner("NOETIC ABSTRACT MIND - CONVERSATIONAL & COGNITIVE REPL")
    print(f"Loaded {snap['total_concepts']} concepts & {snap['total_synapses']} synapses across {len(mind.memory.lattice.domains)} domains.")
    print("Talk in plain English (e.g. 'hi', 'how is an immune system like cybersecurity?',")
    print("'why do network freezes happen?', 'remember that X causes Y', 'what changed inside you?')")
    print("\nPower commands:")
    print("  concepts                       - List all concepts in the lattice")
    print("  recall <id1> [id2...]          - Spreading activation retrieval")
    print("  think <concept_id>             - Full non-linear abstract thinking JSON")
    print("  blend <id1> <id2>              - Synthesize emergent conceptual blend")
    print("  add <id> <label> <domain>      - Perceive and focus a new concept")
    print("  link <src> <tgt> <relation>    - Wire a synapse (causes, is_a, contradicts, etc.)")
    print("  introspect                     - Inspect internal state JSON")
    print("  rest                           - Run synaptic decay/consolidation cycle")
    print("  quit                           - Exit\n")

    while True:
        try:
            raw = input("noetic> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not raw:
            continue
        parts = raw.split()
        cmd = parts[0].lower()

        if cmd in ("quit", "exit"):
            break
        elif cmd == "concepts" and len(parts) == 1:
            for n in mind.memory.lattice.all_nodes():
                print(f"  {n.id:28s} | {n.label:38s} | {n.domain:20s} | {n.abstraction_level.name} | act={round(n.activation, 2)}")
        elif cmd == "recall" and len(parts) >= 2 and all(p in mind.memory.lattice.nodes for p in parts[1:]):
            print(json.dumps(mind.recall(parts[1:]), indent=2))
        elif cmd == "think" and len(parts) == 2 and parts[1] in mind.memory.lattice.nodes:
            print(json.dumps(mind.think_abstractly(parts[1]), indent=2))
        elif cmd == "blend" and len(parts) == 3 and parts[1] in mind.memory.lattice.nodes and parts[2] in mind.memory.lattice.nodes:
            res = mind.blender.blend_concepts(parts[1], parts[2])
            print(json.dumps(res.to_dict() if res else {"error": "Concept not found"}, indent=2))
        elif cmd == "add" and len(parts) >= 4:
            cid, label, domain = parts[1], parts[2].replace("_", " "), parts[3]
            node = mind.perceive_concept(cid, label, domain=domain)
            print(f"Perceived: {node.to_dict()}")
        elif cmd == "link" and len(parts) == 4 and parts[1] in mind.memory.lattice.nodes and parts[2] in mind.memory.lattice.nodes:
            mind.link(parts[1], parts[2], parts[3], is_hierarchical=(parts[3] == "is_a"))
            print("Synapse wired.")
        elif cmd == "introspect" and len(parts) == 1:
            print(json.dumps(mind.introspect(), indent=2))
        elif cmd == "rest" and len(parts) == 1:
            print(json.dumps(mind.rest_and_consolidate(), indent=2))
        else:
            # Natural Human Language Understanding & Response!
            print(mind.converse(raw))
            print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Noetic Abstract Mind - Offline Desktop & Cognitive Core")
    parser.add_argument("--app", action="store_true", help="Launch standalone offline Desktop Application (default)")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive conversational REPL mode")
    parser.add_argument("--showcase", action="store_true", help="Run programmatic showcase in terminal")
    parser.add_argument("--web", action="store_true", help="Legacy web server mode")
    parser.add_argument("--port", type=int, default=8765, help="Web dashboard port (default: 8765)")
    args = parser.parse_args()

    if args.web:
        from noetic.ui.server import start_dashboard_server
        mind = build_seeded_mind()
        print(f"\n==============================================================================")
        print(f"  NOETIC ABSTRACT MIND - VISUAL BRAIN DASHBOARD")
        print(f"  Access live at: http://127.0.0.1:{args.port}")
        print(f"==============================================================================\n")
        server = start_dashboard_server(mind=mind, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nDashboard closed.")
            server.server_close() 
    elif args.interactive:
        run_repl()
    elif args.showcase:
        run_showcase()
    else:
        from noetic.ui.desktop_app import launch_desktop_app
        launch_desktop_app(mind_factory=build_seeded_mind)
