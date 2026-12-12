"""
Large Multi-Domain JARVIS Knowledge Seed.

Seeds a large, high-signal offline knowledge graph + RAG text corpus across:
1. Autonomous Systems, Robotics & Aerospace (JARVIS core engineering)
2. Computer Science, AI, Distributed Systems & Cybersecurity
3. Physics, Energy, Materials & Thermodynamics
4. Biology, Neuroscience & Medicine
5. Strategy, Game Theory, Economics & World Geography

100% offline, pure Python, zero external APIs.
"""

from typing import TYPE_CHECKING, Dict, List, Tuple
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


# (id, label, domain, level, aliases, prose)
_LARGE_CONCEPTS: List[Tuple[str, str, str, AbstractionLevel, List[str], str]] = [
    # --- 1. Autonomous Systems, Robotics & Aerospace ---
    ("jrv_sensor_fusion", "Multi-Sensor Fusion", "robotics", AbstractionLevel.SCHEMA,
     ["sensor fusion", "lidar", "radar", "imu", "telemetry"],
     "Multi-sensor fusion combines noisy readings from radar, optical cameras, LiDAR, and inertial measurement units using Kalman filtering to produce an accurate real-time state estimate."),
    ("jrv_pid_control", "PID Feedback Control Loop", "robotics", AbstractionLevel.SCHEMA,
     ["pid", "control loop", "feedback controller", "servo", "stabilization"],
     "A PID controller continuously computes error between a desired setpoint and a measured process variable, applying proportional, integral, and derivative corrections for stable flight and actuation."),
    ("jrv_failsafe", "Failsafe Redundancy Architecture", "aerospace", AbstractionLevel.SCHEMA,
     ["failsafe", "redundancy", "backup system", "fault tolerance", "triple modular"],
     "Failsafe redundancy duplicates critical flight computers, power buses, and actuators so that any single hardware failure triggers automatic failover without loss of control."),
    ("jrv_thermal_mgmt", "Active Thermal Management", "aerospace", AbstractionLevel.CATEGORICAL,
     ["thermal management", "heat sink", "cooling", "overheating", "radiator"],
     "Active thermal management transfers waste heat away from high-density processors and power cores through heat pipes, phase-change coolants, and convective radiators."),
    ("jrv_path_planning", "Autonomous Path Planning", "robotics", AbstractionLevel.SCHEMA,
     ["path planning", "trajectory", "a star", "navigation", "obstacle avoidance"],
     "Autonomous path planning searches configuration space using graph algorithms such as A-star and RRT to compute collision-free, energy-optimal trajectories in dynamic environments."),
    ("jrv_threat_assess", "Real-Time Threat Assessment", "autonomous_ai", AbstractionLevel.SCHEMA,
     ["threat assessment", "risk scoring", "anomaly detection", "tactical", "situation awareness"],
     "Real-time threat assessment fuses trajectory prediction, intent classification, and vulnerability mapping to rank hazards by severity and time-to-impact."),
    ("jrv_hud_interface", "Adaptive HUD Telemetry Interface", "human_computer_interaction", AbstractionLevel.CATEGORICAL,
     ["hud", "heads up display", "ar interface", "telemetry ui", "cockpit"],
     "An adaptive heads-up display surfaces only mission-critical alerts and spatial overlays, minimizing cognitive overload during high-tempo decision-making."),
    ("jrv_power_budget", "Dynamic Power Allocation", "aerospace", AbstractionLevel.CATEGORICAL,
     ["power allocation", "power budget", "energy routing", "capacitor", "load shedding"],
     "Dynamic power allocation prioritizes life-support, flight stabilization, and core compute over non-essential subsystems when total energy reserves drop below safe thresholds."),
    ("jrv_voice_intent", "Intent-Driven Command Parsing", "autonomous_ai", AbstractionLevel.CATEGORICAL,
     ["command parsing", "voice command", "jarvis", "assistant", "executive assistant"],
     "Intent-driven command parsing maps natural language directives into structured goals, constraints, and executable system actions with confirmation for irreversible steps."),
    ("jrv_diagnostics", "Self-Diagnostic Telemetry", "autonomous_ai", AbstractionLevel.SCHEMA,
     ["diagnostics", "self check", "health monitor", "system check", "watchdog"],
     "Self-diagnostic telemetry continuously monitors memory pressure, latency, sensor drift, and error rates, isolating degraded components before cascading failure occurs."),

    # --- 2. Computer Science, AI, Distributed Systems & Cybersecurity ---
    ("cs_distributed_consensus", "Distributed Consensus (Raft/Paxos)", "computing", AbstractionLevel.SCHEMA,
     ["consensus", "raft", "paxos", "distributed systems", "leader election"],
     "Distributed consensus protocols like Raft and Paxos enable a cluster of unreliable nodes to agree on a single ordered log of state transitions despite network partitions."),
    ("cs_zero_trust", "Zero-Trust Security Model", "cybersecurity", AbstractionLevel.SCHEMA,
     ["zero trust architecture", "authentication", "authorization", "least privilege"],
     "Zero-trust security assumes no implicit trust inside or outside a network perimeter, requiring continuous cryptographic verification and least-privilege access for every request."),
    ("cs_encryption", "Asymmetric & Symmetric Cryptography", "cybersecurity", AbstractionLevel.SCHEMA,
     ["encryption", "cryptography", "aes", "rsa", "tls", "cipher"],
     "Modern cryptography pairs fast symmetric ciphers like AES-GCM for bulk data confidentiality with asymmetric public-key cryptography for secure key exchange and digital signatures."),
    ("cs_load_balancer", "Adaptive Load Balancing", "computing", AbstractionLevel.CATEGORICAL,
     ["load balancer", "traffic routing", "round robin", "backpressure", "throughput"],
     "Adaptive load balancing distributes incoming requests across healthy backend workers based on live latency and queue depth, preventing hotspots and cascading timeouts."),
    ("cs_lru_cache", "LRU & Multi-Tier Caching", "computing", AbstractionLevel.CATEGORICAL,
     ["cache", "lru", "memoization", "memory hierarchy", "cache hit"],
     "Caching stores frequently accessed computation or data in fast low-latency memory, trading bounded space for order-of-magnitude speedups on repeated queries."),
    ("cs_deadlock", "Concurrency Deadlock & Lock Ordering", "computing", AbstractionLevel.CATEGORICAL,
     ["deadlock", "mutex", "race condition", "concurrency", "thread safety"],
     "Deadlock occurs when two or more threads wait indefinitely for locks held by each other; consistent global lock ordering or lock-free data structures prevent circular wait."),
    ("cs_neural_net", "Artificial Neural Network", "artificial_intelligence", AbstractionLevel.SCHEMA,
     ["neural network", "deep learning", "backpropagation", "weights", "activation"],
     "Artificial neural networks compose layers of weighted linear transformations and non-linear activations, adjusting parameters via gradient descent to approximate complex functions."),
    ("cs_rl", "Reinforcement Learning & Reward Shaping", "artificial_intelligence", AbstractionLevel.SCHEMA,
     ["reinforcement learning", "policy", "q learning", "reward", "agent"],
     "Reinforcement learning trains an agent to select actions that maximize cumulative expected reward through trial-and-error interaction with an environment."),
    ("cs_compiler", "Compiler Pipeline & AST Optimization", "computing", AbstractionLevel.SCHEMA,
     ["compiler", "ast", "abstract syntax tree", "bytecode", "optimization"],
     "A compiler lexes source text into tokens, parses an abstract syntax tree, performs semantic type checking and dead-code elimination, and emits optimized machine or bytecode."),
    ("cs_indexing", "B-Tree & Inverted Search Indexing", "computing", AbstractionLevel.CATEGORICAL,
     ["b-tree", "inverted index", "database index", "search engine", "query plan"],
     "Inverted indexes map terms to document postings for sub-millisecond full-text retrieval, while B-trees keep sorted keys balanced on disk for logarithmic range queries."),
    ("cs_cap_theorem", "CAP Theorem Trade-Off", "computing", AbstractionLevel.SCHEMA,
     ["cap theorem", "consistency", "availability", "partition tolerance"],
     "The CAP theorem states that during a network partition, a distributed data store must choose between strict linearizable consistency and high availability."),
    ("cs_intrusion_detect", "Behavioral Intrusion Detection", "cybersecurity", AbstractionLevel.CATEGORICAL,
     ["intrusion detection", "ids", "malware", "exfiltration"],
     "Behavioral intrusion detection baselines normal process, syscall, and network patterns so novel zero-day exploits and lateral movement trigger immediate containment."),

    # --- 3. Physics, Energy, Materials & Thermodynamics ---
    ("phy_thermodynamics", "Laws of Thermodynamics & Entropy", "physics", AbstractionLevel.SCHEMA,
     ["thermodynamics", "entropy", "heat", "energy conservation", "carnot"],
     "The first law of thermodynamics guarantees energy conservation, while the second law dictates that total entropy in an isolated system never decreases, bounding heat-engine efficiency."),
    ("phy_electromagnetism", "Electromagnetic Induction & Maxwell", "physics", AbstractionLevel.SCHEMA,
     ["electromagnetism", "maxwell", "magnetic field", "electric field", "induction"],
     "Changing magnetic fields induce electric currents as described by Maxwell's equations, forming the physical foundation of electric generators, transformers, and wireless antennas."),
    ("phy_fusion", "Controlled Nuclear Fusion", "physics", AbstractionLevel.SCHEMA,
     ["nuclear fusion", "plasma", "tokamak", "arc reactor", "deuterium"],
     "Nuclear fusion combines light atomic nuclei such as deuterium and tritium under extreme temperature and magnetic confinement, releasing vast binding energy with minimal long-lived waste."),
    ("phy_superconductor", "Zero-Resistance Superconductivity", "physics", AbstractionLevel.CATEGORICAL,
     ["superconductor", "zero resistance", "meissner effect", "cryogenic"],
     "Superconductors conduct electric current with zero electrical resistance below a critical temperature while expelling magnetic flux, enabling ultra-high-field magnets and lossless grids."),
    ("phy_aerodynamics", "Lift, Drag & Supersonic Aerodynamics", "physics", AbstractionLevel.CATEGORICAL,
     ["aerodynamics", "lift", "drag", "bernoulli", "mach", "flight"],
     "Aerodynamic flight balances lift generated by pressure differentials and airflow deflection against weight, while minimizing parasitic and wave drag at high Mach speeds."),
    ("phy_battery", "Electrochemical Energy Storage", "energy", AbstractionLevel.CATEGORICAL,
     ["battery", "lithium ion", "solid state", "energy density", "cathode"],
     "Electrochemical batteries store energy in reversible ion intercalation reactions; solid-state electrolytes promise higher energy density and eliminate thermal runaway risk."),
    ("phy_optics", "Coherent Laser Optics & Photonics", "physics", AbstractionLevel.CATEGORICAL,
     ["laser", "photonics", "optics", "fiber optics", "wavelength"],
     "Lasers emit coherent, monochromatic light through stimulated emission, powering high-bandwidth optical fiber communications, LiDAR ranging, and precision manufacturing."),
    ("phy_composites", "Titanium & Carbon-Matrix Composites", "materials", AbstractionLevel.CATEGORICAL,
     ["titanium", "carbon fiber", "composite", "alloy", "strength to weight"],
     "Aerospace titanium alloys and carbon-matrix composites deliver high tensile strength-to-weight ratios and fatigue resistance under extreme thermal and mechanical stress."),

    # --- 4. Biology, Neuroscience & Medicine ---
    ("bio_immune", "Adaptive & Innate Immune System", "medicine", AbstractionLevel.SCHEMA,
     ["immune system", "antibodies", "t cells", "b cells", "pathogen"],
     "The innate immune system provides rapid broad defense, while adaptive T-cells and B-cells generate targeted antibodies and long-term immunological memory against specific pathogens."),
    ("bio_homeostasis", "Physiological Homeostasis", "medicine", AbstractionLevel.SCHEMA,
     ["homeostasis", "blood sugar", "thermoregulation", "autonomic", "equilibrium"],
     "Homeostasis maintains internal stability—such as core temperature, blood pH, and glucose—via negative feedback loops between sensors, the hypothalamus, and effectors."),
    ("bio_circadian", "Circadian Rhythm & Sleep Architecture", "neuroscience", AbstractionLevel.CATEGORICAL,
     ["circadian rhythm", "sleep", "melatonin", "rem", "deep sleep"],
     "The circadian clock synchronizes hormone release, core temperature, and slow-wave sleep, during which the glymphatic system clears metabolic waste and consolidates memory."),
    ("bio_neuroplasticity", "Hebbian Synaptic Plasticity", "neuroscience", AbstractionLevel.SCHEMA,
     ["neuroplasticity", "hebbian", "long term potentiation", "synapse", "learning"],
     "Synaptic plasticity strengthens connections between neurons that fire together repeatedly, physically encoding new skills, concepts, and memories in cortical networks."),
    ("bio_metabolism", "Cellular Respiration & ATP Cycle", "biology", AbstractionLevel.CATEGORICAL,
     ["metabolism", "atp", "glycolysis", "krebs cycle", "respiration"],
     "Cellular respiration oxidizes glucose through glycolysis, the citric acid cycle, and oxidative phosphorylation to synthesize ATP, the universal energy currency of life."),

    # --- 5. Strategy, Game Theory, Economics & World Geography ---
    ("str_game_theory", "Game Theory & Nash Equilibrium", "strategy", AbstractionLevel.SCHEMA,
     ["game theory", "nash equilibrium", "prisoner dilemma", "payoff matrix", "strategy"],
     "Game theory models strategic interaction among rational agents; a Nash equilibrium occurs when no player can improve their payoff by unilaterally changing strategy."),
    ("str_ooda", "OODA Loop (Observe-Orient-Decide-Act)", "strategy", AbstractionLevel.SCHEMA,
     ["ooda", "ooda loop", "decision cycle", "observe orient decide act"],
     "The OODA loop accelerates decision-making in dynamic environments by cycling rapidly through observation, mental orientation, hypothesis-driven decision, and decisive action."),
    ("str_opportunity_cost", "Opportunity Cost & Marginal Utility", "economics", AbstractionLevel.CATEGORICAL,
     ["opportunity cost", "marginal utility", "trade off", "resource allocation"],
     "Every resource commitment carries an opportunity cost equal to the highest-value alternative foregone, guiding rational prioritization under finite time and capital."),
    ("str_compounding", "Exponential Compounding & Feedback", "economics", AbstractionLevel.SCHEMA,
     ["compounding", "exponential growth", "compound interest", "flywheel"],
     "Compounding reinvests outputs back into the generating base, turning small consistent advantages into exponential long-term divergence."),
    ("str_supply_chain", "Resilient Supply Chain & Buffers", "economics", AbstractionLevel.CATEGORICAL,
     ["supply chain", "logistics", "inventory buffer", "bottleneck", "just in time"],
     "Resilient supply chains balance lean efficiency with strategic inventory buffers and multi-sourced suppliers to survive geopolitical or natural disruptions."),
    ("geo_continents", "Earth Continents & Oceans", "geography", AbstractionLevel.SCHEMA,
     ["continents", "oceans", "asia", "europe", "africa", "americas", "pacific"],
     "Earth's surface comprises seven continents—Asia, Africa, North America, South America, Antarctica, Europe, and Australia—surrounded by five interconnected oceans."),
    ("geo_nations", "Sovereign Nations & Capitals", "geography", AbstractionLevel.CATEGORICAL,
     ["country", "nation", "capital", "new delhi", "washington", "tokyo", "london", "paris"],
     "Sovereign nations organize governance and economy around capital cities—such as India (New Delhi), Japan (Tokyo), United Kingdom (London), France (Paris), and United States (Washington, D.C.)."),
    ("geo_climate", "Global Climate & Atmospheric Circulation", "geography", AbstractionLevel.CATEGORICAL,
     ["climate", "atmosphere", "jet stream", "greenhouse", "weather"],
     "Solar heating gradients and Earth's rotation drive Hadley cells, trade winds, and ocean currents that regulate regional climates and rainfall patterns."),
]


# (src_id, dst_id, relation, weight)
_LARGE_EDGES: List[Tuple[str, str, str, float]] = [
    # Robotics & Aerospace internal + cross-domain
    ("jrv_sensor_fusion", "jrv_path_planning", "enables", 0.92),
    ("jrv_sensor_fusion", "jrv_threat_assess", "feeds", 0.94),
    ("jrv_sensor_fusion", "jrv_pid_control", "stabilizes", 0.89),
    ("jrv_pid_control", "phy_aerodynamics", "regulates", 0.88),
    ("jrv_failsafe", "jrv_diagnostics", "depends_on", 0.91),
    ("jrv_diagnostics", "jrv_power_budget", "triggers", 0.85),
    ("jrv_thermal_mgmt", "phy_thermodynamics", "governed_by", 0.93),
    ("jrv_thermal_mgmt", "jrv_power_budget", "constrains", 0.86),
    ("jrv_threat_assess", "str_ooda", "implements", 0.94),
    ("jrv_voice_intent", "jrv_hud_interface", "renders_on", 0.87),
    ("jrv_path_planning", "str_opportunity_cost", "optimizes", 0.80),

    # CS / AI / Security
    ("cs_neural_net", "bio_neuroplasticity", "inspired_by", 0.92),
    ("cs_rl", "str_ooda", "analogous_to", 0.88),
    ("cs_rl", "str_game_theory", "extends", 0.85),
    ("cs_distributed_consensus", "jrv_failsafe", "enables", 0.90),
    ("cs_distributed_consensus", "cs_cap_theorem", "bounded_by", 0.93),
    ("cs_zero_trust", "cs_encryption", "requires", 0.94),
    ("cs_zero_trust", "cs_intrusion_detect", "paired_with", 0.91),
    ("cs_intrusion_detect", "bio_immune", "analogous_to", 0.93),
    ("cs_load_balancer", "jrv_power_budget", "analogous_to", 0.86),
    ("cs_lru_cache", "bio_circadian", "contrasts_with", 0.72),
    ("cs_compiler", "jrv_voice_intent", "parallels", 0.82),
    ("cs_indexing", "cs_lru_cache", "accelerated_by", 0.89),

    # Physics & Energy
    ("phy_fusion", "phy_electromagnetism", "confined_by", 0.91),
    ("phy_fusion", "jrv_thermal_mgmt", "requires", 0.90),
    ("phy_superconductor", "phy_electromagnetism", "amplifies", 0.89),
    ("phy_battery", "jrv_power_budget", "supplies", 0.90),
    ("phy_optics", "jrv_sensor_fusion", "powers", 0.88),
    ("phy_composites", "phy_aerodynamics", "enables", 0.87),
    ("phy_thermodynamics", "bio_metabolism", "governs", 0.88),

    # Biology & Strategy
    ("bio_homeostasis", "jrv_pid_control", "analogous_to", 0.95),
    ("bio_circadian", "bio_neuroplasticity", "consolidates", 0.91),
    ("bio_immune", "jrv_threat_assess", "analogous_to", 0.90),
    ("str_compounding", "bio_neuroplasticity", "mirrors", 0.86),
    ("str_supply_chain", "jrv_failsafe", "requires", 0.85),
    ("geo_climate", "phy_thermodynamics", "driven_by", 0.91),
]


def seed_jarvis_large_data(mind: "NoeticMind") -> Dict[str, int]:
    """
    Populate NoeticMind with the large JARVIS multi-domain dataset:
    - Structured concepts across robotics, AI, cybersecurity, physics, medicine, strategy, geography
    - Cross-domain causal, hierarchical, and analogical links
    - Full-text prose passages indexed into OfflineDocumentRAG
    """
    added_concepts = 0
    added_edges = 0
    added_docs = 0

    for cid, label, domain, level, aliases, prose in _LARGE_CONCEPTS:
        is_new = cid not in mind.memory.lattice.nodes
        mind.perceive_concept(
            cid,
            label,
            domain=domain,
            level=level,
            properties={"aliases": aliases, "jarvis_seed": True},
            focus=False,
        )
        if is_new:
            added_concepts += 1
        if hasattr(mind, "rag_index"):
            mind.rag_index.index_document(f"jarvis_{domain}_{cid}", prose)
            added_docs += 1

    for src_id, dst_id, rel, weight in _LARGE_EDGES:
        if src_id in mind.memory.lattice.nodes and dst_id in mind.memory.lattice.nodes:
            existing = mind.memory.lattice.out_edges.get(src_id, [])
            if not any(e.target == dst_id and e.relation == rel for e in existing):
                mind.link(src_id, dst_id, rel, weight=weight, is_hierarchical=(rel == "is_a"))
                added_edges += 1

    # Also bridge key JARVIS nodes to pre-existing core nodes when present
    bridges = [
        ("jrv_diagnostics", "sys_feedback_loop", "uses", 0.88),
        ("jrv_threat_assess", "math_bayesian_inference", "powered_by", 0.92),
        ("cs_compiler", "cs_ast_parsing", "built_on", 0.93),
        ("geo_nations", "cur_india", "includes", 0.90),
    ]
    for src_id, dst_id, rel, weight in bridges:
        if src_id in mind.memory.lattice.nodes and dst_id in mind.memory.lattice.nodes:
            existing = mind.memory.lattice.out_edges.get(src_id, [])
            if not any(e.target == dst_id and e.relation == rel for e in existing):
                mind.link(src_id, dst_id, rel, weight=weight)
                added_edges += 1

    return {
        "concepts": added_concepts,
        "edges": added_edges,
        "rag_documents": added_docs,
    }
