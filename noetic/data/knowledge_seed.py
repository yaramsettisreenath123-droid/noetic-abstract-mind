"""
Rich Multi-Domain Cognitive Knowledge Seed.

Populates NoeticMind with interconnected concepts across 7 domains
and 5 universal archetypes, including structural roles, aliases for
natural-language grounding, causal/inhibitory pathways, and episodic memories.
"""

from typing import TYPE_CHECKING
from ..memory.models import AbstractionLevel
from .anatomy_seed import seed_anatomy_knowledge
from .omni_seed import seed_omni_knowledge
from .human_language_seed import seed_human_language_knowledge
from .english_grammar_seed import seed_english_grammar_knowledge
from .corpus_connector import connect_offline_corpora_to_core
from .curated_knowledge_seed import seed_curated_knowledge_as_text
from .math_logic_seed import seed_math_logic_knowledge
from .coding_seed import seed_coding_knowledge

if TYPE_CHECKING:
    from ..core import NoeticMind


def seed_rich_knowledge(mind: "NoeticMind") -> None:
    """Populate the mind's Tree + Graph lattice and episodic store."""

    # =========================================================================
    # 1. UNIVERSAL ARCHETYPES (Top of the Abstraction Tree)
    # =========================================================================
    archetypes = [
        (
            "arch_boundary_defense",
            "Adaptive Boundary Defense System",
            {"purpose": "preserve_integrity", "adaptive": True, "aliases": ["defense", "protection", "security", "boundary"]},
            {"perimeter": "outer_filter", "sentinel": "anomaly_detector", "effector": "neutralizer", "archive": "threat_memory"},
        ),
        (
            "arch_orbital_attractor",
            "Central Attractor Equilibrium",
            {"dynamics": "inverse_square_balance", "aliases": ["orbit", "attractor", "gravity center", "equilibrium"]},
            {"center": "dominant_mass_or_charge", "orbiters": "bound_satellites", "field": "radial_force"},
        ),
        (
            "arch_flow_network",
            "Branching Resource Distribution Network",
            {"dynamics": "pressure_gradient_transport", "fractal": True, "aliases": ["network", "flow", "distribution", "transport", "circulation"]},
            {"source": "origin_reservoir", "conduits": "branching_channels", "regulator": "valve_or_node", "sink": "consuming_cells"},
        ),
        (
            "arch_feedback_cascade",
            "Runaway Feedback & Equilibrium Collapse",
            {"dynamics": "exponential_amplification", "aliases": ["cascade", "collapse", "overreaction", "crash", "meltdown", "runaway"]},
            {"trigger": "initial_perturbation", "amplifier": "positive_feedback_loop", "damper": "failed_regulator", "collapse": "system_failure"},
        ),
        (
            "arch_evolutionary_loop",
            "Variation-Selection Adaptation Loop",
            {"dynamics": "iterative_survival_filtering", "aliases": ["evolution", "adaptation", "selection", "learning loop"]},
            {"variants": "diverse_candidates", "filter": "selection_pressure", "retention": "inherited_memory", "adaptation": "emergent_fit"},
        ),
    ]
    for cid, label, props, roles in archetypes:
        mind.perceive_concept(
            cid, label, domain="universal_archetype", level=AbstractionLevel.ARCHETYPE,
            properties=props, structural_roles=roles, focus=False,
        )

    # =========================================================================
    # 2. IMMUNOLOGY & NEUROSCIENCE (Biology)
    # =========================================================================
    mind.perceive_concept(
        "bio_immune_system", "Human Immune System", domain="immunology", level=AbstractionLevel.SCHEMA,
        properties={"substrate": "cellular_biochemistry", "adaptive": True, "aliases": ["immune", "immunity", "immune system", "white blood cells", "antibodies"]},
        structural_roles={"perimeter": "skin_and_mucosa", "sentinel": "dendritic_cells", "effector": "cytotoxic_T_cells", "archive": "memory_B_cells"},
        focus=False,
    )
    mind.perceive_concept(
        "bio_pathogen", "Viral Pathogen", domain="immunology", level=AbstractionLevel.CATEGORICAL,
        properties={"behavior": "self_replicating_intruder", "aliases": ["virus", "pathogen", "infection", "germ", "microbe"]},
        structural_roles={"trigger": "host_cell_hijack"},
        focus=False,
    )
    mind.perceive_concept(
        "bio_cytokine_storm", "Cytokine Storm (Overreaction)", domain="immunology", level=AbstractionLevel.SENSORY,
        properties={"symptom": "systemic_inflammation", "aliases": ["cytokine storm", "inflammation", "autoimmune overreaction"]},
        structural_roles={"amplifier": "uncontrolled_cytokine_signaling", "collapse": "organ_stress"},
        focus=False,
    )
    mind.perceive_concept(
        "bio_circulatory", "Vascular Circulatory System", domain="biology", level=AbstractionLevel.SCHEMA,
        properties={"substrate": "blood_and_vessels", "fractal": True, "aliases": ["blood", "heart", "arteries", "veins", "circulatory", "bloodstream"]},
        structural_roles={"source": "heart_pump", "conduits": "arteries_and_capillaries", "regulator": "vascular_tone", "sink": "body_tissues"},
        focus=False,
    )
    mind.perceive_concept(
        "bio_natural_selection", "Biological Natural Selection", domain="biology", level=AbstractionLevel.SCHEMA,
        properties={"substrate": "genes_and_organisms", "aliases": ["natural selection", "darwin", "species evolution", "mutations"]},
        structural_roles={"variants": "genetic_mutations", "filter": "environmental_survival", "retention": "dna_inheritance", "adaptation": "species_fitness"},
        focus=False,
    )
    mind.perceive_concept(
        "neuro_plasticity", "Synaptic Neural Plasticity", domain="neuroscience", level=AbstractionLevel.SCHEMA,
        properties={"substrate": "biological_synapses", "adaptive": True, "aliases": ["brain", "neuron", "neurons", "synapse", "plasticity", "hebbian", "memory"]},
        structural_roles={"source": "sensory_input", "conduits": "axons_and_dendrites", "regulator": "long_term_potentiation", "sink": "cortical_engrams"},
        focus=False,
    )
    mind.perceive_concept(
        "neuro_sleep_consolidation", "Sleep Memory Consolidation", domain="neuroscience", level=AbstractionLevel.CATEGORICAL,
        properties={"mechanism": "hippocampal_replay", "aliases": ["sleep", "dream", "dreams", "rest", "consolidation"]},
        focus=False,
    )

    mind.link("bio_immune_system", "arch_boundary_defense", "is_a", weight=0.95, is_hierarchical=True)
    mind.link("bio_cytokine_storm", "arch_feedback_cascade", "is_a", weight=0.88, is_hierarchical=True)
    mind.link("bio_circulatory", "arch_flow_network", "is_a", weight=0.92, is_hierarchical=True)
    mind.link("bio_natural_selection", "arch_evolutionary_loop", "is_a", weight=0.95, is_hierarchical=True)
    mind.link("neuro_plasticity", "arch_flow_network", "is_a", weight=0.82, is_hierarchical=True)
    mind.link("bio_pathogen", "bio_immune_system", "triggers", weight=0.9)
    mind.link("bio_pathogen", "bio_cytokine_storm", "causes", weight=0.72)
    mind.link("neuro_sleep_consolidation", "neuro_plasticity", "reinforces", weight=0.88)

    # =========================================================================
    # 3. CYBERSECURITY & COMPUTING
    # =========================================================================
    mind.perceive_concept(
        "cyber_zero_trust", "Zero-Trust Network Defense", domain="cybersecurity", level=AbstractionLevel.SCHEMA,
        properties={"substrate": "packets_and_identity", "adaptive": True, "aliases": ["cybersecurity", "firewall", "zero trust", "antivirus", "edr", "cyber defense"]},
        structural_roles={"perimeter": "api_gateway_firewall", "sentinel": "behavioral_edr_sensor", "effector": "automated_quarantine", "archive": "threat_intel_signatures"},
        focus=False,
    )
    mind.perceive_concept(
        "cyber_worm", "Polymorphic Network Worm", domain="cybersecurity", level=AbstractionLevel.CATEGORICAL,
        properties={"behavior": "self_replicating_intruder", "aliases": ["malware", "worm", "ransomware", "hack", "hacker", "cyberattack"]},
        structural_roles={"trigger": "exploit_payload"},
        focus=False,
    )
    mind.perceive_concept(
        "cyber_cascade_halt", "Network Alert-Storm Freeze", domain="cybersecurity", level=AbstractionLevel.SENSORY,
        properties={"symptom": "total_throughput_collapse", "aliases": ["network freeze", "outage", "alert storm", "downtime", "ddos", "slowdown"]},
        structural_roles={"amplifier": "recursive_quarantine_alerts", "collapse": "service_blackout"},
        focus=False,
    )
    mind.perceive_concept(
        "comp_genetic_algo", "Evolutionary Genetic Algorithm", domain="computing", level=AbstractionLevel.SCHEMA,
        properties={"substrate": "bitstrings_and_fitness", "aliases": ["genetic algorithm", "ai training", "optimization", "evolutionary computing"]},
        structural_roles={"variants": "candidate_solutions", "filter": "fitness_function", "retention": "elite_chromosomes", "adaptation": "converged_policy"},
        focus=False,
    )
    mind.perceive_concept(
        "comp_internet_routing", "Distributed Internet Packet Mesh", domain="computing", level=AbstractionLevel.SCHEMA,
        properties={"substrate": "fiber_and_routers", "fractal": True, "aliases": ["internet", "routing", "packets", "bandwidth", "servers"]},
        structural_roles={"source": "origin_server", "conduits": "fiber_backbones", "regulator": "bgp_routers", "sink": "client_devices"},
        focus=False,
    )

    mind.link("cyber_zero_trust", "arch_boundary_defense", "is_a", weight=0.95, is_hierarchical=True)
    mind.link("cyber_cascade_halt", "arch_feedback_cascade", "is_a", weight=0.88, is_hierarchical=True)
    mind.link("comp_genetic_algo", "arch_evolutionary_loop", "is_a", weight=0.94, is_hierarchical=True)
    mind.link("comp_internet_routing", "arch_flow_network", "is_a", weight=0.9, is_hierarchical=True)
    mind.link("cyber_worm", "cyber_zero_trust", "triggers", weight=0.88)
    mind.link("cyber_worm", "cyber_cascade_halt", "causes", weight=0.72)
    mind.link("cyber_zero_trust", "cyber_cascade_halt", "correlates_with", weight=0.6)

    # =========================================================================
    # 4. ASTROPHYSICS & QUANTUM PHYSICS
    # =========================================================================
    mind.perceive_concept(
        "astro_solar_system", "Solar System", domain="astrophysics", level=AbstractionLevel.SCHEMA,
        properties={"scale": "macroscopic", "force": "gravity", "aliases": ["solar system", "sun", "planets", "earth", "space", "gravity"]},
        structural_roles={"center": "Sun", "orbiters": "Planets", "field": "Gravitational_Field"},
        focus=False,
    )
    mind.perceive_concept(
        "quantum_atom", "Rutherford-Bohr Atom", domain="quantum_physics", level=AbstractionLevel.SCHEMA,
        properties={"scale": "subatomic", "force": "electromagnetism", "aliases": ["atom", "atoms", "electron", "electrons", "nucleus", "quantum"]},
        structural_roles={"center": "Nucleus", "orbiters": "Electrons", "field": "Electrostatic_Field"},
        focus=False,
    )
    mind.perceive_concept(
        "astro_black_hole", "Black Hole Accretion Vortex", domain="astrophysics", level=AbstractionLevel.CATEGORICAL,
        properties={"scale": "relativistic", "aliases": ["black hole", "singularity", "event horizon", "accretion"]},
        structural_roles={"center": "Singularity", "orbiters": "Accretion_Disk", "field": "Spacetime_Curvature"},
        focus=False,
    )
    mind.perceive_concept(
        "phys_entropy", "Thermodynamic Entropy", domain="physics", level=AbstractionLevel.ARCHETYPE,
        properties={"law": "irreversible_disorder_increase", "aliases": ["entropy", "thermodynamics", "chaos", "disorder", "heat death"]},
        focus=False,
    )

    mind.link("astro_solar_system", "arch_orbital_attractor", "is_a", weight=0.92, is_hierarchical=True)
    mind.link("quantum_atom", "arch_orbital_attractor", "is_a", weight=0.92, is_hierarchical=True)
    mind.link("astro_black_hole", "arch_orbital_attractor", "is_a", weight=0.87, is_hierarchical=True)
    mind.link("phys_entropy", "neuro_plasticity", "inhibits", weight=0.35)

    # =========================================================================
    # 5. ECOLOGY & EARTH SYSTEMS
    # =========================================================================
    mind.perceive_concept(
        "eco_river_basin", "Watershed River Basin", domain="ecology", level=AbstractionLevel.SCHEMA,
        properties={"substrate": "water_and_terrain", "fractal": True, "aliases": ["river", "rivers", "water", "stream", "watershed", "delta"]},
        structural_roles={"source": "mountain_glacier", "conduits": "tributaries_and_channels", "regulator": "floodplains_and_dams", "sink": "ocean_estuary"},
        focus=False,
    )
    mind.perceive_concept(
        "eco_mycelium", "Forest Mycelial Fungal Web", domain="ecology", level=AbstractionLevel.SCHEMA,
        properties={"substrate": "fungal_hyphae", "fractal": True, "aliases": ["forest", "trees", "mycelium", "fungi", "mushroom", "wood wide web"]},
        structural_roles={"source": "mother_trees", "conduits": "mycorrhizal_threads", "regulator": "nutrient_gradient", "sink": "shaded_saplings"},
        focus=False,
    )
    mind.perceive_concept(
        "eco_wildfire", "Cascading Crown Wildfire", domain="ecology", level=AbstractionLevel.SENSORY,
        properties={"symptom": "runaway_combustion", "aliases": ["fire", "wildfire", "forest fire", "burn"]},
        structural_roles={"trigger": "dry_lightning_spark", "amplifier": "wind_and_dry_brush", "collapse": "ecosystem_scorch"},
        focus=False,
    )

    mind.link("eco_river_basin", "arch_flow_network", "is_a", weight=0.93, is_hierarchical=True)
    mind.link("eco_mycelium", "arch_flow_network", "is_a", weight=0.9, is_hierarchical=True)
    mind.link("eco_wildfire", "arch_feedback_cascade", "is_a", weight=0.85, is_hierarchical=True)

    # =========================================================================
    # 6. ECONOMICS & SOCIETY
    # =========================================================================
    mind.perceive_concept(
        "econ_market_bubble", "Speculative Market Bubble & Crash", domain="economics", level=AbstractionLevel.SCHEMA,
        properties={"substrate": "capital_and_sentiment", "aliases": ["market", "stock", "bubble", "crash", "economy", "finance", "recession"]},
        structural_roles={"trigger": "cheap_credit_hype", "amplifier": "herd_fomo_leverage", "damper": "central_bank_rates", "collapse": "liquidity_panic"},
        focus=False,
    )
    mind.perceive_concept(
        "econ_supply_chain", "Global Supply Chain", domain="economics", level=AbstractionLevel.SCHEMA,
        properties={"substrate": "freight_and_inventory", "aliases": ["supply chain", "logistics", "shipping", "trade", "factories"]},
        structural_roles={"source": "raw_mines", "conduits": "shipping_lanes", "regulator": "warehouse_buffers", "sink": "retail_consumers"},
        focus=False,
    )
    mind.perceive_concept(
        "soc_viral_idea", "Viral Idea / Cultural Meme", domain="sociology", level=AbstractionLevel.CATEGORICAL,
        properties={"behavior": "self_replicating_pattern", "aliases": ["idea", "meme", "viral", "trend", "rumor", "culture"]},
        structural_roles={"variants": "remixed_slogans", "filter": "human_attention", "retention": "shared_language", "adaptation": "cultural_shift"},
        focus=False,
    )

    mind.link("econ_market_bubble", "arch_feedback_cascade", "is_a", weight=0.92, is_hierarchical=True)
    mind.link("econ_supply_chain", "arch_flow_network", "is_a", weight=0.9, is_hierarchical=True)
    mind.link("soc_viral_idea", "arch_evolutionary_loop", "is_a", weight=0.82, is_hierarchical=True)
    mind.link("soc_viral_idea", "bio_pathogen", "analogous_to", weight=0.78)

    # =========================================================================
    # 7. PSYCHOLOGY & ABSTRACT COGNITION
    # =========================================================================
    mind.perceive_concept(
        "psy_cognitive_dissonance", "Cognitive Dissonance", domain="psychology", level=AbstractionLevel.SCHEMA,
        properties={"symptom": "mental_tension", "aliases": ["dissonance", "conflict", "contradiction", "confusion", "doubt"]},
        focus=False,
    )
    mind.perceive_concept(
        "psy_aha_insight", "Non-Linear 'Aha!' Insight", domain="psychology", level=AbstractionLevel.SCHEMA,
        properties={"mechanism": "convergent_spreading_resonance", "aliases": ["aha", "insight", "creativity", "epiphany", "abstract thinking", "imagination"]},
        focus=False,
    )
    mind.perceive_concept(
        "psy_linear_rut", "Rigid Linear Thinking Trap", domain="psychology", level=AbstractionLevel.CATEGORICAL,
        properties={"symptom": "tunnel_vision", "aliases": ["linear thinking", "tunnel vision", "rigid", "dogma"]},
        focus=False,
    )

    mind.link("psy_aha_insight", "neuro_plasticity", "causes", weight=0.82)
    mind.link("psy_linear_rut", "psy_aha_insight", "inhibits", weight=0.85)
    mind.link("psy_cognitive_dissonance", "psy_aha_insight", "triggers", weight=0.7)

    # =========================================================================
    # 8. SEEDED EPISODIC EXPERIENCES
    # =========================================================================
    mind.experience_episode(
        context_cue="Unexpected throughput collapse during automated quarantine",
        narrative="Observed a zero-trust alert-storm freeze mirroring a biological cytokine storm overreaction.",
        focal_concepts=["cyber_cascade_halt", "cyber_zero_trust", "bio_cytokine_storm"],
        emotional_valence=-0.4,
    )
    mind.experience_episode(
        context_cue="Discovering fractal transport laws across biology and nature",
        narrative="River deltas, blood capillaries, and forest mycelium all optimize energy using branching flow hierarchies.",
        focal_concepts=["eco_river_basin", "bio_circulatory", "eco_mycelium"],
        emotional_valence=0.85,
    )
    mind.experience_episode(
        context_cue="Overcoming linear tunnel vision with sleep and analogy",
        narrative="Stepping away from a rigid problem allowed sleep consolidation to bridge distant memories into an Aha insight.",
        focal_concepts=["neuro_sleep_consolidation", "psy_aha_insight", "neuro_plasticity"],
        emotional_valence=0.9,
    )

    # =========================================================================
    # 9. HUMAN ANATOMY & PHYSIOLOGICAL SYSTEMS
    # =========================================================================
    seed_anatomy_knowledge(mind)

    # =========================================================================
    # 10. OMNI-DOMAIN LATTICE (Genetics, Urban Engineering, Philosophy)
    # =========================================================================
    seed_omni_knowledge(mind)

    # =========================================================================
    # 11. HUMAN LANGUAGE, EMOTION, COGNITION & EVERYDAY LIFE
    # =========================================================================
    seed_human_language_knowledge(mind)

    # =========================================================================
    # 12. ENGLISH LANGUAGE & GRAMMAR SYSTEM
    # =========================================================================
    seed_english_grammar_knowledge(mind)

    # =========================================================================
    # 13. CURATED KNOWLEDGE-TO-TEXT, MATH/LOGIC & OFFLINE CORPORA -> CORE
    # =========================================================================
    seed_curated_knowledge_as_text(mind)
    seed_math_logic_knowledge(mind)
    seed_coding_knowledge(mind)
    connect_offline_corpora_to_core(mind, max_propositions=80)
