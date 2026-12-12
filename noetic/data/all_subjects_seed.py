"""
All-Subjects & Expanded Human Anatomy Knowledge Seed.

Seeds comprehensive offline knowledge across every major subject:
- Human Anatomy & Physiology (Brain, Heart, Lungs, Liver, Kidneys, Musculoskeletal, Endocrine, Digestive)
- Mathematics & Statistics
- Physics & Astronomy
- Chemistry & Materials
- Biology & Ecology
- History, Civics & Philosophy
- Geography & Earth Science
- Economics, Finance & Law
- Literature, Music & Arts

100% offline, pure Python, zero external APIs.
"""

from typing import TYPE_CHECKING, Dict, List, Tuple
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


# (id, label, domain, level, aliases, prose)
_ALL_SUBJECT_CONCEPTS: List[Tuple[str, str, str, AbstractionLevel, List[str], str]] = [
    # --- 1. Expanded Human Anatomy & Physiology ---
    ("anat_respiratory_lungs", "Lungs & Alveolar Gas Exchange", "human_anatomy", AbstractionLevel.SCHEMA,
     ["lungs", "respiratory system", "alveoli", "breathing", "oxygen exchange"],
     "Human lungs draw air through bronchi into millions of alveoli, where oxygen diffuses into hemoglobin in capillary blood and carbon dioxide is exhaled."),
    ("anat_liver_detox", "Liver Metabolic & Detoxification Hub", "human_anatomy", AbstractionLevel.SCHEMA,
     ["liver", "hepatic", "bile", "detoxification", "glycogen"],
     "The human liver processes nutrients from the portal vein, stores glycogen for blood-sugar stability, synthesizes bile and clotting factors, and neutralizes toxins."),
    ("anat_endocrine_system", "Endocrine Hormonal Signaling Network", "human_anatomy", AbstractionLevel.SCHEMA,
     ["endocrine", "hormones", "pituitary", "thyroid", "adrenal", "insulin"],
     "The endocrine system secretes chemical messengers—such as insulin, cortisol, and thyroid hormones—into the bloodstream to coordinate growth, metabolism, and stress response."),
    ("anat_musculoskeletal", "Skeletal Frame & Muscular Actuation", "human_anatomy", AbstractionLevel.CATEGORICAL,
     ["skeleton", "bones", "muscles", "tendons", "joints", "biomechanics"],
     "206 human bones form a protective lever framework powered by skeletal muscles contracting via actin-myosin filaments across joints."),
    ("anat_digestive_tract", "Gastrointestinal Digestion & Microbiome", "human_anatomy", AbstractionLevel.CATEGORICAL,
     ["stomach", "intestines", "digestion", "gut", "microbiome", "enzymes"],
     "The digestive tract breaks food mechanically and enzymatically into amino acids, glucose, and lipids while housing beneficial gut microbes that support immunity."),

    # --- 2. Mathematics & Statistics ---
    ("math_calculus", "Differential & Integral Calculus", "mathematics", AbstractionLevel.SCHEMA,
     ["calculus", "derivative", "integral", "rate of change", "optimization"],
     "Differential calculus measures instantaneous rates of change and slopes, while integral calculus accumulates continuous quantities such as area, work, and probability."),
    ("math_linear_algebra", "Linear Algebra, Vectors & Matrices", "mathematics", AbstractionLevel.SCHEMA,
     ["linear algebra", "matrix", "vector", "eigenvalue", "dot product"],
     "Linear algebra represents high-dimensional spaces, rotations, and transformations using vectors and matrices, forming the mathematical backbone of physics and machine learning."),
    ("math_graph_theory", "Graph Theory & Network Topology", "mathematics", AbstractionLevel.SCHEMA,
     ["graph theory", "vertices", "edges", "shortest path", "centrality"],
     "Graph theory studies networks of nodes and edges to analyze connectivity, shortest paths, bottlenecks, and information flow across systems."),

    # --- 3. Physics & Astronomy ---
    ("phy_classical_mechanics", "Newtonian Mechanics & Momentum", "physics", AbstractionLevel.SCHEMA,
     ["newton", "mechanics", "force", "momentum", "inertia", "gravity"],
     "Newton's laws of motion relate force, mass, and acceleration, while conservation of momentum and energy govern collisions, orbits, and engineering structures."),
    ("phy_quantum_mechanics", "Quantum Superposition & Wave-Particle Duality", "physics", AbstractionLevel.SCHEMA,
     ["quantum", "quantum mechanics", "wave function", "photon", "uncertainty"],
     "Quantum mechanics describes matter and light at atomic scales, where particles exhibit wave interference, discrete energy levels, and probabilistic measurement outcomes."),
    ("phy_astrophysics", "Stellar Evolution & Black Holes", "astronomy", AbstractionLevel.CATEGORICAL,
     ["astronomy", "stars", "black hole", "galaxy", "supernova", "cosmos"],
     "Stars fuse hydrogen into heavier elements over millions to billions of years; massive stars end in supernova explosions that forge heavy elements or collapse into black holes."),

    # --- 4. Chemistry & Materials ---
    ("chem_bonding", "Atomic Structure & Chemical Bonding", "chemistry", AbstractionLevel.SCHEMA,
     ["chemistry", "atom", "molecule", "covalent bond", "ionic bond", "periodic table"],
     "Atoms achieve lower energy states by sharing electrons in covalent bonds or transferring electrons in ionic bonds, determining the geometry and properties of matter."),
    ("chem_equilibrium", "Chemical Equilibrium & Le Chatelier", "chemistry", AbstractionLevel.CATEGORICAL,
     ["chemical reaction", "equilibrium", "catalyst", "activation energy", "ph"],
     "Reversible chemical reactions reach dynamic equilibrium when forward and reverse rates match, while catalysts accelerate reactions by lowering activation energy."),

    # --- 5. Biology & Ecology ---
    ("bio_evolution", "Evolution by Natural Selection", "biology", AbstractionLevel.SCHEMA,
     ["evolution", "natural selection", "adaptation", "darwin", "fitness"],
     "Natural selection preserves heritable traits that improve survival and reproduction in a given environment, driving gradual adaptation and biodiversity."),
    ("bio_ecology", "Ecosystem Food Webs & Trophic Flow", "ecology", AbstractionLevel.SCHEMA,
     ["ecology", "ecosystem", "food web", "biodiversity", "symbiosis"],
     "Ecosystems cycle energy from photosynthetic producers through consumers and decomposers, maintaining resilience through species diversity and nutrient recycling."),

    # --- 6. History, Civics & Philosophy ---
    ("hist_scientific_rev", "Scientific Revolution & Empirical Method", "history", AbstractionLevel.SCHEMA,
     ["scientific revolution", "empirical method", "experiment", "galileo", "history of science"],
     "The Scientific Revolution replaced pure dogma with controlled observation, mathematical modeling, and repeatable experiments."),
    ("hist_democracy_civics", "Constitutional Democracy & Rule of Law", "civics", AbstractionLevel.SCHEMA,
     ["democracy", "constitution", "rule of law", "separation of powers", "rights"],
     "Constitutional democracy distributes authority across legislative, executive, and judicial branches so laws apply equally and citizens hold peaceful accountability."),
    ("phil_epistemology", "Epistemology & Critical Thinking", "philosophy", AbstractionLevel.SCHEMA,
     ["epistemology", "critical thinking", "evidence", "skepticism", "truth"],
     "Epistemology examines how knowledge is justified, distinguishing reliable empirical evidence and valid logic from fallacy and mere opinion."),

    # --- 7. Geography & Earth Science ---
    ("geo_plate_tectonics", "Plate Tectonics & Earth Dynamics", "earth_science", AbstractionLevel.SCHEMA,
     ["plate tectonics", "earthquake", "volcano", "continental drift", "geology"],
     "Convection in Earth's mantle drives tectonic plates across the globe, building mountain ranges, ocean trenches, earthquakes, and volcanic arcs."),
    ("geo_water_cycle", "Hydrologic Water Cycle", "earth_science", AbstractionLevel.CATEGORICAL,
     ["water cycle", "evaporation", "precipitation", "watershed", "aquifer"],
     "Solar energy evaporates ocean water into atmospheric vapor that condenses into rain and snow, replenishing rivers, aquifers, and terrestrial life."),

    # --- 8. Economics, Finance & Law ---
    ("econ_supply_demand", "Supply, Demand & Price Signals", "economics", AbstractionLevel.SCHEMA,
     ["supply and demand", "market", "price", "scarcity", "equilibrium"],
     "In open markets, prices coordinate scarce resources by rising when demand exceeds supply and falling when supply outpaces demand."),
    ("econ_diversification", "Risk Diversification & Hedging", "finance", AbstractionLevel.CATEGORICAL,
     ["diversification", "portfolio", "risk management", "finance", "compound interest"],
     "Diversification spreads capital across uncorrelated assets so a downturn in one sector does not cause catastrophic portfolio loss."),

    # --- 9. Literature, Music & Arts ---
    ("art_rhetoric", "Rhetoric, Clarity & Persuasive Writing", "literature", AbstractionLevel.CATEGORICAL,
     ["literature", "writing", "rhetoric", "poetry", "prose", "communication"],
     "Effective writing pairs clear structure and concrete imagery with logical argument and empathy for the reader."),
    ("art_music_acoustics", "Musical Harmony & Wave Acoustics", "arts", AbstractionLevel.CATEGORICAL,
     ["music", "harmony", "rhythm", "acoustics", "frequency", "art"],
     "Musical harmony arises from simple integer frequency ratios between vibrating sound waves, uniting mathematical physics with human emotion."),
]

_ALL_SUBJECT_EDGES: List[Tuple[str, str, str, float]] = [
    # Anatomy cross-wiring
    ("anat_respiratory_lungs", "anat_heart", "oxygenates", 0.95),
    ("anat_heart", "anat_musculoskeletal", "perfuses", 0.91),
    ("anat_digestive_tract", "anat_liver_detox", "delivers_nutrients_to", 0.93),
    ("anat_endocrine_system", "bio_homeostasis", "regulates", 0.94),
    ("anat_liver_detox", "bio_metabolism", "supports", 0.90),

    # Science & Math cross-wiring
    ("math_calculus", "phy_classical_mechanics", "models", 0.94),
    ("math_linear_algebra", "phy_quantum_mechanics", "formulates", 0.93),
    ("math_linear_algebra", "cs_neural_net", "powers", 0.95),
    ("math_graph_theory", "jrv_path_planning", "enables", 0.91),
    ("chem_bonding", "chem_equilibrium", "governs", 0.90),
    ("chem_bonding", "bio_metabolism", "underlies", 0.89),
    ("bio_evolution", "bio_ecology", "shapes", 0.92),
    ("phy_classical_mechanics", "phy_astrophysics", "governs", 0.90),
    ("geo_plate_tectonics", "geo_climate", "influences", 0.85),
    ("geo_water_cycle", "bio_ecology", "sustains", 0.93),

    # Humanities, Economics & Strategy
    ("hist_scientific_rev", "phil_epistemology", "grounded_in", 0.92),
    ("phil_epistemology", "hu_humility", "cultivates", 0.89),
    ("hist_democracy_civics", "hu_ethics_reciprocity", "institutionalizes", 0.90),
    ("econ_supply_demand", "str_opportunity_cost", "reflects", 0.88),
    ("econ_diversification", "jrv_failsafe", "analogous_to", 0.91),
    ("art_music_acoustics", "phy_optics", "shares_wave_math_with", 0.84),
    ("art_rhetoric", "hu_storytelling", "elevates", 0.89),
]


def seed_all_subjects_and_anatomy(mind: "NoeticMind") -> Dict[str, int]:
    """
    Populate NoeticMind with all major academic & real-world subjects plus
    expanded human anatomy, connecting them to the core lattice and RAG index.
    """
    added_concepts = 0
    added_edges = 0
    added_docs = 0

    for cid, label, domain, level, aliases, prose in _ALL_SUBJECT_CONCEPTS:
        is_new = cid not in mind.memory.lattice.nodes
        mind.perceive_concept(
            cid,
            label,
            domain=domain,
            level=level,
            properties={"aliases": aliases, "all_subjects_seed": True},
            focus=False,
        )
        if is_new:
            added_concepts += 1
        if hasattr(mind, "rag_index"):
            mind.rag_index.index_document(f"subject_{domain}_{cid}", prose)
            added_docs += 1

    for src_id, dst_id, rel, weight in _ALL_SUBJECT_EDGES:
        if src_id in mind.memory.lattice.nodes and dst_id in mind.memory.lattice.nodes:
            existing = mind.memory.lattice.out_edges.get(src_id, [])
            if not any(e.target == dst_id and e.relation == rel for e in existing):
                mind.link(src_id, dst_id, rel, weight=weight)
                added_edges += 1

    # Bridge to pre-existing anatomy / brain / math nodes if present
    bridges = [
        ("anat_respiratory_lungs", "bio_circulatory", "feeds", 0.92),
        ("anat_endocrine_system", "anat_hippocampus", "modulates", 0.86),
        ("math_graph_theory", "sys_feedback_loop", "analyzes", 0.85),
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
