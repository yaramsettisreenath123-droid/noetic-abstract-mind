"""
Human Anatomy Cognitive Knowledge Seed.

Populates NoeticMind with complete human anatomical systems, organs,
tissues, physiological regulation pathways, pathological causal links,
and non-linear cross-domain analogies.
"""

from typing import TYPE_CHECKING
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


_BRAIN_MEMORY_DOCUMENT = (
    "Human brain memory and retrieval: The hippocampus and entorhinal cortex contribute to forming and "
    "retrieving episodic, relational, and spatial memories. They should not be described as the sole "
    "permanent store of all memories. Long-term knowledge is distributed across cortical networks and "
    "changes through consolidation. Prefrontal networks support working-memory control, planning, and "
    "goal-directed retrieval. The thalamus relays and integrates many, but not all, sensory streams. "
    "The amygdala contributes emotional salience and can modulate learning; it is not a standalone "
    "emotional-memory vault. Basal ganglia circuits support action selection and habit learning, while "
    "the cerebellum supports coordination, prediction, timing, and motor learning. Brainstem systems "
    "contribute to autonomic regulation and arousal. Recall is cue-dependent and reconstructive, not a "
    "literal recording. Abstract reasoning can use retrieved examples to extract relations and schemas, "
    "but this graph is an educational model, not a simulation of human neural activity."
)


def index_brain_memory_document(mind: "NoeticMind") -> None:
    source = "brain_memory_retrieval_and_abstraction"
    if not any(chunk.get("source") == source for chunk in mind.rag_index.chunks):
        mind.rag_index.index_document(source, _BRAIN_MEMORY_DOCUMENT)


def seed_anatomy_knowledge(mind: "NoeticMind") -> None:
    """Seed human anatomy concepts, hierarchical tree, and functional graph."""

    # -------------------------------------------------------------------------
    # 1. ORGANISM & SYSTEM LEVEL (Hierarchical Tree Root)
    # -------------------------------------------------------------------------
    mind.perceive_concept(
        "anat_human_body",
        "Human Anatomical Organism",
        domain="human_anatomy",
        level=AbstractionLevel.ARCHETYPE,
        properties={
            "description": "Unified multicompartment biological organism",
            "aliases": ["human body", "body", "anatomy", "human organism", "physiology"],
        },
        structural_roles={
            "source": "metabolic_intake",
            "conduits": "circulatory_and_neural_mesh",
            "regulator": "neuroendocrine_homeostasis",
            "sink": "cellular_respiration",
        },
        focus=False,
    )

    # -------------------------------------------------------------------------
    # 2. CARDIOVASCULAR & CIRCULATORY ANATOMY
    # -------------------------------------------------------------------------
    mind.perceive_concept(
        "anat_heart",
        "Heart (Cardiac Pump & Pacemaker)",
        domain="human_anatomy",
        level=AbstractionLevel.SCHEMA,
        properties={
            "chambers": 4,
            "stroke_volume_ml": 70,
            "mechanism": "myogenic_rhythmic_contraction",
            "aliases": ["heart", "cardiac", "myocardium", "ventricle", "atrium", "pacemaker", "heartbeat"],
        },
        structural_roles={
            "source": "ventricular_chambers",
            "conduits": "coronary_and_systemic_aorta",
            "regulator": "sinoatrial_pacemaker_node",
            "sink": "systemic_arterial_tree",
        },
        focus=False,
    )

    mind.perceive_concept(
        "anat_vascular_tree",
        "Arterial & Venous Vascular Tree",
        domain="human_anatomy",
        level=AbstractionLevel.SCHEMA,
        properties={
            "fractal_dimension": 2.7,
            "architecture": "bifurcating_elastic_conduits",
            "aliases": ["vessels", "arteries", "veins", "capillaries", "vascular tree", "bloodstream"],
        },
        structural_roles={
            "source": "aortic_root",
            "conduits": "branching_arterioles_and_capillaries",
            "regulator": "endothelial_nitric_oxide_tone",
            "sink": "venous_return_reservoirs",
        },
        focus=False,
    )

    # -------------------------------------------------------------------------
    # 3. NERVOUS SYSTEM & BRAIN ANATOMY
    # -------------------------------------------------------------------------
    mind.perceive_concept(
        "anat_central_nervous_system",
        "Central Nervous System (Brain & Spinal Cord)",
        domain="human_anatomy",
        level=AbstractionLevel.SCHEMA,
        properties={
            "neurons_count": "86_billion",
            "signaling": "electrochemical_action_potentials",
            "aliases": ["brain", "central nervous system", "cns", "spinal cord", "cerebral cortex", "head"],
        },
        structural_roles={
            "center": "cerebral_cortex_and_thalamus",
            "orbiters": "peripheral_ganglia_and_nerves",
            "field": "electrochemical_oscillations",
        },
        focus=False,
    )

    mind.perceive_concept(
        "anat_autonomic_nervous_system",
        "Autonomic Antagonistic Regulator (Sympathetic / Parasympathetic)",
        domain="human_anatomy",
        level=AbstractionLevel.SCHEMA,
        properties={
            "mechanism": "dual_antagonistic_innervation",
            "aliases": ["autonomic", "sympathetic", "parasympathetic", "vagus nerve", "fight or flight", "rest and digest"],
        },
        structural_roles={
            "trigger": "stress_or_relaxation_cue",
            "amplifier": "sympathetic_noradrenaline_drive",
            "damper": "parasympathetic_vagal_tone",
            "collapse": "autonomic_dysreflexia",
        },
        focus=False,
    )

    # -------------------------------------------------------------------------
    # 4. RESPIRATORY ANATOMY & GAS EXCHANGE
    # -------------------------------------------------------------------------
    mind.perceive_concept(
        "anat_lungs_alveoli",
        "Lungs & Microscopic Alveolar Gas Exchange",
        domain="human_anatomy",
        level=AbstractionLevel.SCHEMA,
        properties={
            "surface_area_sq_meters": 70,
            "diffusion_barrier_microns": 0.5,
            "aliases": ["lungs", "alveoli", "breathing", "respiratory", "oxygen exchange", "airways"],
        },
        structural_roles={
            "perimeter": "alveolar_capillary_membrane",
            "source": "atmospheric_oxygen",
            "conduits": "bronchial_tree",
            "regulator": "thoracic_diaphragm_cadence",
            "sink": "erythrocyte_hemoglobin",
        },
        focus=False,
    )

    # -------------------------------------------------------------------------
    # 5. RENAL ANATOMY & NEPHRON FILTRATION
    # -------------------------------------------------------------------------
    mind.perceive_concept(
        "anat_kidney_nephron",
        "Renal Glomerular & Tubular Nephron Filter",
        domain="human_anatomy",
        level=AbstractionLevel.SCHEMA,
        properties={
            "nephrons_per_kidney": "1_million",
            "filtration_rate_liters_day": 180,
            "mechanism": "countercurrent_osmotic_filtration",
            "aliases": ["kidney", "kidneys", "nephron", "renal", "filtration", "urine", "dialysis"],
        },
        structural_roles={
            "perimeter": "glomerular_podocyte_slit_diaphragm",
            "sentinel": "macula_densa_osmosensors",
            "effector": "tubular_selective_transporters",
            "archive": "electrolyte_acid_base_setpoint",
        },
        focus=False,
    )

    # -------------------------------------------------------------------------
    # 6. DIGESTIVE & HEPATIC ANATOMY
    # -------------------------------------------------------------------------
    mind.perceive_concept(
        "anat_liver_hepatic",
        "Liver (Hepatic Detoxification & Glycogen Buffer)",
        domain="human_anatomy",
        level=AbstractionLevel.SCHEMA,
        properties={
            "metabolic_functions": 500,
            "dual_blood_supply": True,
            "aliases": ["liver", "hepatic", "bile", "glycogen", "detoxification", "metabolism"],
        },
        structural_roles={
            "source": "portal_vein_nutrient_influx",
            "conduits": "hepatic_sinusoids",
            "regulator": "cytochrome_p450_enzymes",
            "sink": "cleared_systemic_circulation",
        },
        focus=False,
    )

    mind.perceive_concept(
        "anat_gastrointestinal",
        "Gastrointestinal Mucosal Absorption Barrier",
        domain="human_anatomy",
        level=AbstractionLevel.CATEGORICAL,
        properties={
            "microbiome_cells": "38_trillion",
            "aliases": ["gut", "stomach", "intestine", "intestines", "digestion", "mucosa", "bowel"],
        },
        structural_roles={
            "perimeter": "intestinal_epithelial_tight_junctions",
            "sentinel": "gut_associated_lymphoid_tissue",
            "effector": "digestive_peptidases_and_acid",
            "sink": "portal_venous_absorption",
        },
        focus=False,
    )

    # -------------------------------------------------------------------------
    # 7. ENDOCRINE GLANDULAR ANATOMY
    # -------------------------------------------------------------------------
    mind.perceive_concept(
        "anat_endocrine_pancreas_adrenal",
        "Endocrine Homeostasis (Pancreatic Islets & Adrenal Glands)",
        domain="human_anatomy",
        level=AbstractionLevel.SCHEMA,
        properties={
            "hormones": ["insulin", "glucagon", "cortisol", "adrenaline"],
            "aliases": ["endocrine", "hormones", "pancreas", "adrenals", "insulin", "cortisol", "thyroid"],
        },
        structural_roles={
            "trigger": "glucose_or_stress_deviation",
            "amplifier": "systemic_hormonal_diffusion",
            "damper": "negative_feedback_receptor_downregulation",
            "collapse": "metabolic_diabetic_ketoacidosis",
        },
        focus=False,
    )

    # -------------------------------------------------------------------------
    # 8. MUSCULOSKELETAL ANATOMY
    # -------------------------------------------------------------------------
    mind.perceive_concept(
        "anat_musculoskeletal_lever",
        "Musculoskeletal Biomechanical Lever System",
        domain="human_anatomy",
        level=AbstractionLevel.CATEGORICAL,
        properties={
            "bones_count": 206,
            "skeletal_muscles": 600,
            "physics": "class_1_2_3_mechanical_levers",
            "aliases": ["bones", "skeleton", "muscles", "joints", "tendons", "biomechanics", "spine"],
        },
        structural_roles={
            "center": "axial_vertebral_skeleton",
            "orbiters": "appendicular_articulated_limbs",
            "field": "actomyosin_tension_vectors",
        },
        focus=False,
    )

    # -------------------------------------------------------------------------
    # 9. PATHOLOGICAL CASUAL DISRUPTIONS (For Tribrid Clinical/Causal Reasoning)
    # -------------------------------------------------------------------------
    mind.perceive_concept(
        "anat_atherosclerosis",
        "Atherosclerotic Arterial Stenosis",
        domain="human_anatomy",
        level=AbstractionLevel.CATEGORICAL,
        properties={
            "pathology": "intimal_lipid_plaque_calcification",
            "aliases": ["atherosclerosis", "clogged arteries", "arterial plaque", "stenosis", "cholesterol plaque"],
        },
        structural_roles={"amplifier": "chronic_vascular_endothelial_shear_stress"},
        focus=False,
    )

    mind.perceive_concept(
        "anat_myocardial_infarction",
        "Myocardial Infarction (Heart Attack)",
        domain="human_anatomy",
        level=AbstractionLevel.SENSORY,
        properties={
            "symptom": "ischemic_cardiomyocyte_necrosis",
            "aliases": ["heart attack", "myocardial infarction", "cardiac arrest", "chest pain"],
        },
        structural_roles={"collapse": "pump_output_failure"},
        focus=False,
    )

    mind.perceive_concept(
        "anat_cerebral_stroke",
        "Ischemic Cerebral Stroke",
        domain="human_anatomy",
        level=AbstractionLevel.SENSORY,
        properties={
            "symptom": "focal_neurological_deficit",
            "aliases": ["stroke", "brain ischemia", "cerebral infarction", "aneurysm"],
        },
        structural_roles={"collapse": "neuronal_circuit_decapitation"},
        focus=False,
    )

    mind.perceive_concept(
        "anat_pulmonary_edema",
        "Pulmonary Alveolar Fluid Congestion",
        domain="human_anatomy",
        level=AbstractionLevel.SENSORY,
        properties={
            "symptom": "alveolar_fluid_suffocation",
            "aliases": ["pulmonary edema", "fluid in lungs", "congestive suffocation"],
        },
        structural_roles={"collapse": "gas_diffusion_collapse"},
        focus=False,
    )

    # =========================================================================
    # 10. TREE & GRAPH WIRING (Connecting Anatomy to Universal Archetypes)
    # =========================================================================
    # Hierarchical Tree (is_a taxonomy)
    mind.link("anat_heart", "arch_flow_network", "is_a", weight=0.96, is_hierarchical=True)
    mind.link("anat_vascular_tree", "arch_flow_network", "is_a", weight=0.96, is_hierarchical=True)
    mind.link("anat_lungs_alveoli", "arch_flow_network", "is_a", weight=0.92, is_hierarchical=True)
    mind.link("anat_lungs_alveoli", "arch_boundary_defense", "is_a", weight=0.88, is_hierarchical=True)
    mind.link("anat_kidney_nephron", "arch_boundary_defense", "is_a", weight=0.95, is_hierarchical=True)
    mind.link("anat_kidney_nephron", "arch_flow_network", "is_a", weight=0.9, is_hierarchical=True)
    mind.link("anat_central_nervous_system", "arch_orbital_attractor", "is_a", weight=0.88, is_hierarchical=True)
    mind.link("anat_autonomic_nervous_system", "arch_feedback_cascade", "is_a", weight=0.92, is_hierarchical=True)
    mind.link("anat_endocrine_pancreas_adrenal", "arch_feedback_cascade", "is_a", weight=0.93, is_hierarchical=True)
    mind.link("anat_liver_hepatic", "arch_flow_network", "is_a", weight=0.91, is_hierarchical=True)
    mind.link("anat_gastrointestinal", "arch_boundary_defense", "is_a", weight=0.9, is_hierarchical=True)
    mind.link("anat_musculoskeletal_lever", "arch_orbital_attractor", "is_a", weight=0.85, is_hierarchical=True)

    # Organism tree subsumptions
    mind.link("anat_heart", "anat_human_body", "part_of", weight=0.98)
    mind.link("anat_central_nervous_system", "anat_human_body", "part_of", weight=0.98)
    mind.link("anat_lungs_alveoli", "anat_human_body", "part_of", weight=0.98)
    mind.link("anat_kidney_nephron", "anat_human_body", "part_of", weight=0.98)
    mind.link("anat_liver_hepatic", "anat_human_body", "part_of", weight=0.98)

    # Internal Physiological Cross-Talk & Causal Edges
    mind.link("anat_heart", "anat_vascular_tree", "powers", weight=0.98)
    mind.link("anat_vascular_tree", "anat_kidney_nephron", "perfuses", weight=0.95)
    mind.link("anat_vascular_tree", "anat_lungs_alveoli", "exchanges_with", weight=0.95)
    mind.link("anat_vascular_tree", "anat_central_nervous_system", "perfuses", weight=0.95)
    mind.link("anat_autonomic_nervous_system", "anat_heart", "regulates", weight=0.92)
    mind.link("anat_endocrine_pancreas_adrenal", "anat_liver_hepatic", "regulates", weight=0.9)
    mind.link("anat_gastrointestinal", "anat_liver_hepatic", "drains_into", weight=0.95)

    # Pathological Causal Sequences (for Tribrid Abduction & Deduction)
    mind.link("anat_atherosclerosis", "anat_myocardial_infarction", "causes", weight=0.88)
    mind.link("anat_atherosclerosis", "anat_cerebral_stroke", "causes", weight=0.86)
    mind.link("anat_myocardial_infarction", "anat_heart", "inhibits", weight=0.95)
    mind.link("anat_myocardial_infarction", "anat_pulmonary_edema", "causes", weight=0.85)
    mind.link("anat_kidney_nephron", "anat_vascular_tree", "regulates", weight=0.9)

    # =========================================================================
    # 11. CROSS-DOMAIN STRUCTURAL BRIDGES (Human Anatomy <-> Tech / Nature / Space)
    # =========================================================================
    # Kidney Nephron <==> Zero-Trust Cybersecurity & Firewall (Structural Isomorphism)
    mind.link("anat_kidney_nephron", "cyber_zero_trust", "analogous_to", weight=0.92)

    # Vascular Tree <==> River Basin & Distributed Internet Mesh
    mind.link("anat_vascular_tree", "eco_river_basin", "analogous_to", weight=0.95)
    mind.link("anat_vascular_tree", "comp_internet_routing", "analogous_to", weight=0.91)
    mind.link("anat_vascular_tree", "eco_mycelium", "analogous_to", weight=0.93)

    # Central Nervous System <==> Solar System / Atom (Attractor Topology)
    mind.link("anat_central_nervous_system", "astro_solar_system", "analogous_to", weight=0.78)

    # Liver Detoxification <==> Zero-Trust EDR / Sanitation Buffer
    mind.link("anat_liver_hepatic", "cyber_zero_trust", "analogous_to", weight=0.82)

    # Atherosclerosis Plaque Stenosis <==> Internet DDoS Bottleneck / River Dam Siltation
    mind.link("anat_atherosclerosis", "cyber_cascade_halt", "analogous_to", weight=0.84)

    # Heart <==> Water Pump / Core Routing Hub
    mind.link("anat_heart", "eco_river_basin", "analogous_to", weight=0.89)

    # =========================================================================
    # 12. EPISODIC MEDICAL & PHYSIOLOGICAL TRACES
    # =========================================================================
    mind.experience_episode(
        context_cue="Cardiorenal hemodynamic collapse syndrome",
        narrative="Observed how ventricular pump failure cascades into glomerular hypoperfusion, which retains fluid and causes backward pulmonary edema.",
        focal_concepts=["anat_heart", "anat_kidney_nephron", "anat_pulmonary_edema"],
        emotional_valence=-0.6,
        outcomes={"insight": "Mutual organ feedback loops can turn a localized failure into systemic collapse"},
    )

    mind.experience_episode(
        context_cue="Isomorphic branch transport discovered between anatomy and forest hydrology",
        narrative="Human arterial bifurcations follow Murray's law of minimal work, mirroring river deltas and mycelial hyphae.",
        focal_concepts=["anat_vascular_tree", "eco_river_basin", "eco_mycelium"],
        emotional_valence=0.92,
        outcomes={"insight": "Fractal flow networks are universal across biology, geology, and cybernetics"},
    )
    seed_brain_anatomy(mind)


def seed_brain_anatomy(mind: "NoeticMind") -> None:
    """Add detailed brain anatomy and cautious memory/abstraction knowledge."""
    brain_regions = [
        (
            "anat_hippocampus",
            "Hippocampus",
            ["hippocampus", "hippocampal formation", "episodic memory", "spatial memory"],
            "Medial temporal-lobe structure important for forming and retrieving episodic and relational memories; it is not a single permanent store for all memories.",
            {"input": "entorhinal_cortex", "output": "distributed_cortical_networks", "function": "episodic_relational_binding"},
        ),
        (
            "anat_entorhinal_cortex",
            "Entorhinal Cortex",
            ["entorhinal cortex", "entorhinal"],
            "Major interface conveying information between hippocampal circuits and widespread cortical areas; contributes to spatial and contextual representations.",
            {"conduit": "hippocampal_cortical_information", "function": "contextual_spatial_mapping"},
        ),
        (
            "anat_prefrontal_cortex",
            "Prefrontal Cortex",
            ["prefrontal cortex", "prefrontal", "executive function", "working memory"],
            "Frontal cortical networks contribute to working-memory control, planning, decision-making, and flexible goal-directed behavior.",
            {"regulator": "goal_directed_control", "function": "working_memory_and_planning"},
        ),
        (
            "anat_neocortex",
            "Neocortex",
            ["neocortex", "cerebral cortex", "cortical network"],
            "Distributed cortical networks represent and integrate knowledge; long-term memory is distributed and reorganized rather than held in one isolated location.",
            {"network": "distributed_cortical_representations", "function": "knowledge_integration"},
        ),
        (
            "anat_thalamus",
            "Thalamus",
            ["thalamus", "thalamic relay"],
            "Thalamic nuclei relay and integrate many sensory and cognitive signals with cortex; olfaction is a notable exception to a simple all-senses relay model.",
            {"conduit": "selected_thalamocortical_signals", "regulator": "attention_and_state"},
        ),
        (
            "anat_amygdala",
            "Amygdala",
            ["amygdala", "amygdaloid complex", "emotional salience"],
            "A group of medial temporal-lobe nuclei involved in assigning emotional and motivational salience and modulating learning; it is not a standalone store of emotional memories.",
            {"sentinel": "salient_cues", "function": "emotion_and_learning_modulation"},
        ),
        (
            "anat_cerebellum",
            "Cerebellum",
            ["cerebellum", "cerebellar", "motor learning"],
            "Cerebellar circuits support coordination, timing, prediction, and forms of motor learning, with contributions beyond movement.",
            {"comparator": "predicted_and_observed_signals", "function": "timing_and_error_based_learning"},
        ),
        (
            "anat_basal_ganglia",
            "Basal Ganglia",
            ["basal ganglia", "striatal", "habit learning"],
            "Interconnected subcortical nuclei participate in action selection, reinforcement learning, and habit formation.",
            {"selector": "candidate_actions", "function": "reinforcement_and_habit_learning"},
        ),
        (
            "anat_brainstem",
            "Brainstem",
            ["brainstem", "brain stem", "reticular formation"],
            "Brainstem structures support essential autonomic functions and contribute to arousal and sleep-wake regulation.",
            {"regulator": "arousal_and_autonomic_state", "function": "sleep_wake_support"},
        ),
    ]

    mind.perceive_concept(
        "cog_memory_encoding",
        "Memory Encoding and Consolidation",
        domain="cognitive_science",
        level=AbstractionLevel.CATEGORICAL,
        properties={
            "description": "Encoding depends on attention, meaning, prior knowledge, and plasticity; consolidation unfolds across time and systems.",
            "aliases": ["memory encoding", "memory consolidation", "how memories form"],
        },
        structural_roles={"input": "attended_experience", "binding": "relational_structure", "retention": "distributed_plasticity"},
        focus=False,
    )
    mind.perceive_concept(
        "cog_memory_retrieval",
        "Memory Retrieval and Reconstruction",
        domain="cognitive_science",
        level=AbstractionLevel.CATEGORICAL,
        properties={
            "description": "Retrieval uses cues to reactivate distributed representations and can be reconstructive; recall is not a literal video replay.",
            "aliases": ["memory retrieval", "recall", "remembering", "how memory works"],
        },
        structural_roles={"cue": "partial_context", "search": "associative_activation", "reconstruction": "distributed_evidence"},
        focus=False,
    )
    mind.perceive_concept(
        "cog_abstract_reasoning",
        "Abstract Reasoning",
        domain="cognitive_science",
        level=AbstractionLevel.CATEGORICAL,
        properties={
            "description": "Abstract reasoning extracts relations and invariants across examples, then applies them to new situations.",
            "aliases": ["abstract thinking", "abstraction", "abstract reasoning", "generalization"],
        },
        structural_roles={"input": "concrete_examples", "operation": "invariant_extraction", "output": "transferable_schema"},
        focus=False,
    )

    for concept_id, label, aliases, description, roles in brain_regions:
        mind.perceive_concept(
            concept_id,
            label,
            domain="human_anatomy",
            level=AbstractionLevel.SCHEMA,
            properties={"aliases": aliases, "description": description},
            structural_roles=roles,
            focus=False,
        )
        mind.link(concept_id, "anat_central_nervous_system", "part_of", weight=0.97)

    for region_id in (
        "anat_hippocampus",
        "anat_entorhinal_cortex",
        "anat_prefrontal_cortex",
        "anat_neocortex",
        "anat_thalamus",
        "anat_amygdala",
        "anat_cerebellum",
        "anat_basal_ganglia",
    ):
        mind.link(region_id, "anat_human_body", "part_of", weight=0.97)

    mind.link("anat_entorhinal_cortex", "anat_hippocampus", "conveys_to", weight=0.94)
    mind.link("anat_hippocampus", "anat_neocortex", "interacts_with", weight=0.91)
    mind.link("anat_prefrontal_cortex", "anat_hippocampus", "coordinates_with", weight=0.84)
    mind.link("anat_amygdala", "anat_hippocampus", "modulates_learning_with", weight=0.83)
    mind.link("anat_thalamus", "anat_neocortex", "relays_to", weight=0.92)
    mind.link("anat_cerebellum", "anat_basal_ganglia", "interacts_with", weight=0.78)
    mind.link("anat_brainstem", "anat_thalamus", "regulates_state_of", weight=0.8)

    mind.link("anat_hippocampus", "cog_memory_encoding", "supports", weight=0.94)
    mind.link("anat_entorhinal_cortex", "cog_memory_encoding", "supports", weight=0.84)
    mind.link("anat_neocortex", "cog_memory_encoding", "participates_in", weight=0.87)
    mind.link("anat_prefrontal_cortex", "cog_memory_retrieval", "supports", weight=0.84)
    mind.link("anat_hippocampus", "cog_memory_retrieval", "supports", weight=0.92)
    mind.link("anat_neocortex", "cog_memory_retrieval", "participates_in", weight=0.9)
    mind.link("anat_cerebellum", "cog_abstract_reasoning", "contributes_to", weight=0.65)
    mind.link("cog_memory_retrieval", "cog_abstract_reasoning", "provides_examples_for", weight=0.82)
    mind.link("cog_memory_encoding", "cog_memory_retrieval", "enables", weight=0.88)

    mind.link("anat_hippocampus", "arch_flow_network", "is_a", weight=0.72, is_hierarchical=True)
    mind.link("anat_prefrontal_cortex", "arch_feedback_cascade", "is_a", weight=0.72, is_hierarchical=True)
    mind.link("cog_memory_retrieval", "comp_internet_routing", "analogous_to", weight=0.72)
    mind.link("cog_memory_retrieval", "anat_hippocampus", "uses_cues_and_associations", weight=0.8)
    if not any(ep.context_cue == "Brain memory systems and retrieval" for ep in mind.memory.episodes):
        # Keep the seed episode from Hebbian-wiring unrelated concepts in working memory.
        mind.memory.record_episode(
            context_cue="Brain memory systems and retrieval",
            narrative=_BRAIN_MEMORY_DOCUMENT,
            focal_concepts=[
                "anat_hippocampus",
                "anat_entorhinal_cortex",
                "anat_prefrontal_cortex",
                "anat_neocortex",
                "cog_memory_retrieval",
                "cog_abstract_reasoning",
            ],
            emotional_valence=0.6,
            outcomes={"insight": "Memory and abstraction emerge from interacting, distributed systems rather than one storage site"},
        )

    index_brain_memory_document(mind)
