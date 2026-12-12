"""
Omni-Domain Cognitive Knowledge Seed.

Expands NoeticMind across Genetics & Molecular Biology,
Urban Infrastructure & Civil Systems, and Epistemic Philosophy,
cross-wiring deep analogies across all existing domains.
"""

from typing import TYPE_CHECKING
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


def seed_omni_knowledge(mind: "NoeticMind") -> None:
    """Add Genetics, Urban Infrastructure, and Philosophy to the cognitive lattice."""

    # =========================================================================
    # 1. GENETICS & MOLECULAR BIOLOGY
    # =========================================================================
    mind.perceive_concept(
        "gen_dna_code",
        "DNA Genetic Code & Transcription",
        domain="genetics",
        level=AbstractionLevel.SCHEMA,
        properties={
            "base_pairs": "A-T, G-C",
            "storage_density": "215_petabytes_per_gram",
            "aliases": ["dna", "genes", "genetic code", "genome", "rna", "transcription", "chromosomes"],
        },
        structural_roles={
            "source": "nuclear_dna_archive",
            "conduits": "messenger_rna_transcripts",
            "regulator": "epigenetic_promoter_methylation",
            "sink": "ribosomal_protein_synthesis",
        },
        focus=False,
    )

    mind.perceive_concept(
        "gen_crispr_repair",
        "CRISPR-Cas9 Molecular Defense & Repair",
        domain="genetics",
        level=AbstractionLevel.CATEGORICAL,
        properties={
            "mechanism": "guide_rna_endonuclease_cleavage",
            "aliases": ["crispr", "gene editing", "cas9", "genetic repair", "mutation fix"],
        },
        structural_roles={
            "perimeter": "guide_rna_homology_scanner",
            "sentinel": "pam_motif_sensor",
            "effector": "endonuclease_double_strand_cutter",
            "archive": "crispr_spacer_array",
        },
        focus=False,
    )

    mind.perceive_concept(
        "gen_mutation_cascade",
        "Oncogenic DNA Mutation Cascade",
        domain="genetics",
        level=AbstractionLevel.SENSORY,
        properties={
            "symptom": "unregulated_cellular_hyperplasia",
            "aliases": ["mutation", "cancer", "tumor", "dna damage", "malignancy"],
        },
        structural_roles={
            "trigger": "mutagenic_radiation_or_chemical",
            "amplifier": "oncogene_amplification_loop",
            "damper": "tumor_suppressor_p53",
            "collapse": "metastatic_tissue_takeover",
        },
        focus=False,
    )

    # =========================================================================
    # 2. URBAN INFRASTRUCTURE & CIVIL SYSTEMS
    # =========================================================================
    mind.perceive_concept(
        "urb_power_grid",
        "Metropolitan Electrical Power Grid",
        domain="urban_engineering",
        level=AbstractionLevel.SCHEMA,
        properties={
            "frequency_hz": 60,
            "architecture": "synchronous_alternating_mesh",
            "aliases": ["power grid", "electricity", "blackout", "substation", "transformers", "grid"],
        },
        structural_roles={
            "source": "central_power_generators",
            "conduits": "high_voltage_transmission_lines",
            "regulator": "substation_step_down_transformers",
            "sink": "metropolitan_load_centers",
        },
        focus=False,
    )

    mind.perceive_concept(
        "urb_traffic_arteries",
        "Urban Highway & Arterial Traffic Mesh",
        domain="urban_engineering",
        level=AbstractionLevel.SCHEMA,
        properties={
            "flow_dynamics": "non_linear_shockwave_traffic_waves",
            "aliases": ["traffic", "highway", "roads", "gridlock", "congestion", "freeway", "bottleneck"],
        },
        structural_roles={
            "source": "residential_suburban_commuters",
            "conduits": "multi_lane_arterial_expressways",
            "regulator": "adaptive_timed_traffic_signals",
            "sink": "central_business_district_parking",
        },
        focus=False,
    )

    mind.perceive_concept(
        "urb_water_aqueduct",
        "Municipal Water Distribution & Sewerage",
        domain="urban_engineering",
        level=AbstractionLevel.SCHEMA,
        properties={
            "flow_mechanics": "gravity_and_hydrostatic_pressure",
            "aliases": ["water supply", "aqueduct", "sewage", "pipes", "plumbing", "water main"],
        },
        structural_roles={
            "source": "elevated_mountain_reservoir",
            "conduits": "pressurized_water_mains",
            "regulator": "pressure_reducing_valves",
            "sink": "household_taps_and_hydrants",
        },
        focus=False,
    )

    # =========================================================================
    # 3. PHILOSOPHY & EPISTEMOLOGY
    # =========================================================================
    mind.perceive_concept(
        "phil_ship_of_theseus",
        "Ship of Theseus (Dynamic Structural Invariance)",
        domain="philosophy",
        level=AbstractionLevel.ARCHETYPE,
        properties={
            "paradox": "identity_persists_while_all_matter_is_replaced",
            "aliases": ["ship of theseus", "identity", "continuity", "persistence", "change", "essence"],
        },
        structural_roles={
            "source": "incoming_fresh_timbers",
            "conduits": "maintenance_rebuilding_process",
            "regulator": "structural_blueprint_continuity",
            "sink": "retired_decayed_timbers",
        },
        focus=False,
    )

    mind.perceive_concept(
        "phil_dialectic",
        "Hegelian Dialectical Synthesis",
        domain="philosophy",
        level=AbstractionLevel.ARCHETYPE,
        properties={
            "logic": "thesis_antithesis_synthesis",
            "aliases": ["dialectic", "hegel", "thesis antithesis", "polarity", "philosophical synthesis"],
        },
        structural_roles={
            "trigger": "established_thesis_stagnation",
            "amplifier": "opposing_antithesis_negation",
            "damper": "higher_order_conceptual_reconciliation",
            "collapse": "dogmatic_polarization_stalemate",
        },
        focus=False,
    )

    # =========================================================================
    # 4. TAXONOMIC & ARCHETYPAL LINKS (Tree Wiring)
    # =========================================================================
    mind.link("gen_dna_code", "arch_flow_network", "is_a", weight=0.94, is_hierarchical=True)
    mind.link("gen_crispr_repair", "arch_boundary_defense", "is_a", weight=0.96, is_hierarchical=True)
    mind.link("gen_mutation_cascade", "arch_feedback_cascade", "is_a", weight=0.93, is_hierarchical=True)

    mind.link("urb_power_grid", "arch_flow_network", "is_a", weight=0.95, is_hierarchical=True)
    mind.link("urb_traffic_arteries", "arch_flow_network", "is_a", weight=0.93, is_hierarchical=True)
    mind.link("urb_water_aqueduct", "arch_flow_network", "is_a", weight=0.95, is_hierarchical=True)

    # =========================================================================
    # 5. DEEP CROSS-DOMAIN LATERAL BRIDGES (Connecting Everything!)
    # =========================================================================
    # Genetics <==> Computing & Software
    mind.link("gen_dna_code", "comp_genetic_algo", "analogous_to", weight=0.95)
    mind.link("gen_crispr_repair", "cyber_zero_trust", "analogous_to", weight=0.92)

    # Urban Power Grid <==> Human Vascular Tree & Heart
    mind.link("urb_power_grid", "anat_vascular_tree", "analogous_to", weight=0.93)
    mind.link("urb_power_grid", "comp_internet_routing", "analogous_to", weight=0.91)

    # Traffic Gridlock <==> Atherosclerosis & Network Alert Freeze
    mind.link("urb_traffic_arteries", "anat_atherosclerosis", "analogous_to", weight=0.94)
    mind.link("urb_traffic_arteries", "cyber_cascade_halt", "analogous_to", weight=0.91)

    # Municipal Water Aqueduct <==> River Basin & Bloodstream
    mind.link("urb_water_aqueduct", "eco_river_basin", "analogous_to", weight=0.96)
    mind.link("urb_water_aqueduct", "anat_vascular_tree", "analogous_to", weight=0.92)

    # Ship of Theseus <==> Neural Plasticity & Human Body Identity
    mind.link("phil_ship_of_theseus", "neuro_plasticity", "analogous_to", weight=0.92)
    mind.link("phil_ship_of_theseus", "anat_human_body", "analogous_to", weight=0.95)

    # Dialectic Synthesis <==> Autonomic Antagonism & Immune Balance
    mind.link("phil_dialectic", "anat_autonomic_nervous_system", "analogous_to", weight=0.94)
    mind.link("phil_dialectic", "bio_immune_system", "analogous_to", weight=0.88)

    # =========================================================================
    # 6. OMNI-DOMAIN EPISODIC REASONING TRACES
    # =========================================================================
    mind.experience_episode(
        context_cue="Traffic bottlenecks mirror arterial stenosis physics",
        narrative="A highway lane closure creates non-linear phantom traffic jams identically to how an atherosclerotic plaque produces turbulent shear and upstream pressure spikes.",
        focal_concepts=["urb_traffic_arteries", "anat_atherosclerosis", "arch_flow_network"],
        emotional_valence=0.88,
        outcomes={"insight": "Flow impedance laws are invariant across blood, vehicles, and data packets"},
    )

    mind.experience_episode(
        context_cue="The Living Ship of Theseus in human cellular biology",
        narrative="Every red blood cell dies within 120 days and intestinal lining turns over weekly, yet human consciousness and anatomical identity endure through structural invariance.",
        focal_concepts=["phil_ship_of_theseus", "anat_human_body", "neuro_plasticity"],
        emotional_valence=0.95,
        outcomes={"insight": "Identity resides in the dynamic relational graph, not the substrate atoms"},
    )
