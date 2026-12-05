# Future Concepts

This directory is the non-canonical concept library for Sensory Perceiver.

It exists to capture reusable architecture patterns, domain examples, and invention candidates **without** promoting them into the current paper claim surface.

Authority boundary:
- Canonical paper claims live under [paper/sections](../../paper/sections).
- Code-aligned operational guidance lives under [docs](../../docs).
- This directory is for **Conceptual** and **future-use** material only.
- Patent-oriented derivatives belong under [paper/patents](../../paper/patents).
- Cross-lane verification of concept truth levels lives under [docs/concept-verification-audit.md](../../docs/concept-verification-audit.md).

## Labeling Rule

Use these labels consistently:

- **Implemented**: exists in the current repo code path
- **Evidenced**: backed by packaged results or completed reports
- **Conceptual**: design idea or architecture pattern not yet promoted
- **Patent candidate**: novelty-oriented idea tracked separately
- **Blocked / open problem**: not runnable, not fully defined, or not yet evidence-ready

## Current Concept Map

- [artifact-map.md](artifact-map.md)
- [distinction-and-separation.md](distinction-and-separation.md)
  - current best synthesis lens for why the strongest results seem to work
- [sensory-modality-framework.md](sensory-modality-framework.md)
  - structural taxonomy for thinking about modality families and future tower splits
- [towers-and-modality-semantics.md](towers-and-modality-semantics.md)
- [early-fusion-vs-towers.md](early-fusion-vs-towers.md)
- [replay-through-towers.md](replay-through-towers.md)
- [hierarchical-modality-grouping.md](hierarchical-modality-grouping.md)
- [dynamic-modality-composition.md](dynamic-modality-composition.md)
- [async-sensor-synchronization.md](async-sensor-synchronization.md)
- [modality-selection-and-importance.md](modality-selection-and-importance.md)
- [live-perception-to-action-loops.md](live-perception-to-action-loops.md)
- [domain-patterns/security-monitoring.md](domain-patterns/security-monitoring.md)
- [domain-patterns/healthcare-wearables.md](domain-patterns/healthcare-wearables.md)
- [domain-patterns/robotics.md](domain-patterns/robotics.md)
- [domain-patterns/smart-home.md](domain-patterns/smart-home.md)
- [domain-patterns/live-audio-and-visualization.md](domain-patterns/live-audio-and-visualization.md)

## Source Artifact Policy

The concept notes in this directory may draw from external artifacts such as:

- `security_camera_tower_design.html`
- `replay_data_flow_interactive.html`
- `early_fusion_vs_towers_analysis.html`
- `async_sensor_synchronization.html`
- `hierarchical_6_modality_perceiver.py`
- `dynamic_modality_composition.py`
- `concert_audio_perceiver.html`
- `perceiver_io_specification.py`

Those artifacts are idea sources, not canonical paper evidence.

## New Artifact Intake Workflow

When a new external artifact arrives:

1. add it to [artifact-map.md](artifact-map.md)
2. assign it to exactly one primary lane:
   - concept library
   - patent track
   - discarded artifact
3. normalize the useful ideas into a concept note or patent note
4. do not mention it in the canonical paper unless it later becomes both:
   - **Implemented**
   - **Evidenced**

## Promotion Rule

A concept may move from this directory into the canonical paper only when it is both:

1. **Implemented** enough to be described honestly in the current repo, and
2. **Evidenced** by artifact-backed results or completed reports.
