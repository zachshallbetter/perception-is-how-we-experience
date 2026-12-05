# Artifact Map

Status: **Conceptual**

This index assigns every imported external concept artifact to an explicit lane so nothing is left as an implicit source of truth.

## Lane Meanings

- **Concept library**: normalized into `reference/future-concepts/`
- **Patent track**: captured under `paper/patents/`
- **Discarded artifact**: retained only as input history because the file is malformed, redundant, or not useful enough to normalize directly

## General Tower Semantics / Architecture

- `sensory_perceiver_general_towers.html`
  - Concept library: [towers-and-modality-semantics.md](towers-and-modality-semantics.md)
- `sensory_perceiver_distinct_towers.svg`
  - Concept library: [towers-and-modality-semantics.md](towers-and-modality-semantics.md)
- `sensory_perceiver_correct_modalities.svg`
  - Concept library: [towers-and-modality-semantics.md](towers-and-modality-semantics.md)
- `sensory_perceiver_transformer_style.svg`
  - Concept library: [towers-and-modality-semantics.md](towers-and-modality-semantics.md)
- `sensory_perceiver_architecture.svg`
  - Concept library: [towers-and-modality-semantics.md](towers-and-modality-semantics.md)
- `perceiver_io_specification.py`
  - Concept library: [towers-and-modality-semantics.md](towers-and-modality-semantics.md)

## Replay-Path Understanding

- `replay_data_flow_interactive.html`
  - Concept library: [replay-through-towers.md](replay-through-towers.md)
  - Patent track adjacency: [patent-candidate-perception-to-action-loops.md](../../paper/patents/patent-candidate-perception-to-action-loops.md)

## Fusion / Integration

- `early_fusion_vs_towers_analysis.html`
  - Concept library: [early-fusion-vs-towers.md](early-fusion-vs-towers.md)
- `multimodal_tower_integration.html`
  - Concept library: [early-fusion-vs-towers.md](early-fusion-vs-towers.md)
- `multimodal_integration.html`
  - Concept library: [live-perception-to-action-loops.md](live-perception-to-action-loops.md)

## Live Operation / Synchronization / Scaling

- `async_sensor_synchronization.html`
  - Concept library: [async-sensor-synchronization.md](async-sensor-synchronization.md)
  - Patent track adjacency: [patent-candidate-async-multimodal-synchronization.md](../../paper/patents/patent-candidate-async-multimodal-synchronization.md)
- `dynamic_modality_composition.py`
  - Concept library: [dynamic-modality-composition.md](dynamic-modality-composition.md)
  - Patent track adjacency: [patent-candidate-dynamic-modality-composition.md](../../paper/patents/patent-candidate-dynamic-modality-composition.md)
- `hierarchical_6_modality_perceiver.py`
  - Concept library: [hierarchical-modality-grouping.md](hierarchical-modality-grouping.md)
  - Patent track adjacency: [patent-candidate-hierarchical-modality-grouping.md](../../paper/patents/patent-candidate-hierarchical-modality-grouping.md)
- `scaling_many_modalities.html`
  - Concept library: [hierarchical-modality-grouping.md](hierarchical-modality-grouping.md)
- `modality_selection_framework.html`
  - Concept library: [modality-selection-and-importance.md](modality-selection-and-importance.md)
- `modality_importance_analysis.py`
  - Concept library: [modality-selection-and-importance.md](modality-selection-and-importance.md)
  - Patent track adjacency: [patent-candidate-modality-importance-runtime-explanation.md](../../paper/patents/patent-candidate-modality-importance-runtime-explanation.md)

## Domain Patterns

- `security_camera_tower_design.html`
  - Concept library: [domain-patterns/security-monitoring.md](domain-patterns/security-monitoring.md)
- `camera_tower_sketch.py`
  - Concept library: [domain-patterns/security-monitoring.md](domain-patterns/security-monitoring.md)
- `thermal_camera_addition.html`
  - Concept library: [domain-patterns/security-monitoring.md](domain-patterns/security-monitoring.md)
- `concert_audio_perceiver.html`
  - Concept library: [domain-patterns/live-audio-and-visualization.md](domain-patterns/live-audio-and-visualization.md)
- `percussion_tower_onset_detection.py`
  - Concept library: [domain-patterns/live-audio-and-visualization.md](domain-patterns/live-audio-and-visualization.md)
- `concert_realtime_lighting_sync.py`
  - Concept library: [domain-patterns/live-audio-and-visualization.md](domain-patterns/live-audio-and-visualization.md)
  - Patent track adjacency: [patent-candidate-perception-to-action-loops.md](../../paper/patents/patent-candidate-perception-to-action-loops.md)
- `realtime_music_visualization.py`
  - Concept library: [domain-patterns/live-audio-and-visualization.md](domain-patterns/live-audio-and-visualization.md)
  - Patent track adjacency: [patent-candidate-perception-to-action-loops.md](../../paper/patents/patent-candidate-perception-to-action-loops.md)

## Discarded Artifact

- `security_camera_tower_design_1.html`
  - Status: **Discarded artifact**
  - Reason: file content is an error response rather than a usable concept artifact.
