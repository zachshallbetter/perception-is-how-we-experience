# Towers and Modality Semantics

**Status**
- Label: **Conceptual**
- Relation to current repo: [core.py](../../src/models/core.py) already implements modality-specific towers through one `PerceiverTower` family with modality-specific configuration
- Evidence status: indirectly supported by the completed synthetic sensor ladder and the replay-centric continual-learning results
- Patent relevance: medium

## Concept

A tower is a modality-specific encoder that preserves the semantic structure of one modality before shared cross-modal fusion.

## Why It Matters

Different modalities have different structure:

- vision has spatial and temporal structure
- audio has time-frequency structure
- wearables and telemetry have temporal and state-transition structure
- ambient or room streams may be sparse contextual signals
- tactile/contact signals often have fast local event structure
- chemical or olfactory-style signals often have slower contextual composition structure

Treating them as one generic input stream too early risks destroying exactly the structure the model should learn.

This is one instance of a broader repository pattern captured in [distinction-and-separation.md](distinction-and-separation.md): preserve important distinctions early, integrate later, and only collapse structure when the model has already extracted the semantics that make those distinctions useful.

The useful operational question is therefore not just “how many sensors do we have?” It is:

- which signals share the same physical mechanism,
- which carry different nuisance structure,
- and which deserve separate representation before fusion?

## Where It Applies

- security and monitoring
- healthcare and wearables
- robotics
- smart home and IoT
- audio-visual systems

## Relation to Current Repo

Implemented today:
- separate towers exist conceptually and structurally in [core.py](../../src/models/core.py)
- modality identity is preserved at the runtime boundary through [mime_cases.py](../../src/runtime/mime_cases.py)

Not implemented today:
- fully different internal tower classes per modality family
- domain-specific live camera/audio/thermal tower stacks

## Source Artifacts

- `sensory_perceiver_general_towers.html`
- `sensory_perceiver_distinct_towers.svg`
- `sensory_perceiver_architecture.svg`
- `reference/sensor-types/Sensor References.md` (local reference, not committed)
