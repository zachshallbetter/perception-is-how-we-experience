# Async Sensor Synchronization

**Status**
- Label: **Conceptual**
- Relation to current repo: live schema and synchronizer support a stricter live-window contract
- Evidence status: implementation scaffold exists; domain-specific live sync policies are not yet promoted
- Patent relevance: medium to high

## Concept

A live perception system needs deterministic synchronization across modalities with different clocks, latencies, and missing-data patterns.

## Why It Matters

Without an explicit sync layer, multimodal inference is just consuming drift and pretending it is aligned.

## Relation to Current Repo

Implemented today:
- strict live schema
- structured live windows
- valid-mask-aware inference boundary

Not implemented today:
- domain-specific live buffering and low-latency synchronization policies for concrete deployments

## Source Artifacts

- `async_sensor_synchronization.html`
- [docs/live-deployment-architecture.md](../../docs/live-deployment-architecture.md)
