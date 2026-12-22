---
name: Feature request
about: Suggest a new model architecture, kernel optimization, or API improvement
title: "[Feature]: "
labels: enhancement
---

## Motivation
Describe the problem or use case this feature addresses.

## Proposed Design
Describe the proposed behavior, CLI flags, environment variables, or kernel changes.

## Portability Impact
Does this change affect:
- [ ] Generic `.loom` kernels (`gfx1201`, `gfx11-generic`, `gfx942` / Wave32 & Wave64)
- [ ] Architecture-specific `*_gfx12.loom` kernels (must stay isolated)
- [ ] Existing decode/prefill paths (must preserve non-destructive fallback)

## Alternatives Considered
Any alternative approaches or trade-offs you considered.
