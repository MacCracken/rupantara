# 0004 — The modern-block leaves: attn11's forms, with checkpoint parameters as arguments

**Status**: Accepted
**Date**: 2026-12-15

## Context

attn11 1.18.1 trains the llama-class block: RMSNorm, RoPE, the SwiGLU MLP, an untied
head, QK-norm and an attention output gate. Each is gradient-checked, and its cached
decode is bit-identical to its batch forward. anukūlana's llama import (its 1.8.x) needs
those forward pieces in rupantara, and attn11 filed the request
(`docs/development/issues/2026-12-12-attn11-modern-block-forward-leaves.md`).

Three things make this a real choice:

- **Parity.** rupantara's correctness gate is bit-identity with attn11 (ADR 0002). For
  attn11 to re-fold onto these pieces, as it did for LayerNorm, GELU and the attention
  core, rupantara's code has to round the way attn11's does.
- **Checkpoints vary where attn11 does not.** attn11 fixes the RMSNorm eps at 1e-5 and
  the RoPE base at 10000. Real checkpoints use 1e-5 or 1e-6, and a base of 10000
  (llama 2) or 500000 (llama 3).
- **The config descriptor is a fixed `i64[8]`**, and anukūlana allocates exactly 64 bytes
  for it (`2026-11-09-anukulana-uses-29-layout-helpers.md`). The fields that would select
  these pieces from a config belong to 0.7.x's extensible-config decision, not to a patch
  release.

## Decision

**rupantara 0.6.2 adds the modern-block pieces as leaf kernels: attn11's arithmetic
verbatim, with each checkpoint-dependent constant taken as an argument.**

- **The leaves.** `ru_rms_fwd`, `ru_rope_fwd`, `ru_swiglu_fwd`, `ru_sigmoid_fwd` and
  `ru_attn_gate_fwd`. QK-norm is `ru_rms_fwd` over head rows, and the untied head is
  `ru_head_fwd` given the head matrix, so neither needs a kernel of its own.
- **Arguments, not constants.** The RMSNorm eps and the RoPE base are f64 arguments.
  `ru_rms_eps()` and `ru_rope_base()` return attn11's values, built the way attn11 builds
  them, so attn11's results are reproduced bit for bit.
- **RoPE rotates the interleaved pairs** `(2k, 2k+1)` of each head, Meta's original form
  and attn11's. An importer of a Hugging Face checkpoint, stored for the half-split
  ("rotate_half") form, permutes the Wq and Wk output rows to match. rupantara keeps
  attn11's portable trig, a Maclaurin series plus binary powering, so the rotation is
  the same on x86_64 and aarch64, and position `m` gets the same bits in a batch call and
  a decode call.
- **Leaves only.** No model entry selects them yet. `ru_attn_fwd` still rejects
  `pos_kind = 1`. The descriptor fields (norm kind and eps, position kind and RoPE base,
  MLP kind, untied head, QK-norm, gate) and the layout of the new parameters are 0.7.x's
  extensible-config decision, which the issue's field list now feeds.
- **The oracle is attn11's code.** `tests/reference.cyr` carries attn11 1.18.1's
  functions verbatim (`_a11_*`). `tests/tcyr/modern.tcyr` and fuzz property P8 hold each
  leaf to them bit for bit. The golden gate pins the leaves' bits on both targets.

## Consequences

- **Positive:**
  - attn11 can re-fold these pieces onto rupantara, one at a time, with its parity test
    as the gate, before any descriptor work.
  - A consumer can compose a llama-class block from leaves today.
  - eps and the base can be set per checkpoint, which attn11's fixed values could not do.
- **Negative:**
  - Until 0.7.x there is no one-call llama forward, and no decode entry that runs one.
  - The surface grows by five public functions before the freeze. Each is additive, and
    follows the leaf contract of ADR 0003.
  - RoPE's binary powering lets a rotated pair's squared length drift by about
    4.3e-16 × m, relative. That is 5.7e-11 at m = 131071. It is attn11's construction,
    kept for the bits.
- **Neutral:**
  - The importer owns the RoPE permutation. Verify the GGUF ordering before relying on it.
  - The bias question (keep zeroed slots for RMSNorm's beta and the SwiGLU biases, or drop
    them from the layout) stays with 0.7.x's layout decision. The SwiGLU leaf already
    accepts 0 for any bias.

## Alternatives considered

- **Wait for the 0.7.x descriptor, then land leaves and entries together.** Rejected: it
  holds back attn11's re-fold, which needs only the leaves, behind a decision that also
  has to settle anukūlana's 64-byte config.
- **Grow the descriptor in 0.6.2.** Rejected: anukūlana's frozen 1.x API takes a
  caller-allocated 64-byte `cfg`, so a larger required descriptor would overrun it. The
  growth path is 0.7.x's to choose.
- **Fix eps and the base at attn11's values.** Rejected: llama 3 (base 500000) and
  1e-6-eps checkpoints could not be imported.
- **The half-split RoPE form.** Rejected for now: attn11, the parity source, rotates
  interleaved pairs. Taking the half-split form would leave rupantara without an oracle,
  and the importer would permute anyway for checkpoints stored the other way.
- **Standard-library sin, cos and pow for the rotation.** Rejected: aarch64 has no native
  trig, and a builtin would not reproduce attn11's bits.
