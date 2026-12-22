# 0007 — The allocating model entries stay, as a documented one-shot convenience

**Status**: Accepted
**Date**: 2026-12-15

## Context

`ru_model_fwd`, `ru_model_fwd_n` and `ru_model_fwd_row` allocate their scratch on every
call. They allocate with rosnet's `t_alloc`, a bump allocator that never frees, so a
loop over them grows the heap without bound:
- **Decode:** 106.5 MB over 1,000 decode steps at GPT-2 widths (0.5.2 audit).
- **Forward:** about 0.1 GiB per `ru_model_fwd` call at GPT-2-small and T = 1024.

Each has a caller-scratch twin (`_s`) that allocates nothing and gives the same bits.

The roadmap asked 0.7.x to decide before the freeze: keep the allocating entries as a
documented convenience, or deprecate them in favour of the `_s` entries.

Both consumers call the allocating entries, and in the way they are meant for:

- **anukūlana** runs `ru_model_fwd_n` once per comparison in its CLI (`src/main.cyr`) and
  its fidelity oracle (`src/oracle.cyr`), and `ru_model_fwd` / `ru_model_fwd_n` in its
  suites. Its decode loop already uses `ru_model_fwd_row_s` with one scratch block.
- **attn11** runs `ru_model_fwd` once per configuration in `test_rupantara_parity`.

## Decision

**Keep all three allocating entries in the 1.x surface, unchanged, as the one-shot
convenience. Document that, and the per-call heap cost, as their contract.**

- **Their contract:** one call, one allocation of exactly what the `_s` twin's caller
  would allocate (`_ru_model_scratch_n(cfg, n)` or `ru_decode_scratch_count(cfg)`),
  never freed. They give the same bits as the `_s` twin, and the same validation and
  return codes.
- **The guidance**, in `docs/api.md` and on each entry: use them for a single call, a
  test or a one-off comparison. In any loop (generation, evaluation over many windows,
  serving) allocate one scratch block and call the `_s` entry.
- **No deprecation, no warning, no behaviour change.** The heap cost is the allocator's
  model, the one rosnet's own allocating kernels share across the ecosystem. It is not
  a defect in these entries.

## Consequences

- **Positive:**
  - Neither consumer has to migrate. The simplest call stays simple: no sizing
    function, no scratch pointer.
  - The `_s` entries remain the documented path for anything repeated.
- **Negative:**
  - The footgun stays in the frozen surface: a loop over an allocating entry still leaks.
    The docs say so, and the `_s` twin sits next to each.
- **Neutral:**
  - If rosnet ever ships a freeing allocator, these entries could free their block
    before returning, with no signature change. That is additive.

## Alternatives considered

- **Deprecate them through 1.x.** Rejected:
  - Both consumers use them correctly, in one-shot calls, and would have to change for
    nothing.
  - A deprecation with no removal date only adds noise.
- **Remove them before 1.0.** Rejected for the same reason, and because the `_s`
  entries make every caller learn the scratch sizing for a single call.
- **Cache a grow-only scratch block in a module global.** Rejected:
  - It makes the entries non-reentrant and gives the forward global state, which
    rupantara does not have (`SECURITY.md`).
  - Two models of different sizes would still fight over one block.
- **Free the block before returning.** Not possible: rosnet's bump allocator has no free.

## Clarifications (2026-12-21, the freeze review)

- **`ru_model_fwd_n` allocates what `n` rows need,** which is less than the count its `_s`
  twin documents (`ru_model_scratch_count`, sized for `T`). The other two allocate exactly
  their twin's count.
- **An allocating entry can end the process.** rosnet's `t_alloc` exits when memory runs
  out, and for any single request over 2 GiB (cyrius's per-allocation cap), however much
  memory is free.
