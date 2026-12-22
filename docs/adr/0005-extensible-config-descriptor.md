# 0005 — An extensible config descriptor: an opt-in 24-slot form behind a marker in slot 7

**Status**: Accepted
**Date**: 2026-12-15

## Context

The config descriptor is a caller-owned `i64[8]`: V, C, T, nh, nkv, NL, F, attn_bias.
It describes the GPT-2 block and nothing else. The llama-class block needs more:
- **The fields:** the norm kind and eps, the position kind and RoPE base, the MLP kind,
  an untied head, QK-norm and the attention gate.
- **Who asked:** attn11 1.18.1 has all of them, and anukūlana's llama import (its 1.8.x)
  needs them. The issue is
  `docs/development/issues/2026-12-12-attn11-modern-block-forward-leaves.md`.
- **Why now:** 0.6.2 ported the leaves. The descriptor is what 1.0 freezes, so how it
  grows has to be decided before then.

Two constraints from anukūlana
(`docs/development/issues/2026-11-09-anukulana-uses-29-layout-helpers.md`):

- **Its frozen 1.x API takes a caller-allocated 64-byte `cfg`**
  (`anuk_gpt2_import(path, nh, T_run, cfg)` and its siblings). A descriptor that every
  entry reads past 64 bytes would read past its buffers. A larger required size would be
  a 2.0 change for anukūlana.
- **It stores slots 0–7 in every checkpoint**, as an F64 `[8]` tensor in that order. So
  those slots must keep their meaning, and their values must survive a round trip
  through f64.

rupantara is handed a bare pointer, so the descriptor itself has to say how long it is.

## Decision

**The descriptor has two forms. The 8-slot one is unchanged. The 24-slot one is opt-in:
it is marked by a magic value added into slot 7, and every new field's 0 means the
GPT-2 default.**

- **Plain:** 8 slots (64 bytes), from `ru_cfg_init`, exactly as before. rupantara never
  reads past byte 64 of it.
- **Extended:** `ru_cfg_slots()` = 24 slots (192 bytes), from `ru_cfg_init_ext`.
  - It writes slots 0–7 and adds the marker `0x5255434600` (`"RUCF" << 8`) into
    slot 7 over attn_bias, then zeroes slots 8–23.
  - Setters fill the fields: `ru_cfg_set_norm`, `ru_cfg_set_pos`, `ru_cfg_set_mlp`,
    `ru_cfg_set_head`, `ru_cfg_set_qk_norm`, `ru_cfg_set_attn_gate`.

  | Slot | Field | 0 means |
  |---|---|---|
  | 8 | norm kind: 0 LayerNorm, 1 RMSNorm | LayerNorm |
  | 9 | N, for eps = 1/N | 100000 (1e-5) |
  | 10 | position kind: 0 learned, 1 RoPE | learned |
  | 11 | RoPE base (an integer) | 10000 |
  | 12 | RoPE scaling | none; other values reserved for llama 3.1's, rejected today |
  | 13 | MLP kind: 0 GELU, 1 SwiGLU | GELU |
  | 14 | head kind: 0 tied, 1 untied | tied |
  | 15 | QK-norm: 0 none, 1 RMSNorm per head, one shared gain (Qwen3, attn11) | none |
  | 16 | attention gate: 0 none, 1 `sigmoid(x Wg)` per element (attn11) | none |
  | 17–23 | reserved | must be 0 |

- **Defaults are the GPT-2 block, bit for bit.** An extended descriptor with slots 8–23
  zero has the plain descriptor's layout and bits.
- **Every value is an integer below 2^53.**
  - eps is stored as N, for 1/N, and the RoPE base as an integer. 1/N reproduces
    attn11's `f64_div(f64_from(1), f64_from(100000))` bit for bit, and every common eps
    (1e-5, 1e-6) is of that form.
  - The marker is below 2^53 too, so a whole descriptor round-trips through f64.
- **The readers and setters protect a plain descriptor.**
  - A reader returns the default for every slot past 7 of a plain descriptor, without
    reading past its 64 bytes.
  - A setter refuses a plain descriptor with `RU_ERR_CFG` and writes nothing.
  - `ru_cfg_bias` reads slot 7's low bit.
- **`ru_cfg_check` validates the extended slots** (ADR 0003): each kind 0 or 1; eps and
  base non-negative; the RoPE fields 0 without RoPE; an even head dim with it; no RoPE
  scaling yet; the reserved slots 0. A slot 7 that is neither 0/1 nor the marker plus
  0/1 stays `RU_ERR_CFG`, so the malformed attn_bias values 2–6 are rejected as before.
- **The layout** (in `docs/api.md`) appends each new piece:
  - **Per block,** after the attention biases: the QK-norm gains (2·hd), Wg (C·C), then
    W3 (C·F) and b3 (F).
  - **After `lnf_b`:** the untied head (V·C).
  - **Biases are kept.** RMSNorm's beta slots and SwiGLU's three biases stay, so a
    llama import writes zeros there. That is attn11's choice, and the cost is
    3C + 2F per block, plus C for `lnf_b`.
  - **One difference from attn11: RoPE drops `pos_emb`.** attn11 keeps the T·C table
    allocated and unread. For an imported model that is pure waste: for Llama 3.2 1B
    at its full context, 268M parameters, 2.1 GB in f64. The parity test repacks by
    skipping that region.
- **The model entries run the modern block.** `ru_model_fwd(_s)`, `ru_model_fwd_n(_s)`,
  `ru_model_fwd_row(_s)` and `ru_block_fwd` select each piece from the descriptor, with
  the same scratch sizes as before.

## Consequences

- **Positive:**
  - Additive for every consumer. anukūlana's 64-byte descriptors, and every
    checkpoint holding 8 slots, mean what they meant.
  - A consumer that wants the modern block allocates `ru_cfg_slots()` i64.
  - The llama-class forward and decode run on rupantara. `tests/tcyr/arch.tcyr` holds
    them to attn11 1.18.1's `model_forward`, composed from its own pieces in its own
    layout, bit for bit (`_a11_model_fwd_m`). It also holds them to an independent
    naive forward within 1e-9.
  - Seven reserved slots, plus the reserved values in slot 12, let post-1.0 pieces land
    without a new form.
- **Negative:**
  - **The marker is in-band.** A caller who writes the marker into a 64-byte buffer makes
    `ru_cfg_check` read past it. The value is chosen so that no small or accidental
    attn_bias reaches it, and only `ru_cfg_init_ext` writes it.
  - **Two forms to document and test** instead of one.
  - **The parity test repacks under RoPE** instead of passing attn11's `g_params`
    directly.
- **Neutral:**
  - Reaching more than 24 slots after 1.0 would need a second marker value. `ru_cfg_slots()`
    already tells a consumer what to allocate.
  - OLMo 2's QK-norm form (full projection) is reserved as value 2 of slot 15, not
    implemented.

## Alternatives considered

- **A larger required descriptor.** Rejected: it overruns anukūlana's 64-byte `cfg`,
  which is a 2.0 change for it.
- **A separate extension block passed to new entry points.** Rejected: it doubles every
  model entry (`ru_model_fwd_x`, `_x_s`, `_n_x`, …) and every sizing function, for the
  same information.
- **A pointer to an extension block stored in slot 7.** Rejected: a pointer means nothing
  once anukūlana writes the descriptor to a checkpoint, and it does not survive f64.
- **A plain flag bit in slot 7** (say, bit 1). Rejected: attn_bias = 2 or 3, a plausible
  mistake that `ru_cfg_check` rejects today, would then read 128 bytes past a 64-byte
  buffer. The fuzz harness writes exactly those values.
- **eps and the base as raw f64 bit patterns.** Rejected: they would not survive
  anukūlana's f64 checkpoint field. Integer N and an integer base cover every
  checkpoint in view.
- **Keep `pos_emb` under RoPE**, which would make attn11's layout identical. Rejected:
  it costs T·C parameters per imported model, while the parity test can repack for
  free.

## Clarifications (2026-12-21, the freeze review)

- **`ru_cfg_slots()` returns 24 throughout 1.x.** The neutral consequence above could be
  read as letting it grow. A larger form would have a second marker value and its own init
  and size functions, because a consumer stores these slots in files and compares them.
- **The marker cannot be written or cancelled through a field.** `ru_cfg_init` stores an
  `attn_bias` that carries the marker as 2, and `ru_cfg_init_ext` stores any `attn_bias`
  other than 0 or 1 as 2. `ru_cfg_check` rejects both. Through 0.8.0 the first made a
  64-byte descriptor read as the 192-byte form, and the second could turn an extended
  descriptor into a valid plain one.
- **The 2^53 bound is enforced** by `ru_cfg_check`, for every slot.
