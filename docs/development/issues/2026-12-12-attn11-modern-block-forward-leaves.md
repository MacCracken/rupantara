# attn11 1.18.1 has the modern block (RMSNorm, QK-norm, gated attention, SwiGLU, an untied head): the forward pieces rupantara would extract, and the descriptor fields 0.7.x should reserve for them

**Status:** 🟢 **RUPANTARA'S SIDE DONE** (2026-12-15).
- **0.6.2:** the leaves.
- **0.7.0:** the descriptor fields and the model entries.
  - ADR 0005 is Accepted.
  - The forward is bit-identical to attn11 1.18.1's `model_forward`.
- **attn11's re-fold and parity test: done** (2026-12-15, attn11 1.18.2, its bite 2a.8). See
  *attn11's side* at the end.
- **anukūlana's llama import: done** (anukūlana 1.8.0).

See *Resolution* and *Resolution, continued* at the end.
**Placement:** the descriptor fields belong to **0.7.x** ("An extensible config"). The leaves can land
after 1.0, additively, as the backlog's "Architecture breadth" already plans.
**Filed:** 2026-12-12, from attn11 (roadmap #2a, bite 2a.7). The same issue is filed in attn11 as
`docs/development/issues/2026-12-12-rupantara-modern-block-forward-leaves.md`.
**Severity:** Medium for the descriptor (a choice the 1.0 freeze would otherwise lock), Low for the
leaves.
**Affects:** rupantara 0.6.1's config descriptor (`ru_cfg_init`, a fixed `i64[8]`) and every
forward entry that would read the new fields. The source is attn11 1.18.1 at cyrius 6.7.18.

## Why now

The agnosticos ML/AI field review (2026-12-12, `agnosticos/docs/development/ml-landscape-review.md`,
§4.2 and §7) puts llama-architecture import on the path: **attn11 proves the block, rupantara
extracts its forward, anukūlana imports llama on rupantara** (anukūlana's 1.8.x). attn11 now has all
five pieces, gradient-checked, with the cached decode bit-identical to the batch forward. rupantara's
backlog lists RoPE, RMSNorm, SwiGLU and an untied head as demand-gated, "ported from attn11 where
attn11 has it". That demand now exists.

The one part that cannot wait for demand is the descriptor. If 0.7.x does not reserve the fields,
adding them after 1.0 means a descriptor change under the freeze.

## Measured value at attn11's size

From attn11's experiments X050–X052 (52 K parameters, d_model 32, held-out bits/byte, 3 seeds):

| Piece | Adam | Muon | Step cost |
|---|---:|---:|---:|
| RMSNorm | −0.05 % | −0.23 % | within noise |
| QK-norm | +0.32 % | +0.33 % | within noise |
| gated attention | −1.09 % | −1.18 % | +5.2 % |
| SwiGLU | +0.61 % | +1.05 % | −7.4 % |
| untied head | −2.74 % | −2.61 % | within noise |
| all five | −6.81 % | −3.37 % | +0.2 % |

These say what helps attn11 at 52 K parameters. They do not decide what rupantara extracts: an
importer needs whatever forward the checkpoint was trained with.

## The pieces, in the order an import needs them

### 1. RMSNorm (llama, Qwen, OLMo, Mistral — every llama-class model)

- **Form:** `y = x · rstd · gamma`, `rstd = 1/sqrt(mean(x²) + eps)`, no mean subtraction, no beta.
- **attn11:** `rms_fwd(x, gamma, y, rstd, M, C)` in `src/ops.cyr`, eps fixed at 1e-5. It replaces
  LayerNorm at all three sites (before attention, before the MLP, and the final norm).
- **For rupantara:** a leaf `ru_rms_fwd` beside `ru_ln_fwd`.
  - **Descriptor:** the norm kind, and **eps as a field**. Checkpoints differ (1e-5 and 1e-6 are both
    common), and attn11's fixed 1e-5 would not import every model.
  - **Layout:** attn11 keeps LayerNorm's beta slots, zeroed and without a gradient, so the layout
    did not move. An importer can write zeros there, but a frozen layout could instead drop them
    under RMSNorm. That is a 0.7.x call.

### 2. RoPE (llama and nearly every model since)

Already reserved: `pos_kind = 1` in `ru_attn_fwd`, rejected today. attn11 has it (`rope_apply_fwd`,
`src/attn.cyr`).
- **Convention:** attn11 rotates the **interleaved** pairs (2k, 2k+1) in each head, Meta's original
  form. Hugging Face llama checkpoints store Wq and Wk permuted for the half-split ("rotate_half")
  form. rupantara picks one, and anukūlana's importer permutes to match. Verify the GGUF ordering
  separately before relying on it.
- **Base:** attn11 fixes θ at 10000 (`ROPE_BASE`). llama 3 uses 500000, and llama 3.1 adds a
  frequency scaling. **The base belongs in the descriptor**, and the scaling is worth a reserved
  slot.
- **Bit-identity:** attn11 computes cos/sin from a Maclaurin series and binary exponentiation, so
  position m gives the same bits in the batch and cached paths, and on aarch64 (no native trig).
  rupantara's parity gate against attn11 should keep that construction.

### 3. The SwiGLU MLP (llama, Qwen, Mistral)

- **Form:** `W2 · (silu(x W1 + b1) ⊙ (x W3 + b3)) + b2`, with `silu(z) = z · σ(z)` and a two-branch
  stable sigmoid (`sigmoid1`).
- **attn11:** `swiglu_fwd(x, W1, b1, W3, b3, W2, b2, fc, up, h, out, M, C, F)` in `src/ops.cyr`,
  hidden width `F = ⌊8C/3⌋` (`_mlp_F`).
  - W1 and W2 sit in the dense MLP slots at width F.
  - W3 and b3 ride the block's appended "modern tail".
- **For rupantara:**
  - **Descriptor:** the MLP kind. F is already a field. Imported models set F from the checkpoint
    (llama 3 8B: 14336), not from 8C/3.
  - **Biases:** llama has none; attn11 keeps b1, b2 and b3 (zero at init). The same zeros-or-drop
    call as RMSNorm's beta, plus `attn_bias = 0` (which the descriptor already has) for Wq/Wk/Wv/Wo.

### 4. An untied LM head (llama 2, llama 3 8B and larger; the small Llama 3.2 and Qwen models tie)

- **attn11:** a separate V × C matrix right after the final norm's bias, ahead of every region a
  checkpoint does not carry (`_o_head`, `P_head`). The head forward is unchanged: it takes the head
  matrix instead of the token embedding.
- **For rupantara:** the smallest change of the five. `ru_head_fwd` / `ru_head_fwd_row` already take
  the matrix as an argument, so it is a descriptor flag plus a layout offset (`V × C` after `lnf_b`).

### 5. QK-norm (Qwen3, OLMo 2; not llama)

- **Form in attn11:** an RMSNorm over each head's query and key vectors, with one gain per head
  dimension shared by every head (2 × hd parameters), **before RoPE**. This is Qwen3's form. OLMo 2
  normalizes the full query and key projections instead; check both modeling files before porting.
- **attn11:** inside `attn_fwd_m` / `attn_fwd_row_m` (`src/attn.cyr`), active when the gain
  pointers are non-zero; the gains lead the modern tail (`_o_qgain`, `_o_kgain`).
- **For rupantara:** a descriptor flag (and the form, if both are wanted). Not needed for llama.

### 6. Gated attention (no llama-class checkpoint uses it)

- **Form:** each head's output times `σ(x W_g)` elementwise, before W_o, with x the block's normed
  input; W_g is C × C with no bias (arXiv 2505.06708).
- **attn11:** inside `attn_fwd_m` / `attn_fwd_row_m`, active when `Wg` is non-zero; W_g follows the
  QK-norm gains in the tail (`_o_gate`).
- **For rupantara:** lowest priority. Extract when an import needs it. Reserving a flag is cheap.

## attn11's layout, for the parity gate

Every new parameter is appended, so attn11's GPT-2 offsets (which rupantara's layout matches since
the re-fold) do not move:
- **Per block,** after the attention-bias region (`_o_tail`): the QK-norm gains (2 × hd), then W_g
  (C × C), then W3 (C × F) and b3 (F), each present only under its flag (`_mtail_w`).
- **After the final norm:** the untied head (V × C).
- **Checkpoint:** attn11's v9 records the five flags as a bitmask at slot [24] (`MB_RMS` 1, `MB_QKN`
  2, `MB_GATE` 4, `MB_SWIGLU` 8, `MB_UNTIED` 16).

rupantara does not have to copy this layout. An importer only needs rupantara's own documented one.
For the parity gate it is easiest if rupantara's offsets equal attn11's when the same pieces are on,
as with the GPT-2 block.

## What done looks like

1. **0.7.x:** the descriptor reserves fields for the norm kind and eps, the position kind, the RoPE
   base (and a scaling slot), the MLP kind, the untied head, QK-norm and the gate, with 0 meaning
   the GPT-2 default. The biases question (zeros or drop) is decided and recorded.
2. **When an import needs them:** `ru_rms_fwd`, RoPE at `pos_kind = 1`, a SwiGLU MLP, the untied
   head and, later, QK-norm and the gate. Each comes with its single-row decode form, bit-identical
   to the batch forward.
3. **Parity:** attn11 re-folds each piece onto the rupantara leaf, as with the GPT-2 block. Its
   whole forward stays bit-identical with each flag on, and its gradient-check suite stays green in
   one binary.
4. **Then anukūlana** imports a llama-class checkpoint on rupantara (its 1.8.x).

## Reproduce the source behaviour

```sh
cd attn11
cyrius build src/main.cyr build/attn11
./build/attn11 --steps 200 --norm rms --qk-norm --attn-gate --mlp swiglu --untied-head --pos-kind rope
cyrius test   # 1437 checks; test_kv_untied and test_kv_swiglu pin the cached decode, all five flags on
```

## Resolution (rupantara 0.6.2, partial)

The decision is [ADR 0004](../../adr/0004-modern-block-leaves.md). Against *What done looks like*:

1. **The descriptor (0.7.x): placed, not done.** The roadmap's extensible-config item now reserves
   these fields, with 0 meaning the GPT-2 default:
   - the norm kind and eps;
   - the position kind, the RoPE base and a scaling slot;
   - the MLP kind, the untied head, QK-norm (and its form) and the gate.

   It also carries the biases decision (zeros or drop) and anukūlana's constraints: slots 0–7 fixed,
   a 64-byte caller `cfg`, so the growth must be additive. It was not changed in 0.6.2, because a
   larger descriptor would overrun anukūlana's 64-byte `cfg`.
2. **The leaves: done.** Each is attn11's arithmetic verbatim. Each constant a checkpoint varies is
   an argument whose default reproduces attn11.
   - **`ru_rms_fwd(x, gamma, y, rstd, M, C, eps)`:** eps is an argument; `ru_rms_eps()` gives
     attn11's 1e-5. `rstd` may be 0.
   - **`ru_rope_fwd(X, rows, pos0, width, nh, base)`:**
     - It rotates the interleaved pairs, attn11's convention. The importer permutes Hugging Face
       Wq/Wk.
     - The base is an argument; `ru_rope_base()` gives 10000.
     - attn11's series-and-powering trig is kept, so the rotation is bit-identical on x86_64 and
       aarch64, and a decode row equals its batch row.
   - **`ru_swiglu_fwd(x, W1, b1, W3, b3, W2, b2, fc, up, h, y, M, C, F)`:** any bias may be 0.
   - **`ru_attn_gate_fwd(x, Wg, gs, concat, cpre, M, C)` and `ru_sigmoid_fwd`:** `cpre` is
     optional.
   - **QK-norm** is `ru_rms_fwd` over `(T·nh, hd)` head rows. **The untied head** is `ru_head_fwd`
     given the head matrix.
   - **Single-row decode forms:** every leaf is row-wise, or takes an absolute `pos0`. The `modern`
     suite checks each row form against its batch row.

   No model entry selects them yet; that waits for (1). `ru_attn_fwd` still rejects `pos_kind = 1`.
3. **Parity: rupantara's side done, attn11's pending.** `tests/reference.cyr` carries attn11
   1.18.1's `rms_fwd`, `sigmoid1`, `swiglu_fwd`, the RoPE functions and the gate branch verbatim
   (`_a11_*`).
   - `tests/tcyr/modern.tcyr` (30 assertions) and fuzz P8 hold each leaf to them, bit for bit.
   - The golden gate pins their bits on both targets (three appended cases).
   - attn11's re-fold, its whole forward and gradient checks on the leaves, is attn11's step.
     `state.md` lists it.
4. **anukūlana's llama import** (its 1.8.x) is cross-repo, after (1).

**One accuracy note** from porting: the binary powering lets a rotated pair's squared length drift
by about 4.3e-16 × m, relative. That is 1.7e-12 at m = 4000 and 5.7e-11 at m = 131071. It is
attn11's construction, documented in `src/rope.cyr` and `docs/api.md`.

## Resolution, continued (rupantara 0.7.0)

1. **The descriptor: done** ([ADR 0005](../../adr/0005-extensible-config-descriptor.md),
   Accepted).
   - **The form:** an opt-in 24-slot form (`ru_cfg_slots()`, `ru_cfg_init_ext` and six setters)
     behind a marker in slot 7. The 8-slot descriptor and anukūlana's 64-byte `cfg` are
     untouched.
   - **The fields,** every 0 the GPT-2 default:
     - the norm kind and eps (as N, for 1/N);
     - the position kind, the RoPE base, and a reserved scaling slot (llama 3.1);
     - the MLP kind and the untied head;
     - QK-norm: value 1 is Qwen3's and attn11's per-head form, value 2 is reserved for OLMo 2's;
     - the gate;
     - slots 17–23, reserved.
   - **The biases question is decided: keep them.** RMSNorm's beta slots and the SwiGLU biases
     stay, zeros for llama, as in attn11.
   - **The new parameters are appended as attn11 appends them,** with one difference: **RoPE
     drops `pos_emb`**, which attn11 keeps allocated and unread. That table is T·C parameters,
     268M for Llama 3.2 1B at its full context.
2. **The entries: done.** `ru_model_fwd(_s)`, `ru_model_fwd_n(_s)`, `ru_model_fwd_row(_s)` and
   `ru_block_fwd` run any mix of the pieces.
   - The scratch and KV cache are unchanged.
   - The single-row decode is bit-identical to the batch forward.
   - `ru_attn_fwd` still rejects `pos_kind = 1`, because the standalone entry has no base
     argument.
3. **Parity: rupantara's side done.** `tests/tcyr/arch.tcyr` and fuzz P10 hold the forward to
   `_a11_model_fwd_m`, bit for bit, in 8 fixed and 20,000 random configurations.
   - That oracle is attn11 1.18.1's `model_forward` composed from attn11's own pieces in attn11's
     own layout. The weights are repacked around `pos_emb` under RoPE.
   - The forward also matches an independent naive forward within 1e-9.
   - **attn11's step:** add modern configs to `test_rupantara_parity`, with the same repack.
4. **anukūlana's llama import:** unblocked on rupantara's side. Its importer allocates
   `ru_cfg_slots()` i64, permutes Hugging Face Wq/Wk rows for interleaved RoPE, and writes zeros
   into the bias slots.

## attn11's side (2026-12-15)

attn11 declares rupantara **0.7.1** (its 1.18.2, bite 2a.8), and its modern-block CPU forward runs
`ru_rms_fwd`, `ru_swiglu_fwd`, `ru_attn_gate_fwd` and `ru_rope_fwd`. Its backward stays local.

- **attn11's outputs:** byte-identical to 1.18.1, with and without the flags (a 72-artifact golden
  comparison against the 1.18.1 binary).
- **attn11's suite:** 1453 on x86_64 and 1446 on aarch64.
- **The parity test (step 3 above):** `test_rupantara_parity` runs 8 modern configurations, the
  same 8 as `arch`'s `test_vs_attn11`. It holds `ru_model_fwd` on an extended descriptor to
  attn11's own `model_forward`, bit for bit. The weights are attn11's real `g_params`, set to a
  fixed pattern, and under RoPE the copy skips `pos_emb`. That makes it an external check on the
  `_a11_model_fwd_m` oracle's layout as well as on the arithmetic.

Record: attn11 `docs/development/issues/2026-12-12-rupantara-modern-block-forward-leaves.md`,
*Resolution*.
