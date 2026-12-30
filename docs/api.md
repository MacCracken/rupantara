# rupantara API (1.1.0)

The transformer **forward**: f64, CPU, pure Cyrius. Consumers import
`dist/rupantara.cyr` through `[deps.rupantara]` and must also declare
`[deps.rosnet]` (rupantara calls rosnet's `linear_fwd`, `t_alloc` and `t_zero`).
**Frozen since 1.0.0:** this surface is the 1.x promise in
[`STABILITY.md`](../STABILITY.md). `linear_fwd_gpu` is outside it.

## Conventions

- **Buffers** are untyped addresses of f64 (8 bytes each) or i64 (token ids,
  the config). **Sizes** are element counts, not bytes.
- **Matrices** are row-major. `linear_fwd(x, W, b, y, M, K, N)` computes
  `y(M,N) = x(M,K) @ W(K,N) + b`.
- **Return values** are `0` on success. The validated entries (below) return a
  negative code instead, before writing anything.
- **Buffer sizes** are written after the name: `mean(M)` holds `M` elements and
  `fc(M,F)` holds `M * F`.
- **Overlap:** an output or scratch buffer must not overlap an input, the
  descriptor or another buffer of the same call, except where a function's row
  says it may.
- **During a call** the descriptor, the parameters and the token ids must not
  change. They are checked once and then read again.

## Errors and validation

| Code | Function | Meaning |
|---|---|---|
| `0` | `RU_OK()` | success |
| `-1` | `RU_ERR_CFG()` | a malformed or 0 config (see `ru_cfg_check`) or a shape the kernels cannot index |
| `-2` | `RU_ERR_TOKEN()` | a token id outside `[0, V)` |
| `-3` | `RU_ERR_POS()` | a decode position outside `[0, T)`, or a run length `n > T` |
| `-4` | `RU_ERR_ARG()` | an unsupported option, a run length `n < 1`, or a 0 pointer other than `cfg` |

**Validated entries** check their arguments and return a code with every
output untouched (the KV cache included) on failure. They are `ru_model_fwd`,
`ru_model_fwd_s`, `ru_model_fwd_n`, `ru_model_fwd_n_s`, `ru_model_fwd_last_s`,
`ru_model_fwd_row`, `ru_model_fwd_row_s`, `ru_model_fwd_row_kv_s`, `ru_attn_fwd`, `ru_argmax`, and the sizing functions.
When a call has more than one fault, which code comes back is not promised.

**Leaf kernels** take dims and buffers on trust, as rosnet's kernels do. They
run no checks, so the inner loops pay nothing. They are `ru_ln_fwd`,
`ru_gelu_fwd`, `ru_gelu_fwd_t`, `ru_attn_core_fwd`, `ru_attn_core_fwd_row`,
`ru_attn_fwd_row`, `ru_mlp_fwd`, `ru_embed_fwd`, `ru_head_fwd_row`,
`ru_head_fwd`, `ru_softmax_fwd`, `ru_block_fwd`, `linear_fwd_gpu`, and the
modern-block leaves (`ru_rms_fwd`, `ru_rope_fwd`, `ru_swiglu_fwd`,
`ru_sigmoid_fwd`, `ru_attn_gate_fwd`). A caller that builds its own forward from
these should run `ru_cfg_check` once first.

## The config

The descriptor is a caller-owned i64 array in one of two forms
([ADR 0005](adr/0005-extensible-config-descriptor.md)).

**Plain: 8 slots, 64 bytes, the GPT-2 block.**
`ru_cfg_init(cfg, V, C, T, nh, nkv, NL, F, attn_bias)` fills it: vocabulary,
width, context (window length), query heads, K/V heads, layers, MLP hidden
width, and 0/1 for attention biases. It stores the values as given, except that an
`attn_bias` carrying the extended marker is stored as 2, which `ru_cfg_check`
rejects. A field read from a file therefore cannot turn a 64-byte descriptor into
the extended form. rupantara
never reads past byte 64 of a plain descriptor. anukūlana stores these 8 slots
in every checkpoint (an F64 `[8]` tensor named `"cfg"`), and its frozen 1.x API
takes a caller-allocated 64-byte `cfg`. `tests/tcyr/layout.tcyr` checks the
order and that nothing is written past byte 64.

**Extended: `ru_cfg_slots()` = 24 slots, 192 bytes, any block** (0.7.0).
`ru_cfg_init_ext(cfg, V, C, T, nh, nkv, NL, F, attn_bias)` writes slots 0–7,
adds a marker into slot 7, and zeroes slots 8–23. The setters then choose the
block's pieces. Every 0 is the GPT-2 default, so an extended descriptor left at
its defaults is the plain one's model, with the same layout and bits.

| Slot | Field | Values | Setter |
|---|---|---|---|
| 8 | norm kind | 0 LayerNorm, 1 RMSNorm | `ru_cfg_set_norm(cfg, kind, eps_inv)` |
| 9 | norm eps | `N`, for eps = 1/N; 0 means 100000 (1e-5) | (the same) |
| 10 | position kind | 0 learned absolute, 1 RoPE | `ru_cfg_set_pos(cfg, kind, base, scaling)` |
| 11 | RoPE base | an integer; 0 means 10000 (llama 3: 500000) | (the same) |
| 12 | RoPE scaling | 0 only (reserved for llama 3.1's) | (the same) |
| 13 | MLP kind | 0 GELU, 1 SwiGLU | `ru_cfg_set_mlp(cfg, kind)` |
| 14 | head kind | 0 tied to `tok_emb`, 1 untied | `ru_cfg_set_head(cfg, kind)` |
| 15 | QK-norm | 0 none, 1 RMSNorm per head with one shared gain (Qwen3's form) | `ru_cfg_set_qk_norm(cfg, kind)` |
| 16 | attention gate | 0 none, 1 `sigmoid(x Wg)` per element | `ru_cfg_set_attn_gate(cfg, kind)` |
| 17–23 | reserved | 0 | |

- **The eps applies to every norm** of the model (the block norms, the final norm and
  QK-norm). It is built as 1/N, so N = 100000 gives attn11's and `ru_ln_fwd`'s 1e-5 bit
  for bit.
- **Every value is an integer below 2^53**, the marker included, so a descriptor stored
  as f64 reads back exactly. `ru_cfg_check` enforces it.
- **`ru_cfg_slots()` is 24 throughout 1.x.** A larger form would come with its own init
  and size functions.
- **`ru_cfg_init_ext` stores an `attn_bias` other than 0 or 1 as 2,** which
  `ru_cfg_check` rejects. The setters refuse that descriptor too, so check it, or the
  setters' return codes.
- **The setters store the value as given.** `ru_cfg_check` judges it, and every model
  entry runs that check.
- **The setters refuse a plain descriptor:** they return `RU_ERR_CFG` and write nothing,
  because its 64 bytes end at slot 7. The readers return the default for every slot
  past 7 of a plain descriptor, without reading past it.
- **A llama-class model:**

  ```
  var cfg = t_alloc(ru_cfg_slots());
  ru_cfg_init_ext(cfg, V, C, T, nh, nkv, NL, F, 0);   # no attention biases
  ru_cfg_set_norm(cfg, 1, 100000);                     # RMSNorm, eps 1e-5
  ru_cfg_set_pos(cfg, 1, 500000, 0);                   # RoPE, base 500000
  ru_cfg_set_mlp(cfg, 1);                              # SwiGLU
  ru_cfg_set_head(cfg, 1);                             # untied head
  ```

`ru_cfg_check(cfg)` returns 0 or `RU_ERR_CFG`. It requires:

- `cfg` is not 0 (the readers and `ru_cfg_ext` trust it, and do not check)
- `V, C, T, nh, nkv, F >= 1` and `NL >= 0`, each below 2^53
- `C % nh == 0` (whole heads; `hd = C / nh`)
- `nh % nkv == 0` (whole GQA groups; `nkv == nh` is MHA, `nkv == 1` is MQA)
- slot 7 is `attn_bias`, 0 or 1, or `attn_bias` plus the extended marker
- for an extended descriptor, whose buffer must hold `ru_cfg_slots()` i64:
  - each kind is 0 or 1, and eps and base are in `[0, 2^53)`;
  - the RoPE fields are 0 without RoPE;
  - under RoPE, the head dim is even and the scaling is 0;
  - the reserved slots are 0
- every buffer the config sizes stays within 2^56 elements, so no count or
  byte offset can wrap an i64

Query head `h` reads K/V head `h / (nh / nkv)`.

## Sizing

Each function returns an element count, or `RU_ERR_CFG` (-1) for a config
`ru_cfg_check` rejects. Passing -1 to `t_alloc` fails loudly ("invalid size").

| Function | Buffer |
|---|---|
| `ru_params_count(cfg)` | the packed parameters |
| `ru_model_scratch_count(cfg)` | scratch for `ru_model_fwd_s`, and for `ru_model_fwd_n_s` and `ru_model_fwd_last_s` at any `n <= T` |
| `ru_decode_kv_count(cfg)` | the KV cache: `2 * NL * T * Ckv`, with `Ckv = nkv * hd` |
| `ru_decode_scratch_count(cfg)` | scratch for `ru_model_fwd_row_s` and `ru_model_fwd_row_kv_s` |
| `ru_attn_arena_size(T, C, nh, nkv)` | the arena for `ru_attn_fwd` |

The caller also owns the outputs: `logits` and `probs` hold `(T, V)` for the
batch forward, `(n, V)` for a run of `n` tokens, and `(V)` for one decode step and
for `ru_model_fwd_last_s`.

**The model scratch holds no attention probabilities** (0.6.0). The model
forward runs each (head, query row) pair through one reused T-element
probability row instead of an `nh·T·T` buffer, which it never read again. At
GPT-2-small widths (C = 768, 12 heads, F = 3072) the scratch is 0.106 GiB at
T = 1024, 0.42 GiB at T = 4096 and 0.84 GiB at T = 8192, against 0.20, 1.92 and
6.84 GiB through 0.5.3. The outputs are bit-identical. `ru_attn_fwd`,
`ru_attn_core_fwd` and `ru_block_fwd` still fill their full `Pc`, because
attn11's backward reads it.

## The forward

| Function | What it does |
|---|---|
| `ru_model_fwd(cfg, params, tokens, logits, probs)` | `tokens(T)` → `logits(T,V)`, and `probs(T,V)` unless `probs` is 0. **Allocates** its scratch on every call (see below). |
| `ru_model_fwd_s(cfg, params, tokens, logits, probs, scratch)` | The same on caller scratch, with no allocation. Bit-identical. |
| `ru_model_fwd_n(cfg, params, tokens, n, logits, probs)` | The first `n` positions only, `1 <= n <= T`: `tokens(n)` → `logits(n,V)`, and `probs(n,V)` unless `probs` is 0. Rows bit-identical to `ru_model_fwd`'s. **Allocates** scratch for `n` rows. (0.6.0) |
| `ru_model_fwd_n_s(cfg, params, tokens, n, logits, probs, scratch)` | The same on caller scratch (`ru_model_scratch_count`, enough for any `n`). Bit-identical. (0.6.0) |
| `ru_model_fwd_last_s(cfg, params, tokens, n, logits, scratch)` | `tokens(n)` → `logits(V)`: row `n-1` of `ru_model_fwd_n_s`, bit-identical, without computing the rows before it. The same scratch and codes. For its probabilities, pass the row to `ru_softmax_fwd` with `M = 1`. (1.1.0) |
| `ru_model_fwd_row(cfg, params, tok, pos, kv, logits)` | One decode step: `tok` at position `pos` reads the KV cache for `0..pos-1`, appends its own K/V, and writes `logits(V)`. **Allocates**. |
| `ru_model_fwd_row_s(cfg, params, tok, pos, kv, logits, scratch)` | The same on caller scratch. Bit-identical. |
| `ru_model_fwd_row_kv_s(cfg, params, tok, pos, kv, scratch)` | The decode step without logits: appends the token's K/V, bit-identical to `ru_model_fwd_row_s`'s, and writes nothing else outside `scratch`. For every prompt token but the last. (1.1.0) |
| `ru_argmax(logits, V)` | Greedy next token. A tie goes to the lowest index. A NaN past index 0 never wins, and a NaN at index 0 stays the answer. Returns `RU_ERR_ARG` for `V < 1` or a 0 pointer. |

**Use the `_s` entries in loops.** The allocating entries are the one-shot
convenience, and they stay in the 1.x surface as that
([ADR 0007](adr/0007-allocating-entries-stay.md)). They give the same bits and
codes as their `_s` twins. `ru_model_fwd` and `ru_model_fwd_row` allocate the
count their twin's sizing function returns, and `ru_model_fwd_n` only what `n` rows
need. rosnet's allocator is a bump allocator and never frees.
`ru_model_fwd_row` leaves its scratch behind on every token: measured, 106.5 MB of heap over 1,000 decode steps at GPT-2 widths (C = 768,
F = 3072), against 0 bytes for `ru_model_fwd_row_s`. Allocate one scratch block
and one KV cache, and reuse them for the whole sequence. The scratch needs no
clearing: every slot is written before it is read.

**When an allocation fails, the process exits.** rosnet's `t_alloc` prints a
message and exits when memory runs out, and also for any single request over
2 GiB, cyrius's per-allocation cap, however much memory is free. A valid config
can need more: at C = 768, F = 3072 and nkv = nh the model scratch passes 2 GiB above
T = 19,408.
For one that does, map the block yourself and call the `_s` entry, which allocates
nothing.

**Decode.** Feed positions `0, 1, …, T-1` in order. Row `pos` of
`ru_model_fwd` and the cached step at `pos` are bit-identical. A position at or
past `T` returns `RU_ERR_POS`. Through 0.5.1 it wrote past the KV cache.

**Feeding a prompt.** Only the last prompt token's logits are read, so feed the
others with `ru_model_fwd_row_kv_s` (1.1.0):

```
var pos = 0;
while (rc == RU_OK() && pos < n - 1) {
    rc = ru_model_fwd_row_kv_s(cfg, params, load64(ids + pos * 8), pos, kv, scratch);
    pos = pos + 1;
}
if (rc == RU_OK()) { rc = ru_model_fwd_row_s(cfg, params, load64(ids + pos * 8), pos, kv, logits, scratch); }
```

The cache and every later logit are the ones `ru_model_fwd_row_s` alone would give,
bit for bit. The step skips the final norm, the head and everything in the last
block after its K and V. A 128-token prompt at GPT-2-small's sizes takes half the
time ([`benchmarks.md`](benchmarks.md)). To score a whole window instead, with no
cache to keep, call `ru_model_fwd_last_s`: it needs one row of logits, not `n`.

Neither has an allocating twin, because both are made for loops.

**Prompts shorter than T.** Call `ru_model_fwd_n(_s)` with the prompt length
`n`. It runs positions `0..n-1` only, writes `n` rows, and reads and checks only
the first `n` ids. Its rows are bit-identical to rows `0..n-1` of
`ru_model_fwd` over the same tokens padded to `T` with any valid ids, because
attention is causal. One parameter buffer, laid out for the context `T` (the
`pos_emb` rows), serves every run length, so there is no need to repack it per
length. Through 0.5.3 the only way was to pad the window and pay for all `T`
rows.

## Packed parameter layout

Offsets are in elements:

```
[ tok_emb (V*C) ][ pos_emb (T*C) ][ block_0 ] … [ block_{NL-1} ][ lnf_g (C) ][ lnf_b (C) ][ head (V*C) ]
block: ln1_g(C) ln1_b(C) Wq(C*C) Wk(C*Ckv) Wv(C*Ckv) Wo(C*C)
       ln2_g(C) ln2_b(C) Wfc(C*F) bfc(F) Wproj(F*C) bproj(C)
       [ bq(C) bk(Ckv) bv(Ckv) bo(C) ]        <- only when attn_bias == 1
       [ qgain(hd) kgain(hd) ]                 <- only under QK-norm
       [ Wg(C*C) ]                             <- only under the attention gate
       [ W3(C*F) b3(F) ]                       <- only under SwiGLU
```

- **`pos_emb` exists only under learned positions;** RoPE drops it.
- **`head` exists only when untied.** A tied head is `tok_emb`:
  `logits = norm_f(x) @ tok_emb^T`.
- **SwiGLU:** `Wfc`/`bfc` are W1/b1 and `Wproj`/`bproj` are W2/b2:
  `y = (silu(x W1 + b1) ⊙ (x W3 + b3)) W2 + b2`.
- **RMSNorm:** the `ln1_b`, `ln2_b` and `lnf_b` slots stay, unread. A llama
  import writes zeros there and in SwiGLU's biases, which llama does not have.
- **The GPT-2 block is byte-identical to attn11's MHA/dense layout.** With
  modern pieces on, the layout is attn11 1.18.1's, except that attn11 keeps
  `pos_emb` under RoPE (allocated and unread). A parity test repacks by
  skipping that region.

**Layout helpers.** An importer that fills the buffer locates each field with
the helpers below. Since 0.7.0 they have public `ru_` names
([ADR 0006](adr/0006-public-layout-names.md)). The 0.6 underscore names are
aliases of them, kept through 1.x. The public name is the old one without its
underscore and in lowercase, because cyrlint requires snake_case of a public
name: `_cfg_V` is `ru_cfg_v`, `_cfg_Ckv` is `ru_cfg_ckv`, `_ru_o_Wq` is
`ru_o_wq`, `_p_lnfg` is `ru_p_lnfg`. The exceptions: `_bq` is `ru_p_bq` (and
`_bk`, `_bv`, `_bo`), `_ru_blk` is `ru_blk_size`, and `_ru_blk_base` is
`ru_blk_base`.

**anukūlana calls only the public names** since its 1.7.0. Its releases through
1.6.x call 29 of the underscore names
(`docs/development/issues/2026-11-09-anukulana-uses-29-layout-helpers.md`), which
is why the aliases stay. `tests/tcyr/layout.tcyr` calls each of the 29 by name and
holds its value to the layout above, so a rename or a moved field fails
`make test`. It also holds each public name to its alias.

- **Config readers:** `ru_cfg_v`, `ru_cfg_c`, `ru_cfg_t`, `ru_cfg_nh`,
  `ru_cfg_nkv`, `ru_cfg_nl`, `ru_cfg_f`, `ru_cfg_bias`, `ru_cfg_ckv`; and for the
  extended slots `ru_cfg_ext` (1 when extended), `ru_cfg_norm_kind`,
  `ru_cfg_norm_eps_inv`, `ru_cfg_pos_kind`, `ru_cfg_rope_base`,
  `ru_cfg_rope_scaling`, `ru_cfg_mlp_kind`, `ru_cfg_head_kind`,
  `ru_cfg_qk_norm`, `ru_cfg_attn_gate` (each the default on a plain descriptor)
- **Blocks:** `ru_blk_base(cfg, L)`, the element offset of block `L`, and
  `ru_blk_size(cfg)`, the element count of one block
- **Offsets within a block:** `ru_o_ln1g`, `ru_o_ln1b`, `ru_o_wq`, `ru_o_wk`,
  `ru_o_wv`, `ru_o_wo`, `ru_o_ln2g`, `ru_o_ln2b`, `ru_o_wfc`, `ru_o_bfc`,
  `ru_o_wproj`, `ru_o_bproj`, `ru_o_bq`, `ru_o_bk`, `ru_o_bv`, `ru_o_bo`,
  `ru_o_qgain`, `ru_o_kgain`, `ru_o_gate`, `ru_o_w3`, `ru_o_b3` (each valid
  when its piece is on)
- **Pointers** (byte addresses):
  - **Whole model:** `ru_p_tokemb(params)`, `ru_p_posemb(params, cfg)` (0 under
    RoPE), `ru_p_lnfg(params, cfg)`, `ru_p_lnfb(params, cfg)`, and
    `ru_p_head(params, cfg)` (`tok_emb` when tied).
  - **Per block:** `ru_p_bq`, `ru_p_bk`, `ru_p_bv`, `ru_p_bo`, `ru_p_qgain`,
    `ru_p_kgain`, `ru_p_gate`, `ru_p_w3` and `ru_p_b3`, each `(cfg, pblk)` and 0
    when its piece is off.

## Building blocks (leaf kernels)

The sizes and contents given here are part of the surface: a consumer's backward
reads these buffers. A buffer called "scratch" has a fixed size and unspecified
contents afterwards.

| Function | Shape / notes |
|---|---|
| `ru_ln_fwd(x, gamma, beta, y, mean, rstd, M, C)` | LayerNorm per row of `x(M,C)`, eps 1e-5: `y(M,C) = (x - mean) · rstd · gamma + beta`, with `gamma(C)` and `beta(C)`. Writes `mean(M)` and `rstd(M) = 1/sqrt(var + eps)`, both required. `y` may alias `x`. |
| `ru_gelu_fwd(x, y, n)` | GELU, tanh form (GPT-2), `x(n)` to `y(n)`. `y` may alias `x`. |
| `ru_gelu_fwd_t(x, y, t, n)` | The same `y(n)`, bit for bit, and also `t(n)`: `t[i] = tanh(c·(x + a·x³))`, the value the forward used. A GELU backward that forms `x2 = x·x`, `x3 = x2·x` recomputes exactly this `t`, so it can load it instead of calling `f64_tanh` again (about 95 ns per element). `y` may alias `x`; `t` must not overlap `y`. (0.6.1) |
| `ru_attn_core_fwd(Qc, Kc, Vc, Pc, concat, T, C, nh, nkv)` | Causal scaled-dot-product attention after the projections, from `Qc(T,C)`, `Kc(T,Ckv)` and `Vc(T,Ckv)`. Fills `Pc(nh,T,T)`, the probabilities with the upper triangle 0, and `concat(T,C)`. |
| `ru_attn_core_fwd_row(q_row, Kc, Vc, prow, concat_row, pos, C, nh, nkv)` | One query `q_row(C)` against cache rows `0..pos` of `Kc` and `Vc` (`Ckv` wide). Writes `concat_row(C)`. `prow(pos+1)` is scratch. |
| `ru_attn_fwd(Wq, bq, Wk, bk, Wv, bv, Wo, bo, x, out, ar, T, C, nh, nkv, pos_kind)` | Projections, the core, then Wo. `Wq(C,C)`, `Wk(C,Ckv)`, `Wv(C,Ckv)`, `Wo(C,C)`; `x(T,C)` to `out(T,C)`. The biases `bq(C)`, `bk(Ckv)`, `bv(Ckv)` and `bo(C)` may be 0. `ar` holds `ru_attn_arena_size(T, C, nh, nkv)`. `pos_kind` must be 0 (learned-absolute); 1 (RoPE) returns `RU_ERR_ARG`. Validated: the shape, the arena and weight sizes, and a 0 weight, `x`, `out` or `ar`. The arena `ar` then holds `Pc(nh,T,T)` at element `T*C + 2*T*Ckv`. |
| `ru_attn_fwd_row(Wq, bq, Wk, bk, Wv, bv, Wo, bo, x_row, out_row, Kc, Vc, prow, concat_row, q_row, pos, C, nh, nkv)` | The cached single-row version, learned positions: projects `x_row(C)`, writes row `pos` of `Kc` and `Vc` (`Ckv` wide, rows `0..pos-1` already filled), and writes `out_row(C)`. `prow(pos+1)`, `concat_row(C)` and `q_row(C)` are scratch. Weights and biases as in `ru_attn_fwd`. |
| `ru_mlp_fwd(x, Wfc, bfc, Wproj, bproj, fc, gg, y, M, C, F)` | `y(M,C) = gelu(x @ Wfc + bfc) @ Wproj + bproj`, from `x(M,C)`, `Wfc(C,F)`, `bfc(F)`, `Wproj(F,C)` and `bproj(C)`. Writes `fc(M,F) = x @ Wfc + bfc` and `gg(M,F) = gelu(fc)`. Biases may be 0. |
| `ru_embed_fwd(tokens, tok_emb, pos_emb, x0, n, C)` | `x0[t] = tok_emb[tokens[t]] + pos_emb[t]`, from `tokens(n)`, `tok_emb(V,C)` and the first `n` rows of `pos_emb`, `C` wide, to `x0(n,C)`. The ids are trusted. |
| `ru_head_fwd_row(f_row, tok_emb, logits_row, C, V)` / `ru_head_fwd(f, tok_emb, logits, n, C, V)` | The LM head, `logits = f @ tok_emb^T`: one row, `f_row(C)` to `logits_row(V)`, or `f(n,C)` to `logits(n,V)`. `tok_emb(V,C)` is the token embedding when tied, or the head matrix. |
| `ru_softmax_fwd(logits, probs, M, V)` | Row softmax, max-subtracted, `logits(M,V)` to `probs(M,V)`. `probs` may alias `logits`. About 21 ns per logit on a Zen 3, two thirds of it the `f64_exp` builtin (`docs/benchmarks.md`). |
| `ru_block_fwd(cfg, pblk, xin, xout, a, attn_out, b, mlp_out, fc, gg, m1, r1, m2, r2, arena)` | One pre-norm block over `T` rows, any block an extended descriptor selects. `pblk` is the block's byte address, `params + ru_blk_base(cfg, L) * 8`. `xout` may be `xin`. Scratch: `a`, `attn_out`, `b` and `mlp_out` `(T,C)` each, `fc` and `gg` `(T,F)` each, `m1`, `r1`, `m2` and `r2` `(T)` each. `arena` holds `ru_attn_arena_size(T, C, nh, nkv)`, and afterwards the block's probabilities `Pc(nh,T,T)` at element `T*C + 2*T*Ckv`. On the GPT-2 block it returns `ru_attn_fwd`'s code when that refuses, with `xout` untouched. |
| `linear_fwd_gpu(x, W, b, y, M, K, N)` | `linear_fwd` on the AGNOS GPU (#83), in 8×8×8 tiles when K ≤ 8 and b = 0, otherwise on the CPU. Bit-identical on x86_64. On aarch64, a ragged last tile's final `N % 4` columns can differ by the fused-FMLA rounding. Returns the number of tiles the GPU ran, 0 when the CPU did the work. **Not reentrant.** **Experimental:** outside the 1.x promise ([ADR 0008](adr/0008-gpu-path-outside-frozen-surface.md)). |
| `rupantara_version()` | `major*10000 + minor*100 + patch` (1.1.0 → 10100) |

## The modern-block leaves (0.6.2)

The llama-class pieces, each ported verbatim from attn11 1.18.1 and held to
attn11's own code bit for bit (`tests/tcyr/modern.tcyr`, fuzz P8). The why is
in [ADR 0004](adr/0004-modern-block-leaves.md).

**Since 0.7.0 the model entries run them** from an extended descriptor (above):
`ru_model_fwd(_s)`, `ru_model_fwd_n(_s)`, `ru_model_fwd_row(_s)` and
`ru_block_fwd`.
- **Same scratch:** the scratch and KV-cache sizes are unchanged.
- **Same guarantees:** decode equals batch and a prefix equals its rows, bit for bit.
- **Checked twice:** `tests/tcyr/arch.tcyr` holds the forward to attn11 1.18.1's
  `model_forward` over the same weights, bit for bit. It also holds it to an
  independent naive forward, within 1e-9.

The leaves below remain for a consumer building its own forward.

| Function | Shape / notes |
|---|---|
| `ru_rms_fwd(x, gamma, y, rstd, M, C, eps)` | RMSNorm per row of `x(M,C)`: `y(M,C) = x · rstd · gamma`, `rstd = 1/sqrt(mean(x²) + eps)`, with `gamma(C)` and no beta. `eps` is an f64; `ru_rms_eps()` is attn11's 1e-5 (checkpoints also use 1e-6). Writes `rstd(M)` unless `rstd` is 0. `y` may alias `x`. |
| `ru_rope_fwd(X, rows, pos0, width, nh, base)` | RoPE in place over `X(rows, width)`: row `r` at position `pos0 + r`, `nh` heads of `hd = width/nh`, each **interleaved** pair `(2k, 2k+1)` rotated by `(pos0 + r) · base^(-2k/hd)`. `base` is an f64; `ru_rope_base()` is attn11's 10000 (llama 3: 500000). `hd` should be even, `base >= 1` and `pos0 >= 0`. One row at `pos0 = pos` is the decode form, bit-identical to the batch row. |
| `ru_swiglu_fwd(x, W1, b1, W3, b3, W2, b2, fc, up, h, y, M, C, F)` | `y(M,C) = (silu(x W1 + b1) ⊙ (x W3 + b3)) W2 + b2`, from `x(M,C)`, `W1(C,F)`, `W3(C,F)`, `W2(F,C)`, `b1(F)`, `b3(F)` and `b2(C)`. Writes `fc(M,F) = x W1 + b1`, `up(M,F) = x W3 + b3` and `h(M,F) = silu(fc) ⊙ up`, which a backward reads. `h` may be `fc` or `up` and then replaces it (the model entries write it over `fc`). Any bias may be 0. `y` must not overlap the three. |
| `ru_attn_gate_fwd(x, Wg, gs, concat, cpre, M, C)` | `gs(M,C) = sigmoid(x Wg)` (`x` is `(M,C)`, `Wg` is C × C, no bias), then `concat(M,C) *= gs`, before Wo. `cpre(M,C)`, when not 0, receives the ungated `concat`. |
| `ru_sigmoid_fwd(x, y, n)` | The two-branch stable sigmoid, `x(n)` to `y(n)`. `y` may alias `x`. |

**QK-norm** is `ru_rms_fwd` over head rows: a `(T, C)` query block is
`(T·nh, hd)` rows, so `ru_rms_fwd(q, gq, q, rs, T*nh, hd, eps)` normalizes every
head with one gain `gq(hd)`. That is attn11's form and Qwen3's. Keys are the
same over `(T·nkv, hd)`. **The untied head** is `ru_head_fwd(f, W_head, …)`:
pass the head matrix instead of `tok_emb`.

**A llama-class attention, from leaves.** Project Q, K, V with `linear_fwd`.
Apply QK-norm if the checkpoint has it, then `ru_rope_fwd` on Q (width C, `nh`
heads) and on K (width `Ckv`, `nkv` heads). Run `ru_attn_core_fwd` and the
gate if any. Finish with Wo. For decode, run the same steps on one row at
`pos0 = pos` and `ru_attn_core_fwd_row` against the cache.

**The RoPE convention.** The pairs are interleaved: Meta's original form and
attn11's. Hugging Face llama checkpoints store Wq and Wk for the half-split
("rotate_half") form, so an importer permutes their output rows to match.
Verify a GGUF file's ordering before relying on it.

## Numerical reproducibility

An output is a function of its inputs and of four keys: the rupantara release, the
rosnet version, the cyrius pin and the target. rosnet is a key because the consumer
declares it, and its `linear_fwd` is every projection here. The 1.x policy is
[ADR 0009](adr/0009-reproducibility-promise.md).

- **NaN outputs are the exception throughout.** Where a NaN comes out is the same, but
  its sign and payload are not promised: rosnet's AVX2 and SSE2 paths can carry a
  different operand's.
- **Same four keys: bit-identical, always.** That covers:
  - every run;
  - batch against cached decode;
  - the `_s` entries against the allocating ones;
  - a prefix against its rows;
  - an extended descriptor at its defaults against a plain one.
- **Across releases, the other keys equal:**
  - **A patch release moves no existing output.**
  - **A minor release may**, only for a reviewed numerical change (an accuracy or
    correctness fix, or a pin bump that moves bits). It is named in the CHANGELOG
    under "Numerical changes", with the cases, the count and the largest ulp and
    relative difference.
  - **Optimizations never move bits** (ADR 0002).
- **Across cyrius pins:** not promised. A pin bump runs the golden gate at the
  new pin on both targets, and any move is a numerical change. cyrius **6.6.13**
  replaced `f64_tanh` (ganita 1.2.11) with fdlibm's `expm1` form, an accuracy
  fix. GELU therefore differs by up to 2 ulp between builds on cyrius ≤ 6.6.12
  and ≥ 6.6.13, and model outputs by up to about 3e-13 relative. Nothing else in
  the forward moved: `f64_exp`, LayerNorm, softmax and `linear_fwd` are
  bit-identical from 6.6.2 through 6.7.18. Measured 2026-11-09: 0.5.1 built at
  6.6.2 against 6.7.18. cyrius **6.7.21** replaced aarch64's `f64_exp`, again an
  accuracy fix: the softmax and the sigmoid move by up to 1 and 2 ulp there, and
  model outputs by up to 8.2e-13 relative. On x86_64 nothing moves from 6.7.18
  through 6.7.24.
- **Across targets (x86_64 and aarch64): not promised; each has its own golden
  file.**
  - **What differs:**
    - **Packed multiply-add:** cyrius fuses it on aarch64 (FMLA), while x86_64
      runs `mulpd` then `addpd`. The attention dot products and rosnet's
      `linear_fwd` inherit that, and so SwiGLU and the gate inherit it.
    - **`f64_exp`:** it differs by at most 1 ulp, in 5 of 801 values of the
      golden softmax sweep. The sigmoid differs by at most 1 ulp (3 of 801).
      (75 and 37 before cyrius 6.7.21.)
  - **What matches,** observed and not promised:
    - **GELU,** over its whole range.
    - **RMSNorm.**
    - **RoPE,** through position 131,071, because its trig is a series and binary
      powering, not a builtin.
- **attn11 parity at any shared pin.** `ru_model_fwd` equals attn11's
  `model_forward` bit for bit when both are built with one toolchain and one rosnet:
  attn11's `test_rupantara_parity`, and `tests/tcyr/arch.tcyr` for the modern block.
  It holds at the values attn11 has: eps 1e-5, RoPE base 10000, and F = 4C, or
  floor(8C/3) under SwiGLU.
- **RoPE at long positions.** The binary powering lets a rotated pair's squared
  length drift by about 4.3e-16 × position, relative: 1.7e-12 at 4,000 and
  5.7e-11 at 131,071. That is attn11's construction, kept for the bits.
- **The golden gate** (0.6.0). `tests/tcyr/golden.tcyr` holds every public
  forward op to the committed `tests/golden/x86_64.txt` or
  `tests/golden/aarch64.txt`: 14,514 raw bit patterns per target in 27 cases.
  - **What grew it:**
    - 0.6.1 appended `ru_gelu_fwd_t`'s output;
    - 0.6.2 appended the modern-block leaves and a sigmoid sweep;
    - 0.7.0 appended the model forward under extended descriptors.
  - **CI** runs it on both targets, aarch64 under qemu.
  - **A change that moves any bit fails there,** naming the case, the value and both
    patterns.
  - **Re-blessing** is the maintainer's: `make golden-bless` writes both targets
    in the same change, and `make golden-diff` classifies the change against the
    committed dumps. It reports append-only, or names every moved case, which must
    be the ones the CHANGELOG names.
- **Precision:** the whole forward is f64. There is no f32 or mixed path.
