# Changelog

All notable changes to `rupantara` are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/); SemVer, with the 1.x promise in
[`STABILITY.md`](STABILITY.md).

## [1.1.0] - 2026-12-30

Prompts are read about twice as fast. Two new entries leave out the logits nobody reads. The surface
only grew, and no output bit moved on either target.

### Added

- **`ru_model_fwd_row_kv_s(cfg, params, tok, pos, kv, scratch)`**, the decode step without logits, for
  every prompt token but the last. It appends the token's K and V, bit-identical to what
  `ru_model_fwd_row_s` appends, and stops as soon as the last block's are in the cache. So it skips the
  final norm, the head, and the last block's attention and MLP.
- **`ru_model_fwd_last_s(cfg, params, tokens, n, logits, scratch)`**, the batch forward for the last
  row's logits alone: `V` values instead of `n * V`.
- Both check their arguments like every model entry, and write nothing on a rejection. `docs/api.md`
  shows the loop that feeds a prompt.
- Five `make bench` rows that feed a prompt the old way and the new.
- `tests/tcyr/prompt.tcyr` (72 assertions), 22 more in `guard.tcyr`, and fuzz property P12.

### Performance

In one `make bench` session (2026-12-30, Ryzen 7 5800H, a busy machine, medians of 3):

| Prompt | Logits at every step | At the last step | |
|---|---:|---:|---:|
| GPT-2 small's sizes, 128 tokens | 10.63 s | 5.00 s | 2.13× |
| llama-class, 2 blocks, 64 tokens | 70.4 ms | 27.9 ms | 2.52× |
| GPT-2 small's sizes, 128 tokens as one batch | 9.92 s | 4.78 s | 2.07× |

### Changed

- **Built and tested with rosnet 1.5.0** (was 1.4.1), which needs cyrius 6.7.21 or later. The source
  still builds with 1.4.1, and all 13 suites pass with either. The `duplicate fn 'f64_is_finite'`
  warning is gone.
- **`dist/rupantara.deps` no longer names `math`,** because rosnet 1.5.0's own list does. A consumer
  that stays on an older rosnet and doesn't list `math` must add it, or take rosnet 1.5.0.

## [1.0.0] - 2026-12-21

The surface is frozen. [`STABILITY.md`](STABILITY.md) is the 1.x promise, and `docs/api.md` documents
all of it. A security re-audit of what 0.6 and 0.7 added
([`docs/audit/2026-12-21-audit.md`](docs/audit/2026-12-21-audit.md)) fixes one read past a buffer and
four input checks.

**Upgrading from 0.8.0 needs no code change** for a consumer of the documented surface. No signature
changed, and no output bit moved on either target. Some invalid inputs that crashed or were accepted
now return an error code.

### Security

- **A 64-byte descriptor could be read 128 bytes past its end.** `ru_cfg_init` stored `attn_bias` as
  given, so a value carrying the extended form's marker turned a plain descriptor into the 192-byte
  form. A consumer that fills a descriptor from a file could be handed that value: anukūlana's
  converted-model and NF4 loaders do, on files signed by the key they are given. `ru_cfg_init` now
  stores such a value as 2, which `ru_cfg_check` rejects. Present since 0.7.0.
- **`ru_attn_fwd` and `ru_argmax` crashed on a 0 pointer** that `docs/api.md` and `SECURITY.md` said
  they rejected. They now return `RU_ERR_ARG` before writing anything.
- **`ru_attn_fwd` did not check its sizes.** Dims whose arena or C×C weights pass 2^56 elements now
  return `RU_ERR_CFG`.

### Fixed

- **`ru_cfg_init_ext` could build a valid plain descriptor.** An `attn_bias` of minus the marker, or
  1 minus it, cancelled the marker. `ru_cfg_check` accepted the result, the setters refused it, and a
  caller that ignored their codes ran a GPT-2 block instead of the one it asked for. An `attn_bias`
  other than 0 or 1 is now stored as 2 and rejected.
- **`ru_block_fwd` ignored `ru_attn_fwd`'s return code** on the GPT-2 block. It now returns the code
  and leaves `xout` alone, instead of adding an attention output that was never written.

### Changed

- **`ru_cfg_check` enforces the documented 2^53 bound** on every value. V, F, the eps and the RoPE
  base were accepted above it, where an f64 cannot store them exactly. They now return `RU_ERR_CFG`.
  The 2^56-element cap already bounded C, T and NL.
- **The GPU path's internal names are private:** `linear_fwd_gpu_cpu_peer` is `_ru_gpu_cpu_peer`, and
  `lfg_a`, `lfg_b`, `lfg_c` and `lfg_zbias` are `_ru_lfg_*`. None was documented, and neither consumer
  used them.

### Added

- **[`STABILITY.md`](STABILITY.md),** the 1.x promise: the frozen surface, what each bump means, the
  numerical policy, the supported targets, the reserved name prefixes, and what is outside it. CI
  requires the file.
- **CI builds every suite for AGNOS** (`make build-agnos`), build only. attn11's AGNOS build relies on
  the bundle, and nothing here checked it.

### Docs

- **`docs/api.md` is marked frozen,** and gives what the freeze needs:
  - the full argument lists of `ru_block_fwd` and `ru_attn_fwd_row`, and every leaf kernel's buffer
    sizes and outputs;
  - the values attn11 parity covers;
  - the overlap rule, that inputs must not change during a call, and that the choice between two error
    codes is not promised;
  - that a 0 `cfg` returns `RU_ERR_CFG`;
  - that rosnet's allocator exits the process when memory runs out, and for any request over 2 GiB.
- **The reproducibility keys are four:** rosnet's version joins the release, the cyrius pin and the
  target. NaN sign and payload are outside the promise. ADRs 0005, 0007 and 0009 carry dated
  clarifications.
- The comments on `ru_attn_fwd` and the decode path describe 0.7.0's descriptor instead of the
  release before it.

## [0.8.0] - 2026-12-21

0.8.x, the freeze candidate, opens on cyrius 6.7.24. On aarch64 the new toolchain's `f64_exp` is
more accurate and moves the outputs that use it, so this is a minor release (ADR 0009). No signature
or behaviour changes, and x86_64 keeps every bit.

### Numerical changes

- **aarch64: every output that goes through `f64_exp` moves in its last bits.** cyrius 6.7.21
  replaced the aarch64 `f64_exp` polyfill (fdlibm's kernel, which misrounded about 10 % of
  results) with Arm's table-driven one (about 0.1 %). The softmax calls it, and so do the
  sigmoid, SwiGLU and the attention gate.
  - **How much:** 2,302 of the golden dump's 14,514 values, in 24 of its 27 cases.
    - In the softmax and sigmoid sweeps a value moves by at most 1 and 2 ulp.
    - The largest move is 6,144 ulp, 8.2e-13 relative: a logit of -8.2e-4 in `model gqa-3blk`,
      small through cancellation. The largest absolute move is 1.1e-14.
  - **The cases:**
    - `model`: `mha-nobias`, `mha-bias`, `gqa-3blk`, `mqa`, `odd-v37-c24`, `c64-gqa`;
    - `attn-core`: `mha-hd4`, `gqa-hd3`, `mqa-hd6`;
    - `attn`: `mha-hd6-bias`; `block`: `mha-hd5`;
    - `embed-head`: `c7-n4`, `c16-n5`;
    - `leaf`: `odd`, `8`, `33x71`;
    - `sweep gelu-softmax` and `sigmoid sweep`;
    - `modern`: `c12-hd6-mqa`, `c16-hd4-gqa`;
    - `model-x`: `llama-gqa`, `all-bias-mqa`, `qkn-gate-learned`, `eps1e6-base500k`.
  - **The cause is that function alone:** with 6.7.20's `f64_exp` put back, 6.7.24 passes the
    0.7.1 dump.
  - **The targets agree more often:** 5 of 801 softmax-sweep values now differ from x86_64
    (75), and 3 of 801 sigmoid values, by at most 1 ulp (37, by up to 2).
- **x86_64: nothing moves.** Its `f64_exp` is the x87 instruction, and its dump is byte-identical.

### Changed

- **Toolchain: cyrius `6.7.18` → `6.7.24`**, the last 6.7.x release. No source change apart from the
  version; `rosnet` stays at 1.4.1.
- `tests/golden/aarch64.txt` is re-blessed with `make golden-bless`.

### Docs

- `docs/api.md`'s reproducibility section has the new pin range and the new differences between
  the targets.

## [0.7.1] - 2026-12-15

The last three 0.7.x decisions, which complete 0.7.x: the allocating entries, where the
GPU path lives, and the reproducibility promise. No output, signature or behaviour
changes: a patch release under ADR 0009, and `make golden-diff` reports it append-only.

### Added

- **`make golden-diff`** and **`scripts/golden-diff.sh OLD NEW`.** They classify a
  golden-dump change case by case:
  - **values moved:** the same index, a different 64-bit pattern;
  - **values appended:** past a case's old end, or a new case;
  - **values removed.**

  It exits 0 for an append-only change and 1 for a numerical change, naming every moved
  case and its first moved value. `make golden-diff` compares the working tree's dumps on
  both targets with the committed (HEAD) ones, for reviewing a re-bless (ADR 0009).
  Checked on the real dumps: 0.6.1 → now and 0.6.2 → now are append-only (2,964 and 828
  values). A planted moved value and a dropped case are reported, with exit 1.

### Docs

- **ADR 0007, the allocating entries** (Accepted). `ru_model_fwd`, `ru_model_fwd_n` and
  `ru_model_fwd_row` stay in the 1.x surface, unchanged, as the documented one-shot
  convenience. Their contract, and the guidance to use the `_s` twins in loops, are in
  `docs/api.md` and on each entry.
- **ADR 0008, the GPU path** (Accepted). `linear_fwd_gpu` stays in the main bundle,
  marked experimental and outside the 1.x promise.
  - **Why no `[lib.gpu]` profile:** rosnet split its GPU path because of a dependency,
    which rupantara's lacks. A split would break attn11's AGNOS build.
  - **Where it is marked:** `src/gpu.cyr`, `docs/api.md` and `SECURITY.md`.
- **ADR 0009, the reproducibility promise** (Accepted).
  - **Same key, same bits:** bit-identical for the same release, cyrius pin and target.
  - **Patch releases** move no existing output.
  - **Minor releases** may move one only for a reviewed numerical change, named in the
    CHANGELOG under "Numerical changes".
  - **Optimizations** never move bits.
  - **Pins and targets:** no promise across them.
  - **attn11 parity** at any shared pin.
  - **Re-blessing** is the maintainer's, reviewed with `make golden-diff`.

  `docs/api.md`'s reproducibility section now states the policy.
- **`docs/api.md`'s golden-gate figures are corrected** to 14,514 values in 27 cases. The
  0.7.0 cut left them at 0.6.2's 13,686 in 23.
- **`roadmap.md`** marks all five 0.7.x items done, with ADRs 0005–0009 accepted:
  0.7.x is complete.

## [0.7.0] - 2026-12-15

0.7.x begins with the two items behind the filed issues: the extensible config, which
lets the model entries run the llama-class block, and public names for the layout
helpers. Both are additive: a plain 8-slot descriptor, every 0.6 name and every existing
output keep working, bit for bit, on x86_64 and aarch64.

### Added

- **An extended config descriptor** ([ADR 0005](docs/adr/0005-extensible-config-descriptor.md)).
  - **The form:**
    - `ru_cfg_slots()` (24) i64, from `ru_cfg_init_ext(cfg, V, C, T, nh, nkv, NL, F, attn_bias)`.
      It is marked by a value added into slot 7, and slots 8–23 are zeroed.
    - Six setters choose the block: `ru_cfg_set_norm(cfg, kind, eps_inv)`,
      `ru_cfg_set_pos(cfg, kind, base, scaling)`, `ru_cfg_set_mlp`, `ru_cfg_set_head`,
      `ru_cfg_set_qk_norm` and `ru_cfg_set_attn_gate`.
    - Slots 8–16 hold RMSNorm, eps as 1/N, RoPE and its integer base, a reserved RoPE
      scaling slot, SwiGLU, the untied head, QK-norm and the gate. Slots 17–23 are
      reserved.
  - **Defaults:** every 0 is the GPT-2 default. An extended descriptor at its defaults
    has the plain one's layout and bits.
  - **anukūlana's constraints hold**
    (`docs/development/issues/2026-11-09-anukulana-uses-29-layout-helpers.md`):
    - the 8-slot descriptor is unchanged, and a 64-byte buffer is never read past;
    - the setters refuse a plain descriptor and write nothing;
    - every value, the marker included, is an integer below 2^53, so a descriptor
      survives a round trip through f64.
  - **`ru_cfg_check` validates every new slot** and keeps rejecting attn_bias 2–6.
- **The model entries run the llama-class block**
  (`docs/development/issues/2026-12-12-attn11-modern-block-forward-leaves.md`, step 1;
  steps 2 and 3, the entries and their parity, on rupantara's side).
  - **Which entries:** `ru_model_fwd(_s)`, `ru_model_fwd_n(_s)`, `ru_model_fwd_row(_s)`
    and `ru_block_fwd` select each piece from the descriptor: RMSNorm at any eps, RoPE
    at any base, SwiGLU, an untied head, QK-norm and the attention gate, in any mix,
    over MHA/GQA/MQA, with or without attention biases.
  - **Same sizes:** scratch and KV-cache sizes are unchanged. The gate borrows `b`, and
    SwiGLU writes `h` over `fc`.
  - **The layout** appends the new parameters as attn11 does: per block, after the
    attention biases, the QK-norm gains, Wg, then W3 and b3; then the untied head after
    `lnf_b`.
    - RMSNorm's beta slots and SwiGLU's biases are kept, zeros for llama.
    - **RoPE drops `pos_emb`,** which attn11 keeps allocated and unread. For Llama 3.2
      1B at its full context that table is 268M parameters.
- **Public names for every layout helper** ([ADR 0006](docs/adr/0006-public-layout-names.md)):
  `ru_cfg_*`, `ru_o_*`, `ru_blk_base`, `ru_blk_size` and `ru_p_*`.
  - **New, for the extended slots and the tail:** `ru_cfg_ext`, `ru_cfg_norm_kind`,
    `ru_cfg_norm_eps_inv`, `ru_cfg_pos_kind`, `ru_cfg_rope_base`, `ru_cfg_rope_scaling`,
    `ru_cfg_mlp_kind`, `ru_cfg_head_kind`, `ru_cfg_qk_norm`, `ru_cfg_attn_gate`,
    `ru_o_qgain`, `ru_o_kgain`, `ru_o_gate`, `ru_o_w3`, `ru_o_b3`, `ru_p_head`,
    `ru_p_qgain`, `ru_p_kgain`, `ru_p_gate`, `ru_p_w3` and `ru_p_b3`.

### Changed

- **The 35 underscore helpers of 0.6 are now aliases** of the public names, kept
  through 1.x. anukūlana's 29 among them compile and return what they did. `ru_p_posemb`
  / `_p_posemb` return 0 under RoPE, whose layout has no `pos_emb`. `src/` itself calls
  only the public names.
- **The model entries run every norm at the descriptor's eps** (`_ru_ln_rows`). At the
  default, 1/100000, that is `ru_ln_fwd` bit for bit, and the golden gate confirms it.
- **`ru_swiglu_fwd`** documents that `h` may alias `fc` or `up`.

### Tests

- **`arch`, a new suite (67 assertions).**
  - **Defaults:** an extended descriptor at its defaults gives the plain descriptor's
    logits, probabilities and decode rows, bit for bit.
  - **Rejections:** 16 malformed descriptors are rejected with nothing written. The
    setters refuse a plain descriptor and write nothing past byte 64.
  - **Layout:** the offsets are checked against values worked out by hand.
  - **Against the naive forward:** within 1e-9 for each piece alone, llama, everything
    together, and llama 3's eps and base. `_naive_model_fwd_m` is new in
    `tests/reference.cyr`: plain loops, its own offsets, Taylor-series RoPE.
  - **Against attn11, bit for bit,** in 8 configurations. `_a11_model_fwd_m` is attn11
    1.18.1's `model_forward` composed from its own pieces in its own layout. The
    weights are repacked around `pos_emb` under RoPE.
  - **Bit-identity:** decode equals batch, a prefix equals its rows, dirty scratch is
    harmless, and `ru_block_fwd`'s full arena equals the lean one.
  - **Mutants:** six mutants of the new code were each killed (RoPE skipping K, the
    gate's offset and input, `pos_emb` kept, a decode position off by one, the eps slot
    ignored).
- **`layout` +2:** every public name equals its underscore alias, on a plain descriptor,
  one without biases, and an extended one.
- **The golden gate gains four model cases** (`@model-x …`): llama-like GQA, all five
  pieces with biases over MQA, QK-norm with the gate, and eps 1e-6 with base 500000.
  14,514 values per target in 27 cases. **Append-only:** the first 13,711 lines of both
  files are byte-identical to 0.6.2's.
- **Fuzz P10 and P11.**
  - **P10:** a random extended descriptor's forward, prefix and decode on dirty scratch,
    bit for bit; the naive forward within 1e-9; and attn11's `model_forward`, bit for
    bit.
  - **P11:** a malformed slot is rejected and nothing is written.
  - They have their own seeded stream, so P1–P9 see their old inputs. 20,000 rounds × 11
    properties, 0 failures.
- **Bench:** the bench model's dims as a llama-class block (`ru_model_fwd_s` and one
  decode step). 53.5 ms against 63.8 for the GPT-2 block in the same run.

### Docs

- **ADR 0005** (the extensible descriptor) and **ADR 0006** (public names), both
  Accepted.
- **`docs/api.md`** documents the descriptor's two forms, the extended slots and setters,
  the layout with its tail and untied head, and the public helpers and their aliases.
- **`roadmap.md`** marks the two 0.7.x items done. The allocating entries, the GPU path
  and the reproducibility promise remain.

## [0.6.2] - 2026-12-15

Repairs the four filed issues in `docs/development/issues/`. Everything is additive: every
existing output keeps its bits on x86_64 and aarch64. The golden gate's re-bless only
appended lines.

### Added

- **The modern-block forward leaves, ported from attn11 1.18.1** (attn11's filed request,
  `issues/2026-12-12-attn11-modern-block-forward-leaves.md`; the decision is
  [ADR 0004](docs/adr/0004-modern-block-leaves.md)). Each is attn11's arithmetic
  verbatim, so attn11 can re-fold onto it under its parity test.
  - **`ru_rms_fwd(x, gamma, y, rstd, M, C, eps)`**, RMSNorm. eps is an argument, because
    checkpoints use 1e-5 or 1e-6. `ru_rms_eps()` gives attn11's 1e-5. `rstd` may be 0.
    **QK-norm** is this kernel over head rows: `(T*nh, hd)`, one gain shared by every
    head, attn11's (and Qwen3's) form.
  - **`ru_rope_fwd(X, rows, pos0, width, nh, base)`**, RoPE, in place, in a new module
    `src/rope.cyr`.
    - It rotates the interleaved pairs `(2k, 2k+1)`: Meta's form and attn11's. A Hugging
      Face checkpoint's Wq and Wk need their rows permuted to match.
    - The base is an argument, because llama 3 uses 500000. `ru_rope_base()` gives
      attn11's 10000.
    - It keeps attn11's portable trig (a Maclaurin series, then binary powering). The
      rotation's bits are therefore the same on x86_64 and aarch64, and a single decode
      row at `pos0 = pos` equals row `pos` of a batch call.
  - **`ru_swiglu_fwd(x, W1, b1, W3, b3, W2, b2, fc, up, h, y, M, C, F)`**, the SwiGLU
    MLP. Any bias may be 0 (llama has none). F is the checkpoint's width.
  - **`ru_attn_gate_fwd(x, Wg, gs, concat, cpre, M, C)`**, the attention output gate:
    `concat *= sigmoid(x Wg)` before Wo. `cpre`, when not 0, keeps the ungated values
    for a backward.
  - **`ru_sigmoid_fwd(x, y, n)`**, attn11's two-branch stable sigmoid, which the gate
    and SwiGLU's silu run.
  - **The untied head needs no new kernel:** `ru_head_fwd` / `ru_head_fwd_row` take the
    head matrix as an argument. That is now documented and tested.
  - **Leaves only.** No model entry selects them, and `ru_attn_fwd` still rejects
    `pos_kind = 1`. The descriptor fields that would select them are the 0.7.x
    extensible-config decision. `roadmap.md` now lists those fields, from the issue.

### Changed

- **`ru_softmax_fwd` is 5.6% faster, bit for bit**
  (`issues/2026-11-09-anukulana-softmax-exp-cost.md`).
  - **The change:** the normalize pass runs one `f64v_scale` over the even prefix, then
    the odd last element alone. A multiply rounds once either way, so every bit is
    unchanged. That is checked against the 0.6.1 loop, on both targets.
  - **Measured** at 8 × 50,257, anukūlana's head-adapter rows, in one process: 9.06 →
    8.56 ms, the medians of 5 alternating pairs.
  - **The `exp` builtin stays.** It is about 5.5 ms of those 8.56. A faster or portable
    `exp` changes bits, so it waits for a parity decision with attn11. The likely source
    is ganita's proposed correctly rounded tier, now a backlog item in `roadmap.md`.

### Tests

- **`layout`, a new suite (35 assertions):** the layout contract anukūlana builds on
  (`issues/2026-11-09-anukulana-uses-29-layout-helpers.md`).
  - It calls each of the 29 underscore helpers anukūlana uses by name, so a rename
    fails the build.
  - It holds every offset and pointer to a value worked out by hand from the documented
    layout.
  - It checks that `ru_cfg_init` writes slots 0–7 in order and nothing past byte 64.
- **`modern`, a new suite (30 assertions):** each new leaf bit-identical to attn11
  1.18.1's own code, which `tests/reference.cyr` carries verbatim as `_a11_*`.
  - **Cases:** QK-norm's head-row form, both bias forms of SwiGLU, the gate with and
    without `cpre`, and odd and long RoPE positions.
  - **Without an attn11 oracle:**
    - every single-row form equals its batch row;
    - RoPE at base 500000 matches the series to `t⁵`;
    - a rotation keeps each pair's length;
    - RMSNorm reads its eps;
    - the untied head reads its matrix.
  - **Mutants:** six (a RoPE position or base, RMSNorm's divide, the gate's index and
    `cpre`, the sigmoid branch) were each killed.
- **`reference` +2:** `ru_softmax_fwd` equals the 0.6.1 loop
  (`_ref061_softmax_fwd`, verbatim), bit for bit. It is checked at V = 1 to 9, at GPT-2's
  vocabulary, and in place.
- **The golden gate gains three cases** (`@modern c12-hd6-mqa`, `@modern c16-hd4-gqa`,
  `@sigmoid sweep`): 13,686 values per target in 23 cases.
  - **Append-only:** the first 11,572 lines of both files are byte-identical to 0.6.1's.
  - **Across targets:** RMSNorm and RoPE are bit-identical on x86_64 and aarch64, at
    positions up to 131,071 too. SwiGLU and the gate differ through `linear_fwd`'s fused
    FMLA, as the GELU MLP does, and the sigmoid by at most 2 ulp through `exp`.
- **Fuzz P8 and P9:** the modern leaves against attn11's code, and the softmax against
  the 0.6.1 loop, on random shapes and values.
  - They draw from their own seeded stream, so P1–P7 see exactly their 0.6.1 inputs.
  - 20,000 rounds × 9 properties, 0 failures.
- **Bench:** five rows.
  - `ru_softmax_fwd 8x50257`, so consumers can size a step at GPT-2's vocabulary;
  - `ru_rms_fwd`, `ru_rope_fwd`, `ru_swiglu_fwd` and `ru_attn_gate_fwd` at GPT-2-class
    widths.

### Docs

- **The filed issues are repaired** and each records its resolution.
  - **The layout helpers:**
    - `roadmap.md` counts 29, not 22, and links the list;
    - `docs/api.md` marks the 29 as the consumer set;
    - the extensible-config item now carries anukūlana's constraints: slots 0–7 keep
      their meaning, and the 64-byte `cfg` means growth must be additive.
  - **The softmax `exp` cost** is recorded in `docs/benchmarks.md`. The faster-`exp`
    option is a backlog item, gated on attn11.
  - **The modern block:** the leaves landed (above). The descriptor fields are on the
    0.7.x item. attn11's re-fold and anukūlana's llama import are cross-repo.
  - **The GELU-tanh issue** was resolved in 0.6.1. Its status is unchanged.
- **ADR 0004** records the leaf decision: attn11's forms, eps and base as arguments,
  interleaved RoPE, and leaves before the descriptor.
- **The 0.6.x consumer items are done.**
  - Both consumers moved to 0.6.1: attn11 1.15.3 and anukūlana 1.5.1.
  - attn11 trains on `ru_gelu_fwd_t`: its step is 14.2% faster, with 21 run artifacts
    byte-identical.
  - anukūlana imports at the full context and runs `ru_model_fwd_n`, so the run-length repack is
    gone.
  - anukūlana's nine real-checkpoint gates pass on the staged GPT-2 through 0.6.1. The fidelity
    gate's worst maxrel is 1.049e-6, unchanged since its 1.3.0.
- **`roadmap.md` marks 0.6.x complete** and `state.md` records it. Next is 0.7.x.

## [0.6.1] - 2026-11-09

attn11's filed proposal: GELU that also hands out its tanh. It is additive;
every existing output keeps its bits on x86_64 and aarch64.

### Added

- **`ru_gelu_fwd_t(x, y, t, n)`.** It writes the same `y` as `ru_gelu_fwd`, and
  also `t[i] = tanh(c·(x[i] + a·x[i]³))`, the value the forward used.
  - **Why:** a GELU backward needs that `t`. Recomputing it costs one
    `f64_tanh` per element, about 95 ns since ganita 1.2.11. attn11's
    prototype measured −25.8% on `model_backward` and −17.4% per training
    step by reusing it, with every training output byte-identical.
  - **Bit-exact for attn11.** attn11's `gelu_bwd` forms `x2 = x·x`,
    `x3 = x2·x`, the same `inner` and the same constants, so it recomputes this
    `t` bit for bit.
  - **One loop.** Both entries run the internal `_ru_gelu_rows`, so the two
    cannot drift.
  - **Aliasing:** `y` may alias `x`; `t` must not overlap `y`.
  - **Closes** `docs/development/issues/2026-11-09-gelu-fwd-tanh-output.md`.

### Tests

- **`ops` +3 assertions (192 → 195).**
  - `y` is bit-identical to `ru_gelu_fwd`'s;
  - `t` is bit-identical to the tanh recomputed in `gelu_bwd`'s form;
  - both hold in place.

  The inputs are a [-10, 10] sweep plus ±0, the smallest subnormal, ±1000, 30,
  1e-6 and -5.
- **The golden gate gains an `@gelu-t sweep` case**, with `y` and `t` over
  [-10, 10]: 1,602 values per target, 11,550 in all.
  - **The re-bless only appended lines.** The first 9,969 lines of both files
    are byte-identical to 0.6.0's, so no existing value moved.
  - **A count fix:** the 0.6.0 entry below said 9,969 values. That was the line
    count, labels and comments included. It held 9,948 values, and is
    corrected below.
- **Fuzz P7:** `ru_gelu_fwd_t` on each round's random values (±0, subnormals
  and ±1000 included), against `ru_gelu_fwd` and the recomputed tanh. 20,000
  rounds × 7 properties, 0 failures.
- **Bench:** a `ru_gelu_fwd_t n=64x3072` row next to `ru_gelu_fwd`'s.

## [0.6.0] - 2026-11-09

The rupantara side of the 0.6.x roadmap: a committed golden gate, the
variable-length forward, a model forward without attention-probability scratch,
and GPT-2-small throughput. Every output is bit-identical to 0.5.3 on x86_64
and aarch64.

### Added

- **A committed golden gate.** `tests/tcyr/golden.tcyr` regenerates
  `tests/golden.cyr`'s dump and compares it, line by line, with the committed
  `tests/golden/x86_64.txt` or `tests/golden/aarch64.txt`.
  - **Coverage:** 9,948 raw 64-bit patterns per target, in 19 cases:
    - the model forward and decode at six configs (MHA ± bias, GQA over three
      blocks, MQA, odd widths, C = 64), with each call's return code and the
      parameter count;
    - every kernel called directly: both attention cores, `Pc` included,
      because attn11's backward reads it; `ru_attn_fwd` and its row form; the
      embedding, head, softmax and argmax; `ru_block_fwd`; LayerNorm; GELU;
      the MLP; `linear_fwd`; `linear_fwd_gpu`;
    - a sweep of GELU over [-10, 10] and of softmax over a [-50, 50] row.
  - **A failure names** the case, the first differing value's index, and both
    bit patterns.
  - **`make golden-bless`** (`RU_GOLDEN_BLESS=1`) rewrites both files, for a
    reviewed numerical change only.
  - **Checked against the old dumps:** every section shared with the ad-hoc
    0.5.3 dump, which was proven identical to 0.5.1, is identical on both
    targets.
  - **It catches toolchain moves.** Under cyrius 6.6.12 and 6.6.2 it fails on
    every GELU-dependent case; the attention, embedding and head cases pass.
    It passes at 6.6.13. That is the `f64_tanh` change of 6.6.13, which the
    0.4.4 pin bump missed.
  - **It reads its file with `file_read_all`**, so the suite also builds on
    cyrius releases before 6.6.7.
- **An aarch64 CI job.** It cross-builds every suite and runs it under
  qemu-user, akshara's setup, so the aarch64 golden file is enforced in CI.
  `make test-aarch64` runs the same locally.
- **`ru_model_fwd_n(cfg, params, tokens, n, logits, probs)` and
  `ru_model_fwd_n_s(…, scratch)`**, the variable-length forward.
  - **What it runs:** positions `0..n-1` only, `1 <= n <= T`, writing
    `logits(n,V)` and optionally `probs(n,V)`. `T` stays the layout's context
    (the `pos_emb` rows), so one parameter buffer serves every run length.
  - **Bits:** rows `0..n-1` are bit-identical to `ru_model_fwd`'s over the
    window padded to `T`.
  - **Reads:** only the first `n` ids are read and checked, and only the
    `n`-row prefix of the scratch is touched.
  - **Codes:** `n < 1` returns `RU_ERR_ARG`, `n > T` returns `RU_ERR_POS`, and
    the other codes are as for `ru_model_fwd`, with nothing written on a
    rejection.
  - **Scratch:** the `_s` entry takes `ru_model_scratch_count(cfg)`, enough for
    any `n`. The allocating entry allocates for `n` rows.
- **GPT-2-small benchmarks** in `tests/rupantara.bcyr`, at V = 50257, C = 768,
  T = 1024, 12 layers and 124M synthetic parameters:
  - a 128-token prefill on `ru_model_fwd_n_s`: 9.04–9.28 s, or
    13.8–14.2 tokens/s;
  - one decode step at pos = 1023: 98.3–99.1 ms, or 10.1–10.2 tokens/s.

  Each prints its tokens/s. The ranges span two median-of-3 sets on a Ryzen 7
  5800H.
- **`bench-history.csv` gains 14 rows at 0.6.0.** That session was slow across
  the board: unchanged ops read 13–22% slower than the 0.5.3 rows, and the
  model forward's +17–18% sits in that band. The in-process A/B is the
  comparison (`docs/benchmarks.md`).

### Changed

- **The model forward's scratch no longer holds the attention probabilities.**
  - **Before:** each block ran `ru_attn_fwd`, whose `nh·T·T` `Pc` the forward
    never read again, and zero-filled it.
  - **Now:** each (head, query row) pair runs through one reused T-element row.
    The new `_ru_attn_core` is `ru_attn_core_fwd`'s head-outer loop with
    `Pc = 0`, shared by both, so the outputs are bit-identical.
  - **Sizes at GPT-2-small widths:** `ru_model_scratch_count` gives 0.106 GiB
    at T = 1024 (from 0.20), 0.42 GiB at T = 4096 (from 1.92), and 0.84 GiB
    at T = 8192 (from 6.84, which was past the 2 GiB allocation cap).
  - **Unchanged:** `ru_attn_fwd`, `ru_attn_core_fwd` and `ru_block_fwd`
    (anukūlana's LoRA demo calls it) still fill their full arena.
  - **Speed is neutral.** An in-process A/B against the 0.5.3 path, run with
    alternating order and equal 64-byte alignment, gives 1.009 on the bench
    model and 0.996 at GPT-2 widths. The scratch block's alignment alone moved
    either by up to ±5%, a bit-safe lead now in the roadmap backlog.
- **`ru_cfg_check` accepts a config whose only oversize buffer was the
  `nh·T·T` probabilities.** The model forward no longer sizes them, and
  `ru_attn_arena_size` still refuses such a shape.
- **`ru_model_fwd` and `ru_model_fwd_s` are now the `n = T` case** of the
  variable-length entries: same checks, same codes, same bits. A null `cfg`
  returns `RU_ERR_CFG` before `T` is read.
- **The bundle grows** to 1,118 lines and keeps its `math` / `ganita` sidecar.
  It still compiles and runs under cyrius 6.6.2. None of the seven new function
  names is defined in attn11 or anukūlana.
- **Docs updated:** `docs/api.md` (the new entries, the errors table, the
  scratch note, the golden gate, and the finding that GELU matches across
  targets while softmax's `f64_exp` differs by at most 1 ulp), `SECURITY.md`,
  ADR 0002 (the gate is committed), ADR 0003, `docs/benchmarks.md`,
  `state.md`, the roadmap (0.6.x reduced to the cross-repo items), `README.md`
  and `CLAUDE.md`.

### Tests

- **164 → 192 assertions.** The new ones are `golden` (3), `forward` +9 (every
  run length on three configs) and `guard` +16. The `guard` additions cover:
  - the run-length rejections and the null-`cfg` guard;
  - an id past `n` that is never read;
  - the scratch-prefix property;
  - the T = 8192 scratch fitting one allocation;
  - the lean count.
- **Fuzz P6:** a random `n <= T`, with the ids past `n` replaced by
  out-of-vocab ones. Rows `0..n-1` must equal `ru_model_fwd`'s, and the rows
  past `n` must stay untouched. P5 adds bad run lengths. 20,000 rounds × 6
  properties, 0 failures.
- **Mutation testing:** 11 mutants of the new code, all killed. Three of
  them survived until the scratch-prefix test was added, at T = 24 and F = 4:
  the MLP, the final LayerNorm and the embedding each run over `T` rows
  instead of `n`. That leaves rows `0..n-1` correct, but it would overflow the
  allocating `ru_model_fwd_n`'s block.
- **Consumers, checked without touching their repos:** in scratch copies built
  against this bundle, attn11's suite passes 1,089/1,089, with
  `test_rupantara_parity` and the gradient checks through `ru_attn_core_fwd`,
  and anukūlana's 9 suites pass 219/219.

## [0.5.3] - 2026-11-09

A dependency realign onto the latest rosnet. There is no API change, and every
output is bit-identical to 0.5.2.

### Changed

- **`[deps.rosnet]` `1.2.2` → `1.4.1`**, the latest rosnet. rosnet's tyche
  dependency stays at 1.2.2.
  - **1.3.0 and 1.4.0** change only rosnet's GPU profile. rupantara uses the
    CPU bundle.
  - **1.4.1** runs `linear_fwd` 4 lanes wide on an AVX2 CPU: one
    `f64v256_fmadd` per 128-lane chunk, which lowers to `vmulpd` + `vaddpd`
    (unfused), so each element rounds as SSE2's `mulpd` + `addpd` did. The path
    is picked per call by a cached CPUID probe and is never taken on aarch64.
- **Checked independently here, not taken on rosnet's word.** On this host
  (Ryzen 7 5800H), `_rosnet_avx2()` is 1, so the AVX2 path ran. On aarch64 it
  is 0.
  - The 6,742-value raw-bits golden dump is byte-identical to 0.5.1/0.5.2 on
    x86_64 (the AVX2 path) and on aarch64 under qemu.
  - All 164 assertions pass on both targets, and the fuzz harness passes
    (20,000 rounds).
  - Under cyrius 6.6.2, attn11's and anukūlana's pin, every suite passes.
  - The attn11 parity contract is untouched.
- **A new stdlib leaf comes in through rosnet.** rosnet's CPU sidecar now lists
  `simd`, and its bundle starts with `include "lib/simd.cyr"`. A fresh
  `cyrius deps` (CI's path, from an empty `lib/`) vendors it automatically, so
  rupantara's manifest needs no change: 30 locked files, `deps --verify` clean.
  `dist/rupantara.deps` is unchanged (`math`, `ganita`). No function name in
  rosnet 1.4.1 or `lib/simd.cyr` collides with rupantara's.
- **Speed.** Every `linear_fwd` shape rupantara runs is 0.3–14% faster on the
  AVX2 path. End to end the gain mostly washes out, as rosnet 1.4.1 reports for
  this power-limited CPU: the bench model's forward and decode step are
  2.4–4.5% faster, and GPT-2 widths are even (within ±1%). These are in-process
  A/B numbers (`docs/benchmarks.md`). Two `bench-history.sh` sessions minutes
  apart showed the model rows 4–7% slower; the A/B shows that is session drift.
- The DCE smoke binary grows from 33,488 to 38,784 B: the `simd` leaf and the
  AVX2 path.
- `cyrius.cyml`'s rosnet comment, `src/gpu.cyr`'s bit-identity note (it now
  names the AVX2 body), `state.md` and `docs/benchmarks.md` are updated.
- **`docs/development/roadmap.md` reorganized.** Completed milestones are
  removed: M0–M2, and M4 and M5, which the 0.5.2 sweep covered. The remaining
  work is planned as 0.6.x (consumers on real models), 0.7.x (the API shape the
  freeze will lock), 0.8.x (the freeze candidate) and the 1.0.0 cut.
  Architecture breadth (RoPE, RMSNorm, SwiGLU), the GPU and
  bit-contract-limited performance items, and ecosystem items move to a
  post-1.0, demand-gated backlog.
- New items found while planning:
  - a committed golden-dump gate;
  - a memory-lean batch forward. `ru_model_fwd`'s scratch reaches 6.84 GiB at
    GPT-2-small widths and T = 8192, past the 2 GiB allocation cap, and 6 GiB
    of it is attention probabilities the forward never re-reads;
  - pre-freeze decisions on how the config descriptor grows and where the GPU
    path lives.
- `state.md`, `CLAUDE.md` and the `src/gpu.cyr` comment point at the new
  sections.

## [0.5.2] - 2026-11-09

The P(-1) hardening, optimization and repair sweep, recorded in
[`docs/audit/2026-11-09-audit.md`](docs/audit/2026-11-09-audit.md). No public
signature changed. For valid input every output is bit-identical to 0.5.1: a
6,742-value raw-bits golden dump is byte-identical on x86_64, on aarch64
(qemu), and when built with cyrius 6.6.2.

### Fixed

- **Decoding past the context window wrote past the KV cache** (HIGH).
  `ru_model_fwd_row` at `pos >= T` returned 0 and appended each layer's K and V
  at `pos * Ckv`: into the next layer's region, and past the end of the buffer
  for the last layer's V. It also read past the learned position table. A
  position outside `[0, T)` now returns `RU_ERR_POS` before anything is
  written.
- **Configs were not validated.** `nh = 0` or `nkv > nh` divided by zero.
  `nh % nkv != 0` sent heads past the last K/V head, reading off the K/V rows.
  `C % nh != 0` left concat columns unwritten. `attn_bias = 2` read biases past
  the block. Sizes could wrap an i64. The new public `ru_cfg_check` rejects all
  of these, and every buffer size is now overflow-checked and capped at 2^56
  elements.
- **Token ids were not checked.** An id outside `[0, V)` read past the token
  embedding. Both forward entries now return `RU_ERR_TOKEN`.
- **Decode loops grew the heap without bound.** `ru_model_fwd_row` made 17
  allocations per token and `ru_model_fwd` 15 per call, all from a bump
  allocator that never frees: 106.5 MB per 1,000 steps at GPT-2 widths. The new
  `ru_model_fwd_s` and `ru_model_fwd_row_s` run on caller-owned scratch and
  allocate nothing (0 bytes over the same 1,000 steps). The allocating entries
  keep their behaviour but make one allocation per call.
- `ru_attn_fwd` silently ran learned-absolute attention for `pos_kind = 1`
  (RoPE). It now returns `RU_ERR_ARG`. `ru_argmax(…, 0)` read an empty row and
  now returns `RU_ERR_ARG`. `ru_attn_arena_size` divided by zero at `nh = 0`
  and now returns -1.
- Rejected calls write nothing: logits, probs and the KV cache keep their
  contents. Every error code is listed in `docs/api.md`.
- `tests/tcyr/gpu.tcyr` failed one case under aarch64, and 0.5.1 fails it too.
  `linear_fwd_gpu`'s padded-tile CPU fallback sends a ragged last tile's
  final `N % 4` columns through `linear_fwd`'s packed body, which is fused on
  aarch64. x86_64, the GPU target, is unaffected. The caveat is documented, and
  the test holds those columns to 1e-12 on aarch64 and every other element
  bit-exact. Every suite now passes under qemu-aarch64.

### Added

- `src/guard.cyr`: the error codes (`RU_OK`, `RU_ERR_CFG`, `RU_ERR_TOKEN`,
  `RU_ERR_POS`, `RU_ERR_ARG`, written as functions so the bundle still compiles
  on pre-6.7 cyrius) and overflow-checked size arithmetic.
- `ru_cfg_check`, `ru_model_fwd_s`, `ru_model_fwd_row_s`,
  `ru_model_scratch_count`, `ru_decode_scratch_count`.
- `docs/api.md`, `docs/benchmarks.md`, `SECURITY.md`, ADR 0002 (optimizations
  preserve bits) and ADR 0003 (validate at the model entries).
- **Tests: 59 → 164 assertions.**
  - `tests/tcyr/guard.tcyr` (78): validation and the no-write guarantee.
  - `tests/tcyr/reference.tcyr` (27): both attention cores held bit for bit to
    the 0.5.1 loops, kept verbatim in `tests/reference.cyr`, and the forward
    held within 1e-9 to an independent plain-loop implementation.
  - `tests/rupantara.fcyr`: 20,000 seeded fuzz rounds × 5 properties.
  - `tests/rupantara.bcyr`: 12 benchmarks.
  - `scripts/bench-history.sh` with `bench-history.csv`.
  - Eight planted bugs were all caught.

### Changed — faster, same bits

- **Attention 1.5×.** The PV accumulation is one `f64v_axpy` per key, and both
  cores run one shared per-head routine, so batch and decode cannot drift.
  - `ru_attn_core_fwd` (T=128, C=768, nh=12): 18.1 → 12.2 ms.
  - The cached row: 1.17 → 0.78 ms.
- **Embedding 9.9×** (201 → 20 µs), and the residual adds run on the same
  helper, `f64v_add`.
- The whole forward is 1.06× faster and a decode step 1.09×. See
  `docs/benchmarks.md`.

### Changed — CI, build, docs

- **Workflows.**
  - Actions are pinned by commit SHA.
  - The token is read-only by default; only the publish job can write.
  - `persist-credentials: false`.
  - The dist check now covers the `.deps` sidecar.
  - New gates: doc check, fuzz, benchmarks, the gpulayer build, and running
    the smoke binary.
  - The release fails if the bundle differs from the commit.
- **Lint and fmt** cover every Cyrius source, test helpers included. The
  Makefile gains `fuzz`, `bench` and `doc`.
- **Every public function is documented** (`cyrius doc --check` clean), and
  strict lint reports 0 warnings and 0 untracked deferrals.
- **The README, CLAUDE.md, `cyrius.cyml` description and ADR index** had
  drifted; they are corrected. The ADR index was another project's. The README
  and description claimed RMSNorm, which is not implemented.
- **Suites and programs** exit through `SYS_EXIT` and write through
  `sys_write`, not literal syscall numbers.

### Corrected

- **0.4.4 said "No change to the forward". It did change.** cyrius 6.6.13
  (ganita 1.2.11) replaced `f64_tanh` with fdlibm's `expm1` form, an accuracy
  fix. GELU differs by up to 2 ulp between builds on cyrius ≤ 6.6.12 and
  ≥ 6.6.13, and model outputs by up to 2.7e-13 relative. LayerNorm, softmax,
  `f64_exp` and `linear_fwd` did not move.
- attn11's parity test is unaffected: it compiles both sides with one
  toolchain. attn11's own GELU outputs will shift by these amounts when it
  moves off 6.6.2.

## [0.5.1] - 2026-11-09

A toolchain and dependency realign onto the latest releases. No change to the
forward's results or the API.

### Changed

- **Toolchain `6.7.9` → `6.7.18`** (through 6.7.10–6.7.17), the latest cyrius
  release. `src/` needed no code change. Suite **59/59** across 6 files,
  identical to 0.5.0. fmt and vet are clean, and lint stays at 0 warnings
  under 6.7.11's and 6.7.12's new lint rules. The DCE smoke binary shrinks from
  38,072 to 37,584 B. The 6.7.10–6.7.18 behaviour changes are almost all new
  compile-time refusals (generics, struct and pointer shapes, enums), plus
  runtime changes in net, TLS, thread-local slots and pam. rupantara uses none
  of these, and the build, the tests and the golden dump below confirm it.
- **`[deps.rosnet]` `1.2.0` → `1.2.2`**, the latest rosnet, built against
  6.7.18. 1.2.2 rewrites `linear_fwd`, the projection matmul behind every
  rupantara layer: one packed `f64v_axpy` per row step instead of
  `f64v_fmadd` per four elements. It is about 2.7× faster at 64×768×768.
  rosnet's ADR 0002 keeps each output's rounding sequence (on x86_64 the axpy
  is unfused `mulpd` + `addpd`), and rosnet's own golden dump is bit-identical.
  **Checked independently here.** A scratch golden dump recorded 6,742 raw f64
  bit patterns, built at 0.5.0 (6.7.9 + rosnet 1.2.0) and again at 0.5.1
  (6.7.18 + rosnet 1.2.2), and the two are byte-identical. The dump covers
  `ru_model_fwd` logits and probs, the cached `ru_model_fwd_row` decode and
  `ru_argmax`, over 6 configs (MHA ±bias, GQA, MQA, 3 blocks, odd V = 37 / C = 24,
  C = 64). It also covers `ru_ln_fwd`, `ru_gelu_fwd`, `ru_mlp_fwd`,
  `ru_softmax_fwd`, `linear_fwd` and `linear_fwd_gpu` at shapes with 1–3
  element vector tails. So the attn11 parity contract is untouched.
  rosnet's other 1.2.2 fixes are in its GPU profile and in `t_alloc(0)`, which
  rupantara does not call. rosnet now pulls tyche `1.2.2` in transitively.
- **Vendored `lib/` re-synced** (`cyrius lib sync --full`). It byte-matches the
  6.7.18 snapshot. `cyrius.lock` was regenerated from scratch: one line per git
  dep, trailer `cyrius 6.7.18`. `cyrius deps --verify` and `cyrius deps --locked`
  are clean. rupantara gitignores both `lib/` and the lock, so CI's fresh
  `cyrius deps` is not affected by rosnet 1.2.1's note that a moved pin, `lib/`
  and the lock must land together.
- **`src/gpu.cyr`'s bit-identity note** names `f64v_axpy` as `linear_fwd`'s body
  (it named `f64v_fmadd`). The argument it makes is unchanged.
- `dist/rupantara.cyr` changes only in its version line, the version constant
  and that comment. `dist/rupantara.deps` is unchanged.

## [0.5.0] - 2026-11-09

Moves rupantara onto the cyrius 6.7 series. No change to the forward or the API.

### Changed

- **Toolchain `6.6.20` → `6.7.9`** (through 6.7.0–6.7.8). `src/` needed no
  change. Suite **59/59** across 6 files, identical to 0.4.4. fmt, lint and vet
  are clean. The DCE smoke binary stays at 38,072 B.

  Upstream changes checked against rupantara's source (`src/`, `programs/`,
  `tests/`):
  - **6.7.0–6.7.8** reserve `trait`, `const`, `true`, `false`, `do` and `dyn`.
    rupantara uses none of them outside comments.
  - **6.7.3** makes `!` a real operator. Before that a lone `!x` compiled as
    `x`. rupantara has no `!` outside `!=`.
  - **6.7.9** makes unary `-` and `~` on a constant bind tighter, and
    **6.7.8–6.7.9** change how typed `*T` pointers step and dereference.
    rupantara has neither: its buffers are untyped addresses read with
    `load64` / `store64`.
  - **6.7.6** rounds every write into an `f32`. rupantara has no `f32`.
  - The stdlib functions the forward computes with did not change. In `math`,
    only `f64_parse` changed (a length-bounded `f64_parse_n` was added), and
    rupantara does not call it. `ganita` changed only its version line
    (`1.2.14` → `1.2.15`). So `f64_exp` and `f64_tanh` give the same results
    as before. That keeps the attn11 parity contract intact while attn11 is
    still on an older pin.
- **`[deps.rosnet]` `1.1.3` → `1.2.0`**, the rosnet release built against
  6.7.9. rosnet's `src/` is unchanged between the two tags. rosnet reports its
  CPU ops give byte-identical f64 results at 1.1.3 @ 6.6.20 and 1.2.0 @ 6.7.9,
  `linear_fwd` included. rosnet now pulls tyche `1.2.0` in transitively.
- **Vendored `lib/` re-synced** (`cyrius lib sync --full`). It byte-matches the
  6.7.9 snapshot. `cyrius.lock` was regenerated from scratch: one line per git
  dep, trailer `cyrius 6.7.9`. `cyrius deps --verify` is clean.
- `dist/rupantara.cyr` changes only in its version line and the version
  constant. `dist/rupantara.deps` is unchanged.

## [0.4.4] - 2026-11-09

A toolchain and dependency realign. No change to the forward.

### Changed

- **Toolchain `6.6.2` → `6.6.20`.** Suite **59/59** across 6 files, identical to
  the 6.6.2 baseline. fmt, lint and vet are clean. The DCE smoke binary grows
  from 37,752 to 38,072 B.
- **`[deps.rosnet]` `1.1.1` → `1.1.3`**, the rosnet release built against
  6.6.20. rosnet's CPU bundle changed only in whitespace between the two tags.
  The code changes are in its GPU backend, which rupantara does not use. So
  `linear_fwd` is unchanged and the attn11 parity contract is untouched. rosnet
  pulls tyche `1.1.1` in transitively. rupantara never calls `t_randn`, the one
  function that needs it.
- **Vendored `lib/` re-synced** (`cyrius lib sync --full`). It byte-matches the
  6.6.20 snapshot. This clears the warning that `./lib/` shadowed 11 pinned
  bundled libs (bayan, sakshi, niyama, sigil, sandhi, yukti, patra, vani, mabda,
  sankoch, yantra). `cyrius.lock` was regenerated from scratch, and
  `cyrius deps --verify` is clean.
- **`dist/` regenerated.** From 6.6.18, `cyrius distlib` lists only the stdlib
  leaves the bundle provably needs (compile-verified), and also writes them as
  `include` lines at the top of the bundle. `dist/rupantara.deps` goes from 11
  leaves to 2 (`math` and `ganita`). `linear_fwd` and the tensor helpers stay
  unresolved in the bundle, as before, so consumers still declare
  `[deps.rosnet]`.

### Fixed

- **`rupantara_version()` drifted again.** Through 0.4.3 it still returned `402`.
  It is now `404`, and the `smoke.tcyr` assertion moves with it. CI's docs job
  now also checks the packed constant in `src/blocks.cyr` against `VERSION`, so
  a third drift fails the build.

## [0.4.3] - 2026-09-11

### Changed

- **Toolchain `6.5.27` → `6.6.2`.** No source change; the value form needed none.
  Build, tests, and any bench/fuzz/distlib target the repo ships re-verified at the new pin.


## [0.4.2] — 2026-08-17

### Changed

- **Cyrius pin `6.4.72` -> `6.5.27`** (2026-08-17, ecosystem-wide ML/AI-arc realign ahead of
  the arc reopening). `cyrius lib sync --full` re-vendored the whole version-matched stdlib
  snapshot, clearing the toolchain-drift and `./lib/ shadows version-pinned` warnings.
  Suite **43/43** across 5 files, identical to the pre-bump baseline; the attn11 parity contract is untouched.

### Fixed

- **`rupantara_version()` had been stale since 0.4.1** — it still returned `400` (0.4.0) after
  that cut moved `VERSION` and the CHANGELOG but not the constant. `tests/tcyr/smoke.tcyr`
  asserted the stale value with a message naming 0.4.0, so the gate *confirmed* the drift
  rather than catching it. Now `402`, with the assertion and its message moved in step and a
  note in `src/blocks.cyr` requiring both to move on every cut.

### Changed

- **`[deps.rosnet]` `0.2.0` -> `1.1.1`** — the substrate-freeze propagation reaches rupantara.
  rosnet froze its public surface at **1.0.0** (2026-07-04) and added conv2d/conv1d at 1.1.0, and
  1.1.1 carries the toolchain realign plus its own tyche bump. rupantara consumes `linear_fwd` and
  the tensor helpers, all inside the frozen CPU bundle, so this is a tag realign with no behavior
  change and the attn11 parity contract is untouched. Verified the bump took, not merely built —
  vendored `lib/rosnet.cyr` moved to `1.1.1`. Suite **48/48**, unchanged.

## [0.4.1] — 2026-07-23

**AGNOS GPU offload (the 1.54.x GPU crown / C6): rupantara's f64 projection matmul can run on the AMD gfx90c
shader cores.** Additive and OFF by default — `linear_fwd_gpu` is a new peer of `linear_fwd`; `ru_mlp_fwd` /
`ru_block_fwd` are unchanged — so the CPU forward and the attn11 parity contract are untouched.

### Added
- **`src/gpu.cyr` — `linear_fwd_gpu(x, W, b, y, M, K, N)`**, a bit-identical peer of rosnet `linear_fwd` that
  tiles the matmul into 8×8×8 blocks and dispatches each on the AMD Cezanne gfx90c shader cores via the AGNOS
  ring-3 syscall `#83` (`gpu_dispatch_f64`), one tile per call, gathering strided sub-blocks CPU-side.
  **Bit-identical** (not tolerance) for the **bias-free, K≤8** regime: `#83` computes `C=A*B` unfused
  (`v_mul_f64` then `v_add_f64`, k-ascending) and `linear_fwd`'s f64 body is cyrius `EMIT_F64V_FMADD` = SSE2
  `mulpd+addpd` (also unfused, two roundings, same order), and K≤8 is a single k-tile (no cross-tile f64
  reassociation). On a non-AGNOS target, or when `#83` returns <0 (no GPU / boot self-test unproven), each
  tile falls back to `linear_fwd` — identical result, so the tiling is exercisable off-hardware. Returns the
  count of tiles that ran on the GPU. ⚠ K>8 (cross-tile accumulation) is a ~1 ULP tolerance match, not
  bit-exact — a follow-on; bias must be 0 (the association would otherwise change).
- **`programs/gpulayer.cyr` — the crown proof.** Runs a real bias-free MLP up-projection
  `linear_fwd(x, Wfc, 0, fc, 8, 8, 32)` (the first op of `ru_mlp_fwd`) twice — CPU `linear_fwd` vs
  `linear_fwd_gpu` — on deterministic **fractional** f64 data (products not exactly representable, so a match
  proves the GPU rounds exactly like the CPU) and byte-compares the 2048-byte outputs. Exit code is the
  oracle: **95** = byte-identical AND all 4 tiles on the GPU (crown); **96** = byte-identical, 0 GPU tiles
  (host/QEMU — plumbing proven, no GPU); **90** = byte mismatch (the guard against a silently-wrong gather).

### Verified
- **Tiling bit-identical on host** (2026-07-23): `build/gpulayer` exits **96** — `linear_fwd_gpu` (CPU-tiled)
  is byte-for-byte equal to the production `linear_fwd` over the full 8×32 output, proving the gather/scatter
  arithmetic. Both `programs/gpulayer.cyr` and `programs/smoke.cyr` build clean `--agnos`.
- **CROWN PROVEN ON IRON** (2026-07-23): `run /bin/gpulayer` → **`exit 95`** on archaemenid (AMD Cezanne) —
  the outputs were byte-identical AND all 4 tiles dispatched on the GPU, so a real rupantara MLP up-projection
  matmul executed on the gfx90c shader cores, bit-identical to the CPU `linear_fwd`. This is the AGNOS 1.54.x
  GPU crown (C6) — the first ML layer's matmul on the shader cores. Tracked in agnosticos
  `iron-nuc-zen-log.md#tracker-156x-ml-crown`.

## [0.4.0] — 2026-07-02

**KV-cache decode (M2) + whole-forward parity proof.** rupantara now runs an
incremental cached decode **bit-identical** to the uncached forward, and its whole
`ru_model_fwd` composition is **proven bit-identical** to attn11's `model_forward`.
Additive over 0.3.0 (new `ru_*_row` / `ru_decode_*` / `ru_argmax` surface; no breaking change).

### Added
- **M2 — KV-cache decode** (`src/decode.cyr`). Incremental single-token forward:
  `ru_attn_core_fwd_row` / `ru_attn_fwd_row` (single-row causal attention core +
  Q/K/V/O projections, appending to per-layer K/V caches — ported from attn11
  `attn_*_fwd_row`), `ru_model_fwd_row` (one decode step: embed@pos → pre-norm
  blocks over the caches → final LN → weight-tied head), `ru_decode_kv_count` +
  `_ru_kv_k`/`_ru_kv_v` (caller-owned cache layout `[K:NL·T·Ckv][V:NL·T·Ckv]`), and
  `ru_argmax` (greedy next-token). Reuses `ru_ln_fwd`/`ru_mlp_fwd`/`ru_head_fwd_row`
  on one row; learned-absolute positions, causal MHA/GQA (M1 scope). **Bit-identical
  to the uncached path:** `tests/tcyr/decode.tcyr` asserts cached decode ==
  `ru_model_fwd` bit-for-bit (`diffs==0`) across 4 configs (MHA ±bias / GQA `nkv<nh`
  / MQA `nkv=1` / 1–3 blocks) + a greedy-generation smoke. Suite 43 → **48**.

### Verified
- **Whole-forward parity vs attn11 — PROVEN bit-identical** (2026-07-02). A new
  `test_rupantara_parity` in **attn11's** grad-check suite feeds attn11's `g_params`
  directly into `ru_model_fwd` and asserts the logits match attn11's own
  `model_forward` **bit-for-bit** (`diffs==0`, `maxrel=0.000000000`) across 4 configs
  (MHA ±bias / GQA `nkv<nh` / MQA `nkv=1` / 1–3 blocks), in one binary — no offline
  compare. This closes the 0.3.0 "Known limitations": rupantara's **composition** ops
  (`ru_embed_fwd`/`ru_head_fwd`/`ru_model_fwd`/…), not just the delegated leaf ops,
  are now cross-validated against attn11. No rupantara code change — the proof lives
  where both forwards coexist (attn11 links `lib/rupantara.cyr`). attn11 suite 1057 green.

## [0.3.0] — 2026-07-02

**Re-fold — `ru_*` namespacing + attn11 consumes rupantara's leaf ops.** The full
op surface is namespaced so attn11 can link rupantara, and attn11 now delegates its
CPU leaf forward (LayerNorm / GELU / causal attention core) to rupantara — **proven
bit-identical** by attn11's 1049 grad-checks green in one binary (the real parity
gate, no offline compare).

### Breaking
- **Public forward ops renamed to `ru_*`.** Consumers calling the 0.2.0 bare names
  (`ln_fwd`, `gelu_fwd`, `attn_fwd`, `model_fwd`, `embed_fwd`, `head_fwd`,
  `head_fwd_row`, `mlp_fwd`, `block_fwd`, `softmax_fwd`, `attn_core_fwd`,
  `attn_arena_size`) must switch to the `ru_`-prefixed forms (`ru_ln_fwd`, …).
  **Migration:** prefix the call site with `ru_`. Numerics are unchanged — pure rename.

### Changed
- **`ru_*` / `_ru_*` namespacing of the full op surface** (the re-fold
  prerequisite). Renamed all 12 public forward ops to `ru_` (`ru_ln_fwd`,
  `ru_gelu_fwd`, `ru_attn_core_fwd`, `ru_attn_fwd`, `ru_mlp_fwd`, `ru_embed_fwd`,
  `ru_block_fwd`, `ru_model_fwd`, `ru_head_fwd`, `ru_head_fwd_row`,
  `ru_softmax_fwd`, `ru_attn_arena_size`) and all 28 colliding private helpers to
  `_ru_` (`_ru_at_*`, `_ru_o_*`, `_ru_eps_ln`, `_ru_gelu_*`, `_ru_blk*`,
  `_ru_emb_end`). Rename only — **bit-identical**, `make test` = 43/43, `dist`
  regenerated. Motivation: Cyrius has no module-private scoping and *silently
  shadows* duplicate `fn`s (last-def-wins, warn-only), so `comm -12` vs attn11 had
  to reach **empty** before attn11 could link rupantara. **API note:** consumers
  now call `ru_*` (breaking vs 0.2.0's un-prefixed names) — pre-1.0, surface still
  moving.

### Added
- **attn11 re-fold (leaf ops) landed** (cross-repo; 2026-07-02). attn11 added
  `[deps.rupantara]` + `include "lib/rupantara.cyr"` and now delegates the CPU
  bodies of `ln_fwd` → `ru_ln_fwd`, `gelu_fwd` → `ru_gelu_fwd`, and
  `attn_core_fwd` (causal, `g_bidir==0`) → `ru_attn_core_fwd`, keeping its GPU +
  diffusion branches. attn11's full grad-check suite is **1049 green in one
  binary** with the delegation → those three leaf ops are **proven bit-identical**
  (the real parity gate, no offline compare). See `docs/development/refold-plan.md`.

### Known limitations (scope — honest)
- The **composition** ops (`ru_embed_fwd` / `ru_head_fwd` / `ru_model_fwd` / …) are
  *not* cross-validated against attn11 (attn11 keeps its own — incompatible
  global-reading signatures + training concerns). A rupantara↔attn11
  whole-`ru_model_fwd` parity fixture is the true M1-acceptance gap; do it before
  anukūlana's fidelity gate relies on `ru_model_fwd`.

## [0.2.0] — 2026-07-02

**M1 (rupantara side complete) — the transformer forward, extracted from attn11.**
First tagged release: the standalone GPT-2-shaped forward runs green, bit-identical
by construction to attn11 (the cross-repo parity run is the remaining step above).

### Added
- **Leaf ops** ported bit-identical from attn11 `ops.cyr`: **LayerNorm**
  (`src/norm.cyr:ln_fwd`, ε=1e-5 mean/var, caches mean+rstd) and **GELU**
  (`src/act.cyr:gelu_fwd`, tanh-approx c=√(2/π) a=0.044715). Names kept identical
  to attn11 so the eventual re-point is a clean drop-in.
- **`rosnet` 0.2.0 dependency** (`[deps.rosnet]`, `dist/rosnet.cyr`) — supplies
  `linear_fwd` (the Q/K/V/O + MLP projections) and `t_alloc`/`t_zero`/`tget`/`tset`.
  Same tag attn11 pins, so the matmul feeding the forward is bit-identical on both
  sides (the parity contract).
- **Attention forward** (`src/attn.cyr`) ported bit-identical from attn11
  `src/attn.cyr`: `attn_core_fwd` (causal scaled-dot-product, log-sum-exp softmax,
  GQA head-sharing, 4-lane `f64v_fmadd` dot + PV axpy) and `attn_fwd` (Q/K/V via
  `linear_fwd` → core → output proj). Forward-only arena (`attn_arena_size`) with
  the `_at_Qc`..`_at_concat` sub-pointers identical to attn11 (its full arena drops
  in unchanged). GPU / bidirectional-diffusion / RoPE paths dropped (learned-abs,
  CPU-only; RoPE is a later increment carried as the `pos_kind` param).
- **MLP forward** (`src/mlp.cyr:mlp_fwd`): `linear_fwd` → `gelu_fwd` → `linear_fwd`.
- **Embedding forward** (`src/embed.cyr:embed_fwd`): token lookup + learned
  ABSOLUTE positional embedding (from attn11 `embed_fwd_n`).
- **Weight-tied LM head + softmax** (`src/head.cyr`): `head_fwd_row`/`head_fwd`
  (logits[v] = f · tok_emb[v], the same 4-lane SIMD dot as attn11) and
  `softmax_fwd` (row-wise max-subtracted softmax — the probability half of
  attn11's `softmax_xent_fwd`).
- **Pre-norm block + block-stack model forward** (`src/blocks.cyr`): a caller-owned
  packed-parameter layout (byte-identical to attn11's MHA/dense block) + config
  descriptor (`ru_cfg_init`/`ru_params_count`); `block_fwd`
  (x' = x + Attn(LN(x)); x'' = x' + MLP(LN(x')), in-place-safe) and `model_fwd`
  (embed → NL blocks → final LN → weight-tied head → softmax). No dropout — this
  is the inference forward, bit-identical to attn11's `model_forward` with dropout
  off. GPT-2 pre-norm decoder (Vaswani 2017 / Xiong 2020 / Radford 2019).
- Tests: `tests/tcyr/attn.tcyr` (**12** — attention known-answer + identity-proj)
  and `tests/tcyr/forward.tcyr` (**21** — embed/mlp/head/softmax leaf checks +
  `model_fwd` plumbing parity [zeroed-weight pass-through == embed→LN→head,
  byte-identical] + attention-contributes + softmax-normalization). Suite total **43**.

## [0.1.0] — Unreleased (folded into the 0.2.0 first release)

**M0 — buildable scaffold.** Repo skeleton for the transformer-forward library
extracted from attn11. Never tagged on its own — 0.2.0 is the first release.

### Added
- Scaffold: `cyrius.cyml` (lib; pin 6.3.27), `src/lib.cyr` include chain,
  `src/blocks.cyr` (version probe), `programs/smoke.cyr` link-check,
  `tests/tcyr/smoke.tcyr` (1 assertion), CI + release workflows, docs, Makefile.
