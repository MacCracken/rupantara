# rupantara — Roadmap

> **For a secondary agent picking this up cold.** Read this + `CLAUDE.md`
> (conventions) + `docs/adr/0001-rupantara-scope.md` (scope) + `docs/api.md` (the
> surface). rupantara is the transformer **forward** library extracted from attn11 —
> not training, not tensors, not the importer. The surface is frozen since 1.0.0
> (`STABILITY.md`), so everything below is **additive**.
>
> This file is **future work only**. What shipped is in
> [`CHANGELOG.md`](../../CHANGELOG.md), where things stand now in
> [`state.md`](state.md), and why in [`docs/adr/`](../adr/).

Two consumers run on 1.0.0 (2026-12-22). attn11 runs its leaf ops through rupantara and
holds rupantara's forward to its own, bit for bit. anukūlana runs GPT-2, SmolLM2 and
TinyLlama on it.

---

## Working agreement

- **Build/test:** `make build` · `make test` · `make test-aarch64` (qemu) ·
  `make fuzz` · `make bench` · `make dist`. The pin is in `cyrius.cyml`.
- **Flat modules:** stdlib includes only in `src/lib.cyr`; `src/*.cyr` flat. New
  module → `src/lib.cyr` + `cyrius.cyml [lib].modules` (dep order). The LSP flags
  cross-module symbols as "undefined" in standalone files — flat-module pattern;
  the build is authoritative.
- **Definition of done each bite:** `make test` and `make fuzz` green ·
  `make fmt-check` clean · `make lint` no `warn ` · `make doc` clean ·
  `make dist` regenerated · CHANGELOG `[Unreleased]`.
- **Do NOT bump VERSION or git** — the maintainer cuts releases; work accretes
  under `[Unreleased]`. There are no release candidates (the maintainer's decision,
  2026-12-21): both consumers ran on the exact 1.0.0 bundle before its cut, and
  repairs ship as patches.
- **Cross-repo work** (attn11, anukūlana) is listed here so the plan is
  complete, but each item needs the maintainer's explicit go. Do not edit
  another repo without it.

## Discipline

- Cyrius-native, no BLAS/libc/autodiff. The correctness gate is **bit-identical
  parity with attn11's forward**. Any op ported from attn11 must reproduce
  attn11's numbers.
- **Optimizations keep every output bit-identical** (ADR 0002). Gate a kernel
  change with the oracles in `tests/reference.cyr` and the committed golden
  gate (`tests/tcyr/golden.tcyr`; `make test` and `make test-aarch64`).
  Re-bless it (`make golden-bless`) only for a reviewed numerical change that
  the CHANGELOG names.
- **Model entries validate, leaf kernels trust** (ADR 0003). New entries return
  `RU_ERR_*` and write nothing on a rejection.

---

## Start here

### 1. Compute logits only for the last prompt token

**Wrong today.** Feeding a prompt through the KV cache pays for an output nobody reads.
`ru_model_fwd_row_s` ends every step with `ru_head_fwd_row` over the whole vocabulary, but
a prompt needs only its last token's logits. `ru_model_fwd_n_s` likewise writes logits for
all `n` rows. Measured on 2026-12-22, on a busy machine, at GPT-2-small's sizes:

- one decode step takes 133 ms, and the head is 71 ms of it (54 %);
- in a 32-token `ru_model_fwd_n_s` the head is 2.31 of 4.14 s (56 %).

**Approach.** New entries beside the old ones. A 0 `logits` pointer is documented to return
`RU_ERR_ARG`, so it can't be given a new meaning. In this order:

- **A decode step without logits.** It appends the token's K/V and stops. In
  `_ru_model_fwd_row_core` the final norm and the head are the last two steps, and nothing
  else reads them, so leaving them out can't change the cache. This is what a caller that
  feeds a prompt token by token needs, such as anukūlana's `anuk_greedy`.
- **A batch forward that writes the last row's logits only,** for a caller that scores a
  whole window.
- **Later: a prompt pass that fills the KV cache in one batch.** It is the case where a
  threaded `linear_fwd` pays (see "After that").

This is standard practice. Transformers has `logits_to_keep` because "only last token
logits are needed for generation"
([docs](https://huggingface.co/docs/transformers/model_doc/olmo2)).

**First step.** Split `_ru_model_fwd_row_core` before the final norm, and add the entry with
the checks `_ru_decode_args` makes, less the logits one. The scratch size stays
`ru_decode_scratch_count`. Document the entry in `docs/api.md`. Like every model entry it
returns `RU_ERR_*` and writes nothing on a rejection (ADR 0003). `make bench` has no row that
feeds a prompt token by token, so add one to `tests/rupantara.bcyr`, old way and new.

**Tried** (scratch copy, 2026-12-22, quiet machine). The step that stops before the final
norm, used for every prompt token but the last, takes 128 tokens at GPT-2-small's sizes from
8.35 to 4.41 s. On 40 tokens of a small config with RMSNorm, RoPE, SwiGLU, an untied head,
QK-norm and shared K/V heads it goes from 32.8 to 23.3 ms. In both, 0 words of the KV cache and
0 of the last logits differ. The batch form was not tried.

**Done when**, for GPT-2-shaped and llama-shaped configs:

- after a prompt fed the new way, the KV cache and the next step's logits equal today's, bit
  for bit;
- a 128-token prompt at GPT-2-small's sizes takes about half the time, in the same `make bench`
  session;
- `tests/tcyr/golden.tcyr` is unchanged on both targets.

**Consumer:** anukūlana, whose roadmap has the matching item.

### 2. A head dimension of its own in the config descriptor

**Wrong today.** Every head is `C / nh` wide. Many current small models set it apart. For
MiniCPM5-1B it is 128 with width 1536 and 16 heads (`C / nh` is 96). For Qwen3-0.6B and
Qwen3-Embedding-0.6B it is 128 with width 1024 and 16 heads (`C / nh` is 64). anukūlana has
to refuse all three. All are Apache-2.0.

**Approach.** Use descriptor slot 17, reserved today: 0 keeps `C / nh`, any other value is
the head dimension `hd`. `STABILITY.md` allows a new block piece on a reserved slot. A second
set of model entries would double the frozen surface for one number. Write an ADR, because
the packed parameter layout depends on it.

With `A = nh · hd`, the shapes become: Wq `C × A`, Wk and Wv `C × (nkv · hd)`, Wo `A × C`,
and the query bias `A` wide. Add two public helpers, `ru_cfg_hd(cfg)` and one for `A`, and a
setter for the slot beside `ru_cfg_set_qk_norm`: consumers fill the slots through setters.

**What to watch:**

- **The division `C / nh` is on 15 code lines.** They are in `_ru_attn_core`, `ru_attn_fwd`
  and `_ru_attn_fwd_lean` (`src/attn.cyr`); `ru_cfg_ckv`, `_ru_cfg_ext_ok`, `_ru_qkn_w`,
  `ru_o_kgain`, `_ru_blk_c` and `_ru_attn_m` (`src/blocks.cyr`); `ru_attn_core_fwd_row`,
  `ru_attn_fwd_row` and `_ru_attn_row_m` (`src/decode.cyr`); `_ru_arena_c` and
  `_ru_lean_arena_c` (`src/guard.cyr`); and `ru_rope_fwd` (`src/rope.cyr`).
- **Most frozen leaves need no new signature.** `ru_attn_core_fwd`, `ru_attn_core_fwd_row`,
  `ru_rope_fwd` and `ru_attn_arena_size` use their `C` (`width` in `ru_rope_fwd`) only as the
  heads' total width. The model entries can pass `A` there, and those lines stay as they are.
- **Scratch is sized by `C`.** The query and concat rows need `A`: in `_ru_decode_scratch_c` and
  the pointers `_ru_model_fwd_row_core` takes from it (`src/decode.cyr`), and in the arena part of
  `_ru_model_scratch_n` (`src/blocks.cyr`).
- **The plain leaves can't carry `A`.** `ru_attn_fwd`, `ru_attn_fwd_row` and
  `ru_attn_gate_fwd` take one width, `C`. So a config with its own head dimension must always
  take the modern path (`_ru_attn_modern` returns 1).
- **Refuse the gate together with slot 17.** The gate writes `A` values per row into a
  scratch buffer of `C` per row, so `A > C` would run past it.
- **`_ru_attn_dims_ok` requires `C % nh == 0`.** That rule must not apply when `hd` is given.
- **`ru_block_fwd` callers size the arena themselves.** Say in `docs/api.md` that it becomes
  `ru_attn_arena_size(T, A, nh, nkv)`.

**First step.** Add `ru_cfg_hd` in `src/blocks.cyr` and route `ru_cfg_ckv`, `_ru_qkn_w`,
`ru_o_kgain` and the other `ru_o_*` offsets through it, with slot 17 still refused and the
goldens unchanged. Then the attention, decode, guard and scratch code. Accept the slot in
`_ru_cfg_ext_ok` last.

**Done when:**

- with slot 17 at 0, the goldens and attn11's parity test are unchanged on x86_64 and
  aarch64;
- with `hd` set above and below `C / nh`, with fewer K/V heads and with QK-norm, decode equals
  batch bit for bit, and both agree with an independent naive forward in
  `tests/tcyr/arch.tcyr`. attn11 has no such option, so its parity test can't check this;
- an odd `hd` under RoPE, a negative `hd` and an `A` that overflows the size caps are refused
  with nothing written;
- anukūlana's float64 fixture for MiniCPM5-1B passes. That is the outside check. Its published
  parameter count, 1,080,632,832, matches `A = 2048`.

**Sources:** the configs of
[MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B/resolve/main/config.json),
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/config.json) and
[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/resolve/main/config.json).

## After that

### Threads: rupantara's part is the output head

**Wrong today.** The whole forward runs on one CPU thread.

**Whose work it is.** A threaded `linear_fwd` is rosnet's. Its design and its standing are in
`rosnet/docs/development/roadmap.md` under threads; don't plan it here. The one condition this
library sets is that a split never divides one output's sum, so that no bit moves (ADR 0002).
rosnet's part alone is not enough: with the head on one thread, even a free `linear_fwd` would
make a GPT-2 forward only about 1.7 times faster.

**Approach.** In `ru_head_fwd_row` each logit is its own dot product, so any split of the
vocabulary keeps the bits. This needs nothing from rosnet. Do it after item 1 above, when one
row per step is left. That row is still about half of a decode step over the first hundred
positions, and 33 of 90 ms at position 1,023 (2026-12-22, quiet machine).

**Tried.** A prototype ran the existing `ru_head_fwd_row` on equal slices of the vocabulary,
one per thread started for the call. For one row of 50,257 logits at `C = 768`, in ms, best of
15 or 25 calls on 2026-12-22:

| Threads | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Busy machine | 69.9 | 36.1 | 19.3 | 10.3 | 10.7 |
| Quiet machine | 31.8 | 16.4 | 8.9 | 7.5 | 7.8 |

No logit differed in any bit at any count. On a quiet machine four threads give most of the gain.

**Keep it opt-in:**

- a new entry with a thread count; the serial entry stays the default;
- the stdlib `thread` leaf in the bundle's sidecar would reach every consumer (the sidecar is
  `math` and `ganita` today), so put it in a separate distlib profile or an opt-in module;
- where `THREADS_CONCURRENT` is 0, as on AGNOS today, run the serial path.

**First step.** The threaded single-row head as an opt-in module, with a test that compares it
with the serial one at 1, 2, 3, 4, 8 and 16 threads, including a vocabulary smaller than the
thread count.

**Done when** the goldens are the same at 1, 2, 4 and 8 threads, and a consumer that doesn't opt
in gets the same sidecar as today. In one `make bench` session, the GPT-2 decode step at
position 1,023 must be at least 1.3 times faster on eight threads. The quiet numbers above
predict 1.4 there, and 1.6 over the first hundred positions.

## Waiting (the backlog)

Nothing here is scheduled. Each item lands when a consumer needs it, additively on the 1.0
surface. Each gets its own ADR if it touches the bit contract. Items without a named consumer
have none today.

### Architecture breadth

- **RoPE scaling,** on descriptor slot 12, which refuses every value today. There are two rules
  to choose from, and each is its own value:
  - **YaRN** ([paper](https://arxiv.org/abs/2309.00071)). Waits for anukūlana to choose
    [Bonsai-1.7B](https://huggingface.co/prism-ml/Bonsai-1.7B-gguf) (factor 4 over a context of
    8,192; Apache-2.0), which would come after its Qwen3 work.
  - **llama 3.1's rule.** Waits for a consumer that wants Llama 3.2. None has asked, and that
    model is under Meta's community licence.
- **OLMo 2's QK-norm form,** on slot 15's reserved value 2. The value alone opens no model:
  OLMo 2 also puts RMSNorm "after the attention and feedforward layers rather than before"
  ([docs](https://huggingface.co/docs/transformers/model_doc/olmo2)), which is a second change
  to the block. Waits for a consumer that wants to import it.
- **Layers without RoPE.** SmolLM3-3B leaves RoPE out of every fourth layer
  ([config](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/resolve/main/config.json)). Its
  config has both an interval and a list with one entry per layer; a loader should read the
  list. Waits for a consumer that wants to import it.
- **`ru_attn_fwd` with `pos_kind = 1`.** It still rejects it, because the standalone entry has
  no base argument. The model entries take RoPE from the descriptor. Waits for a caller of the
  standalone entry that uses RoPE.

### GPU

- **`linear_fwd_gpu` at K > 8 or with a bias.** Those shapes need cross-tile accumulation in
  `linear_fwd`'s order to stay bit-exact (ADR 0002). Today they hand the whole problem to the
  CPU. Waits for attn11, whose AGNOS build is the one caller.
- **Fallback tiles that are exact on aarch64.** The CPU fallback would use exact-shape tiles,
  which first needs the padded gather/scatter check in `programs/gpulayer.cyr` to move off the
  fallback (see `src/gpu.cyr`). Waits for a caller on aarch64.

### Performance under the bit contract

- **Scratch alignment.** Moving the model forward's scratch block between 0 and 24 bytes off a
  64-byte boundary moved its time by up to ±5 % (0.951 to 1.064, `docs/benchmarks.md`). The
  allocating entries could align their own block, and the `_s` docs could ask callers to.
  Alignment changes no arithmetic, so no bits move. Small and safe: take it with the next
  change to the scratch code.
- **The scores and LM-head dots.** Both are 4-lane `f64v_fmadd` chains. No order-preserving way
  to pack them was found in 0.5.2. Waits for a new idea, not for a consumer.
- **AVX2 in rupantara's own kernels.** rosnet 1.4.1's `linear_fwd` already has an unfused AVX2
  path, through a runtime CPU check and the stdlib `simd` leaf. The attention and head dots
  could follow if their 4-lane order is kept. Waits for a consumer still short of speed after
  the threaded head.
- **A faster `tanh` and `exp`.** GELU's `tanh` and the softmax's `exp` are most of their
  kernels: `exp` is about two thirds of `ru_softmax_fwd`, which is a third of anukūlana's
  head-adapter step (`docs/benchmarks.md`). Either change moves bits, so it waits for a parity
  decision with attn11; anukūlana is the one who asked.
  - ganita's proposed correctly rounded tier (from impetus's `crmath`) would give an `exp` that
    is portable and correctly rounded. That would also close the 1-ulp gap between x86_64 and
    aarch64.
  - Its speed against the builtin has not been measured. Measure that first.

### Serving

- **Batched multi-sequence decode.** Waits for a consumer that serves several streams; hoosh's
  model-load seam would be the one.

### Ecosystem

- **Pin CI's cyrius installer to the release** instead of `main`. Waits for a decision by the
  maintainer across repos: rosnet and the sibling repos do the same today.

## Looked at and not worth it

- **Cache blocking the matrix products.** 0 to 8 % faster in a prototype (2026-12-22, busy
  machine), same bits. Not enough for the code it adds.
- **Blocking the head over the vocabulary.** About 6 % faster in two runs and slower in the
  third. Skipping it (item 1) and splitting it across threads gain far more.
- **Hybrid blocks** (Qwen3.5, Gemma 4, LFM2, Falcon-H1). They mix in recurrent, convolution or
  sliding-window layers. Each is a new forward, not a new descriptor value.
- **f32 parameters in rupantara alone.** Every product runs through rosnet's `linear_fwd`, which
  has no f32 path. It would have to start there.

## Out of scope (ADR 0001) — keep the boundary

- **Training and backprop:** attn11.
- **Tensors:** rosnet.
- **Pretrained import and LoRA:** anukūlana.
- **The weight format:** tula.
- **The sampler zoo** (temperature, top-k, top-p, beam): the Autoregressive
  Type-2 reference. rupantara provides greedy `ru_argmax`.

---

## Gates / relations

- **Deps:** `rosnet` (`linear_fwd`, `t_alloc`, `t_zero`) and the stdlib's `math`
  and `ganita`. CPU f64, plus the AGNOS GPU tile path.
- **Cross-repo:** changes to attn11 or anukūlana each need the maintainer's go.
- **Consumers:**
  - anukūlana (Type-3 import);
  - attn11 (its leaf ops, and the parity test);
  - the model-load seam (planned; hoosh holds it for now, and murti is only its reserved name).

  Keep the forward API stable for them.
- **Ecosystem:** the AGNOS planning docs `type3-weight-import.md` (gap #1, where
  rupantara is the transformer-forward prerequisite) and
  `software-port-path.md`.

## Small corrections to make

- `docs/development/state.md`: "Open: the consumers' moves to 1.0.0" is done (attn11 1.19.1,
  anukūlana 1.10.2). "Next" describes this file as the 0.6 → 1.0 plan.
- `CLAUDE.md`, last paragraph: it says this file holds "the 0.6 → 1.0 plan and the post-1.0
  backlog". It holds open work only.
- `docs/development/issues/2026-12-12-attn11-modern-block-forward-leaves.md`, header: "Open,
  cross-repo: anukūlana's llama import" shipped in anukūlana 1.8.0.
- `src/gpu.cyr`, header comment: "(docs/development/roadmap.md, Backlog)" is now this file's
  "Waiting (the backlog)", under GPU.
