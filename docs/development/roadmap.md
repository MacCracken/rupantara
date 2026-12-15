# rupantara — Roadmap (0.6 → 1.0, then the backlog)

> **For a secondary agent picking this up cold.** Self-contained plan. Read this
> + `CLAUDE.md` (conventions) + `docs/adr/0001-rupantara-scope.md` (scope) +
> `docs/api.md` (the surface) + `docs/development/state.md` (where it stands).
> rupantara is the transformer **forward** library extracted from attn11 — not
> training, not tensors, not the importer. Pre-1.0: surface may move, no freeze
> until v1.0.

## Where it stands (0.6.2)

The GPT-2-shaped forward and KV-cache decode are done. That covers MHA/GQA/MQA
attention, the GELU MLP, LayerNorm, learned positions and the weight-tied head.
Both are bit-identical to attn11's forward: attn11's `test_rupantara_parity`
checks it, and attn11's leaf ops run through rupantara.

The model entries validate their input, and allocation-free caller-scratch
entries exist. A fuzz harness, benchmarks and a security audit are in place.

0.6.0 shipped the rupantara side of 0.6.x:

- the committed golden gate, with an aarch64 CI job;
- the variable-length forward;
- the lean model scratch;
- GPT-2-small throughput.

0.6.1 added `ru_gelu_fwd_t`, attn11's filed proposal. Both consumers are on 0.6.1
(attn11 1.15.3, anukūlana 1.5.1), and anukūlana's GPT-2 fidelity gate is green
through it.

0.6.2 repaired the filed issues:

- attn11's modern-block forward leaves (RMSNorm, RoPE, SwiGLU, the gate) are
  ported, bit-identical to attn11 1.18.1 (ADR 0004);
- the 29 layout helpers anukūlana uses are pinned by a test;
- the softmax is 5.6% faster, bit for bit.

Every existing output keeps its bits.
Completed work is recorded in `CHANGELOG.md` and `docs/development/state.md`,
not here.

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
  under `[Unreleased]`.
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

## 0.6.x — consumers on real models (complete)

Done 2026-11-09. Shipped in rupantara 0.6.0 and 0.6.1; recorded in `CHANGELOG.md` and `state.md`.

- **Both consumers are on 0.6.1:** attn11 1.15.3 and anukūlana 1.5.1.
- **The run-length repack is gone.** anukūlana imports once at the full context and runs
  `ru_model_fwd_n`.
- **The fidelity gate is green through rupantara** on the real GPT-2: worst maxrel 1.049e-6.

## 0.7.x — the API shape the freeze will lock

**Goal:** make every decision that would be expensive to change after 1.0.

- **An extensible config.** The descriptor is a fixed `i64[8]`, and anukūlana
  allocates exactly 64 bytes for it. The modern block needs fields, as the
  attn11 filing lists them
  ([`issues/2026-12-12-attn11-modern-block-forward-leaves.md`](issues/2026-12-12-attn11-modern-block-forward-leaves.md)).
  Its leaves landed in 0.6.2 and take these values as arguments today.
  - **The fields to reserve, 0 meaning the GPT-2 default:**
    - the norm kind and its eps (1e-5 and 1e-6 are both common);
    - the position kind (`pos_kind = 1` is RoPE), the RoPE base (10000 or
      500000), and a slot for llama 3.1's frequency scaling;
    - the MLP kind (F is already a field);
    - the untied head;
    - QK-norm, and its form if both Qwen3's (per head) and OLMo 2's (full
      projection) are wanted;
    - the attention gate.
  - **Decide the biases:** keep zeroed slots for RMSNorm's beta and the SwiGLU
    biases, as attn11 does, or drop them from the layout. Record it, with the
    layout of the new parameters. attn11 appends them (`_o_tail`, then the head
    after `lnf_b`), and matching its offsets keeps the parity gate simple.
  - **anukūlana's constraints**
    ([`issues/2026-11-09-anukulana-uses-29-layout-helpers.md`](issues/2026-11-09-anukulana-uses-29-layout-helpers.md)):
    - slots 0–7 keep their meaning: anukūlana stores them in every checkpoint;
    - its frozen 1.x API takes a caller-allocated 64-byte `cfg`, so a larger
      required descriptor is a 2.0 change for it. Prefer an additive path: new
      slots that default when absent, or a separate extension block.
      `ru_cfg_slots()` sizes any larger form.
  - Migrate the consumers in the same release.
- **Public names for the layout helpers.** anukūlana uses **29** underscore
  helpers as the layout API, listed in
  [`issues/2026-11-09-anukulana-uses-29-layout-helpers.md`](issues/2026-11-09-anukulana-uses-29-layout-helpers.md)
  and in `docs/api.md`:
  - 8 config readers (`_cfg_*`);
  - 13 block offsets (`_ru_blk_base` and `_ru_o_*`);
  - 4 model pointers (`_p_*`);
  - 4 bias pointers (`_b?`).

  `tests/tcyr/layout.tcyr` pins all 29 by name and value. Either freeze them as
  they are, or give them public names and keep the underscore names as aliases
  through 1.x. anukūlana moves to the public names in the release that adopts
  them.
- **The allocating entries.** `ru_model_fwd` and `ru_model_fwd_row` allocate
  on every call from an allocator that never frees. Keep them as a documented
  convenience, or deprecate them in favour of the `_s` entries.
- **Where the GPU path lives.** `linear_fwd_gpu` is AGNOS-only, not reentrant,
  bit-identical only on x86_64, and ships in the main bundle. Either move it to
  a `[lib.gpu]` profile (`dist/rupantara-gpu.cyr`, rosnet's split) or mark it
  outside the frozen surface.
- **The reproducibility promise.** Decide what 1.x guarantees:
  - across cyrius pins (the 6.6.13 `tanh` change moved GELU by up to 2 ulp);
  - across targets (aarch64's fused FMLA);
  - who re-blesses the golden gate, and when.
- **Acceptance:** each decision is recorded (an ADR or `docs/api.md`) and the
  consumers are migrated.

## 0.8.x — freeze candidate

- **`STABILITY.md`**, the 1.x promise. It covers signatures, error codes, the
  packed layout, the config descriptor, and the reproducibility policy from
  0.7.x. Mark `docs/api.md` frozen.
- **Re-audit what 0.6–0.7 added** on the six dimensions: memory safety, integer
  overflow, shape and bounds, resource caps, fail-loud, and the no-write
  guarantee. That covers the variable-length forward, the lean scratch and the
  config growth. Update `SECURITY.md`.
- **A complete CHANGELOG** for 0.x. The version-consistency gate already exists.
- **Release candidates:** cut `1.0.0-rc.N` tags (`release.yml` accepts them),
  and run attn11 and anukūlana against each one.

## 1.0.0 — the cut

- [ ] API frozen and documented (`docs/api.md` + `STABILITY.md`)
- [ ] ≥1 downstream consumer green on a real model (anukūlana, GPT-2)
- [ ] attn11 parity re-proven on the release candidate
- [ ] CHANGELOG complete
- [ ] the maintainer bumps VERSION → 1.0.0 and tags

These criteria were already met in 0.5.2 and are not repeated above: attn11
parity, decode equal to batch, fuzz and bench, and the security audit with
`SECURITY.md`.

---

## Backlog (post-1.0, demand-gated)

Nothing here is scheduled. Each item lands when a consumer needs it, additively
on the 1.0 surface. Each gets its own ADR if it touches the bit contract.

### Architecture breadth

The demand exists. anukūlana's llama import (its 1.8.x) needs the modern block,
and attn11 1.18.1 has all of it. **The leaves landed in 0.6.2**, ported from
attn11 bit for bit (ADR 0004): `ru_rms_fwd`, `ru_rope_fwd`, `ru_swiglu_fwd` and
`ru_attn_gate_fwd`. QK-norm is `ru_rms_fwd` over head rows, and the untied head
is `ru_head_fwd` given the head matrix. What remains builds on the extensible
config from 0.7.x:

- **Model entries that select them from the descriptor**, each with its
  single-row decode form, bit-identical to the batch forward. RoPE enters
  `ru_attn_fwd` as `pos_kind = 1`, which it rejects today.
- **⚠ Cross-repo, attn11:** re-fold `rms_fwd`, `rope_apply_fwd`, `swiglu_fwd`
  and the gate onto the leaves, with its whole forward bit-identical with each
  flag on, and its gradient checks green in one binary.
- **⚠ Cross-repo, anukūlana:** import a llama-class checkpoint on rupantara
  (its 1.8.x). The importer permutes Hugging Face Wq/Wk rows to the interleaved
  RoPE form.

### GPU

- **`linear_fwd_gpu` at K > 8 or with a bias.** Those shapes need cross-tile
  accumulation in `linear_fwd`'s order to stay bit-exact (ADR 0002). Today they
  hand the whole problem to the CPU.
- **Fallback tiles that are exact on aarch64.** The CPU fallback would use
  exact-shape tiles, which first needs the crown's padded gather/scatter check
  to move off the fallback (see `src/gpu.cyr`).

### Performance under the bit contract

- **Scratch alignment.** In the 0.6 A/B, moving the model forward's scratch
  block between 0 and 24 bytes off a 64-byte boundary moved its time by up to
  ±5%, more than the lean change itself. The allocating entries could align
  their own block, and the `_s` docs could ask callers to. Alignment changes no
  arithmetic, so no bits move.
- **The scores and LM-head dots.** Both are 4-lane `f64v_fmadd` chains. No
  ordering-preserving way to pack them was found in 0.5.2.
- **AVX2 in rupantara's own kernels.** rosnet 1.4.1's `linear_fwd` already has
  an unfused AVX2 path, through a runtime CPU check and the stdlib `simd` leaf.
  The attention and head dots could follow if their 4-lane order is kept.
- **A faster `tanh` and `exp`.** GELU's `tanh` and the softmax's `exp` are most
  of their kernels: `exp` is about two thirds of `ru_softmax_fwd`, which is a
  third of anukūlana's head-adapter step (`docs/benchmarks.md`). Either change
  moves bits, so it needs an explicit parity-policy decision with attn11 first.
  - ganita's proposed correctly rounded tier (from impetus's `crmath`) would
    give an `exp` that is portable and correctly rounded. That would also close
    the 1-ulp x86_64/aarch64 gap the reproducibility item is about.
  - Its speed against the builtin has not been measured.

### Serving

- **Batched multi-sequence decode**, only if a consumer serves several streams.

### Ecosystem

- **Pin CI's cyrius installer to the release** instead of `main`. This is a
  cross-repo decision: rosnet and the sibling repos do the same today.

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
  - the murti load-seam (planned).

  Keep the forward API stable for them.
- **Ecosystem:** the AGNOS planning docs `type3-weight-import.md` (gap #1, where
  rupantara is the transformer-forward prerequisite) and
  `software-port-path.md`.
