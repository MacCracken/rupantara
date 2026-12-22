# rupantara — Roadmap (0.6 → 1.0, then the backlog)

> **For a secondary agent picking this up cold.** Self-contained plan. Read this
> + `CLAUDE.md` (conventions) + `docs/adr/0001-rupantara-scope.md` (scope) +
> `docs/api.md` (the surface) + `docs/development/state.md` (where it stands).
> rupantara is the transformer **forward** library extracted from attn11 — not
> training, not tensors, not the importer. Pre-1.0: surface may move, no freeze
> until v1.0.

## Where it stands (0.8.0)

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

0.7.0 shipped the two 0.7.x items behind the filed issues: the extensible
config, which lets the model entries run the llama-class block, and public names
for the layout helpers. 0.7.1 recorded the other three decisions: the allocating
entries, the GPU path, and the reproducibility promise. 0.7.x is complete.

0.8.0 opened the freeze candidate on cyrius 6.7.24, with a numerical change on
aarch64 and none on x86_64. The freeze documents and the re-audit are done,
unreleased. The release candidates are what is left of 0.8.x.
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

- **✅ An extensible config** (0.7.0,
  [ADR 0005](../adr/0005-extensible-config-descriptor.md), Accepted). The fields
  the modern block needs, from attn11's filing
  ([`issues/2026-12-12-attn11-modern-block-forward-leaves.md`](issues/2026-12-12-attn11-modern-block-forward-leaves.md)),
  have a home.
  - **The form:** the 8-slot descriptor is unchanged. An opt-in 24-slot form
    (`ru_cfg_slots()`, `ru_cfg_init_ext` and six setters) is marked by a value
    added into slot 7. Its slots 8–16 hold the norm kind and eps, the position
    kind, RoPE base and a reserved scaling slot, the MLP kind, the head kind,
    QK-norm and the gate. Slots 17–23 are reserved. Every 0 is the GPT-2
    default.
  - **anukūlana's constraints hold**
    ([`issues/2026-11-09-anukulana-uses-29-layout-helpers.md`](issues/2026-11-09-anukulana-uses-29-layout-helpers.md)):
    slots 0–7 keep their meaning, a 64-byte `cfg` is never read past, and every
    value survives f64.
  - **The biases are kept:** RMSNorm's beta slots and the SwiGLU biases stay, as
    in attn11. The new parameters are appended as attn11 appends them. One
    difference: **RoPE drops `pos_emb`**, which attn11 keeps unread. The parity
    test repacks around it.
  - **The model entries run the modern block,** with decode bit-identical to
    batch. `tests/tcyr/arch.tcyr` holds them to attn11 1.18.1's `model_forward`
    over the same weights, bit for bit.
  - **Consumers:** additive, so nothing needs to migrate. anukūlana's llama
    import (its 1.8.x) is the first user. **⚠ Cross-repo:** attn11's parity test
    gains modern configs when it re-folds.
- **✅ Public names for the layout helpers** (0.7.0,
  [ADR 0006](../adr/0006-public-layout-names.md), Accepted). Every helper has a
  public name: `ru_cfg_*`, `ru_o_*`, `ru_blk_base`, `ru_blk_size` and
  `ru_p_*`. The 35 underscore names of 0.6, including anukūlana's 29, are aliases
  kept through 1.x. `tests/tcyr/layout.tcyr` holds each pair equal.
  **⚠ Cross-repo, anukūlana:** move to the public names in the release that
  adopts 0.7.x.
- **✅ The allocating entries** (0.7.1,
  [ADR 0007](../adr/0007-allocating-entries-stay.md), Accepted). `ru_model_fwd`,
  `ru_model_fwd_n` and `ru_model_fwd_row` stay in the 1.x surface, unchanged, as
  the documented one-shot convenience. The `_s` twins are the path for loops.
  Both consumers call them in one-shot ways, so nothing migrates.
- **✅ Where the GPU path lives** (0.7.1,
  [ADR 0008](../adr/0008-gpu-path-outside-frozen-surface.md), Accepted).
  `linear_fwd_gpu` stays in the main bundle and is **outside the 1.x promise**:
  experimental, free to change in a minor release.
  - **Why no `[lib.gpu]` profile:** rosnet's reason for one, a dependency that
    contaminates the CPU bundle, does not apply. A split would break attn11's
    AGNOS build.
  - **Later:** a move to a profile stays open, as a non-breaking change.
- **✅ The reproducibility promise** (0.7.1,
  [ADR 0009](../adr/0009-reproducibility-promise.md), Accepted). Bits are keyed
  by the release, the cyrius pin and the target.
  - **Same key: bit-identical, always.**
  - **Releases:** a patch moves no existing output. A minor release may, for a
    reviewed numerical change the CHANGELOG names.
  - **Pins and targets:** no promise. Each target keeps its own dump, and each pin
    bump runs the gate.
  - **attn11 parity:** at any shared pin.
  - **Re-blessing:** the maintainer's, reviewed with the new `make golden-diff`
    (append-only, or the moved cases).
- **Acceptance:** each decision is recorded (an ADR or `docs/api.md`) and the
  consumers are migrated.
  - ADRs 0005 to 0009 are all Accepted.
  - The three new decisions change nothing a consumer calls, so none needs to
    migrate.
  - **⚠ Cross-repo** (the maintainer's go): attn11's parity test gains modern
    configs when it re-folds, and anukūlana moves to the public names.

**0.7.x is complete** (2026-12-15): every decision is recorded and accepted. Next is 0.8.x.

## 0.8.x — freeze candidate

- **✅ `STABILITY.md`** (2026-12-21), the 1.x promise. It covers signatures, error
  codes, the packed layout, the config descriptor, and the reproducibility policy
  from 0.7.x. `docs/api.md` is marked frozen.
- **✅ The re-audit of what 0.6–0.7 added** (2026-12-21,
  [`docs/audit/2026-12-21-audit.md`](../audit/2026-12-21-audit.md)). It fixed a
  64-byte descriptor read past its end and four input checks. `SECURITY.md` is
  updated. attn11 1.19.0's and anukūlana 1.10.1's suites pass on the result.
- **✅ A complete CHANGELOG** for 0.x: every tag has its section.
- **Release candidates:** cut `1.0.0-rc.N` tags (`release.yml` accepts them),
  and run attn11 and anukūlana against each one. **⚠ Cross-repo:** needs the
  maintainer's go. CI's version check accepts an rc `VERSION`; for it
  `rupantara_version()` returns the final number (10000).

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
attn11 bit for bit (ADR 0004). **The model entries run them in 0.7.0:** an extended descriptor selects RMSNorm, RoPE, SwiGLU, the untied
head, QK-norm and the gate. Decode equals batch, and the forward equals attn11's
`model_forward`, bit for bit. What remains:

- **`ru_attn_fwd` with `pos_kind = 1`.** It still rejects it, because the
  standalone entry has no base argument. The model entries take RoPE from the
  descriptor.
- **RoPE scaling** (llama 3.1's), on its reserved slot, and OLMo 2's QK-norm
  form, on its reserved value.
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
