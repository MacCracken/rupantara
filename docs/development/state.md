# rupantara — Current State

> **Last refresh**: 2026-12-15 (0.7.1) | **Cadence**: every release.
> `CLAUDE.md` is preferences/process; this file is volatile state.

## Version

**0.7.1 (2026-12-15):** the last three 0.7.x decisions, as Accepted ADRs.
- **0007:** the allocating entries stay as the one-shot convenience.
- **0008:** `linear_fwd_gpu` stays in the main bundle, outside the 1.x promise.
- **0009:** the reproducibility promise, keyed by release, cyrius pin and target,
  with the new `make golden-diff` for reviewing a re-bless.

No output, signature or behaviour changed.

**0.7.0 (2026-12-15):** the two 0.7.x items behind the filed issues.

- **An extended config descriptor**
  ([ADR 0005](../adr/0005-extensible-config-descriptor.md), Accepted): an opt-in
  24-slot form behind a marker in slot 7, with every 0 the GPT-2 default.
  - **The model entries run the llama-class block from it:** RMSNorm, RoPE,
    SwiGLU, an untied head, QK-norm and the gate.
  - **Checked against attn11:** bit-identical to attn11 1.18.1's `model_forward`
    over the same weights, with decode equal to batch.
  - **One layout difference:** RoPE drops `pos_emb`, which attn11 keeps unread.
- **Public `ru_` names for every layout helper**
  ([ADR 0006](../adr/0006-public-layout-names.md), Accepted). The 35 underscore
  names are aliases through 1.x.
- **Nothing existing moved:** the plain descriptor, the 0.6 names and every
  existing output, on both targets.

**0.6.2 (2026-12-15):** the four filed issues in [`issues/`](issues/), repaired.
Everything is additive, and every existing output keeps its bits on both targets.

- **attn11's modern-block forward leaves**, ported from attn11 1.18.1 and
  bit-identical to its code ([ADR 0004](../adr/0004-modern-block-leaves.md)):
  `ru_rms_fwd`, `ru_rope_fwd`, `ru_swiglu_fwd`, `ru_attn_gate_fwd` and
  `ru_sigmoid_fwd`. QK-norm and the untied head run on existing kernels. The
  descriptor fields that would select them are the 0.7.x item, which now lists
  them.
- **anukūlana's 29 layout helpers** and the descriptor's 8 slots in 64 bytes
  are pinned by `tests/tcyr/layout.tcyr`. The roadmap counts 29, not 22.
- **`ru_softmax_fwd` is 5.6% faster, bit for bit.** Its `exp` cost at GPT-2's
  vocabulary is recorded. A faster `exp` is a backlog item, gated on attn11.

**0.6.1 (2026-11-09):** `ru_gelu_fwd_t`, GELU that also hands out its tanh so a
consumer's backward reuses it. This was attn11's filed proposal
([`issues/2026-11-09-gelu-fwd-tanh-output.md`](issues/2026-11-09-gelu-fwd-tanh-output.md)).
It is additive, and every existing output keeps its bits.

**0.6.0 (2026-11-09):** the rupantara side of the 0.6.x roadmap:

- a committed golden gate (`tests/tcyr/golden.tcyr` against
  `tests/golden/{x86_64,aarch64}.txt`) and an aarch64 CI job;
- the variable-length forward `ru_model_fwd_n` / `ru_model_fwd_n_s`;
- a model forward whose scratch holds no `nh·T·T` probabilities (0.84 GiB at
  GPT-2 widths and T = 8192, from 6.84);
- GPT-2-small throughput benchmarks.

Every output is bit-identical to 0.5.3 on both targets. It is built on
**0.5.3** (rosnet 1.2.2 → 1.4.1, bits unchanged) and **0.5.2**, the P(-1)
hardening, optimization and repair sweep
([`docs/audit/2026-11-09-audit.md`](../audit/2026-11-09-audit.md)).

**The forward** is the GPT-2-shaped forward ported verbatim from attn11:

- LayerNorm (`ru_ln_fwd`, ε=1e-5) and GELU (`ru_gelu_fwd`, tanh form);
- causal MHA/GQA/MQA attention (`ru_attn_core_fwd`, `ru_attn_fwd`);
- `ru_mlp_fwd`, `ru_embed_fwd` (token + learned-absolute position), and the
  weight-tied head (`ru_head_fwd`, `ru_softmax_fwd`);
- the pre-norm `ru_block_fwd` and the block-stack `ru_model_fwd`, over a packed
  layout byte-identical to attn11's;
- KV-cache decode (`ru_model_fwd_row`, `ru_argmax`).

**New in 0.5.2:**

- the model entries validate their input (`ru_cfg_check`, the `RU_ERR_*`
  codes) and write nothing on a rejection;
- allocation-free caller-scratch entries `ru_model_fwd_s` and
  `ru_model_fwd_row_s`;
- attention 1.5× faster, with outputs bit-identical to 0.5.1.

The surface is documented in [`docs/api.md`](../api.md).

**Suite: 331 assertions in 12 files, green on x86_64 and on aarch64 (qemu).**

| Suite | Assertions |
|---|---:|
| `smoke` | 1 |
| `ops` | 12 |
| `attn` | 12 |
| `forward` | 30 |
| `decode` | 5 |
| `gpu` | 11 |
| `guard` | 94 |
| `layout` | 37 |
| `modern` | 30 |
| `arch` | 67 |
| `reference` | 29 |
| `golden` | 3 (14,514 raw bit patterns per target, 27 cases) |

Fuzz runs 20,000 rounds × 11 properties with 0 failures, and there are 22
benchmarks. fmt, lint, vet and doc are clean.

- Execution coverage was 22/22 public functions at 0.5.2.
- The two new entries are exercised by `forward`, `guard`, `golden`'s callers
  and fuzz property P6.
- 11 mutants of the new code were all killed.

**Parity with attn11 is proven, and unchanged since 2026-07-02.**

- **Leaf ops.** attn11 delegates `ru_ln_fwd`, `ru_gelu_fwd` and
  `ru_attn_core_fwd`, and its 1,049 gradient checks run green in one binary.
- **Composition.** `test_rupantara_parity` in attn11's suite feeds attn11's
  `g_params` to `ru_model_fwd` and matches `model_forward` bit for bit
  (`diffs==0`) across MHA ±bias, GQA, MQA and 1–3 blocks.
- **0.5.2 through 0.6.0.** They change no output, so these proofs carry
  over. Re-checked 2026-11-09: attn11's suite (1,089 assertions,
  `test_rupantara_parity` included) and anukūlana's 9 suites (219) pass when
  built against the 0.6.0 bundle. attn11's GPU,
  bidirectional, row, MLA, SSM, MoE and MTP paths are not de-duplicated:
  rupantara has no peer for them, by design.
- **0.6.2.** It changes no existing output: the golden re-bless only appended
  lines, on both targets. The new leaves are held to attn11 1.18.1's own code,
  carried verbatim in `tests/reference.cyr`. attn11's suite has not been run
  against the 0.6.2 bundle: that comes with its re-fold, a cross-repo step.

## Toolchain

Cyrius pin **6.7.18** (`cyrius.cyml`). Dependencies:

- `math` (`f64_exp`, `F64_PI`) and `ganita` (`f64_tanh`), both stdlib;
- **`rosnet` 1.4.1** (`linear_fwd` and the tensor helpers) via
  `[deps.rosnet]`, git + tag. rosnet pulls in `tyche` 1.2.2 transitively, and
  the stdlib `simd` leaf through its own sidecar.
- On an AVX2 CPU, `linear_fwd` takes rosnet 1.4.1's 256-bit path (`vmulpd` +
  `vaddpd`, unfused). rupantara's golden dump is byte-identical on it.

**Bits across pins** (measured 2026-11-09):

- **6.6.20 → 6.7.18:** identical.
- **6.6.2 → 6.6.20:** GELU moves. cyrius 6.6.13 replaced `f64_tanh` with
  fdlibm's `expm1` form, so GELU differs by up to 2 ulp and model outputs by up
  to 2.7e-13 relative. `f64_exp`, LayerNorm, softmax and `linear_fwd` are
  identical from 6.6.2 through 6.7.18.
- **attn11 and anukūlana** moved to 6.7.18, rosnet 1.4.1 and rupantara
  0.5.3 (attn11 1.15.1, anukūlana 1.2.2). attn11's parity test compiles both
  sides with one toolchain, so it holds at any pin.
- **The golden gate pins the toolchain's numerics too.** It fails at cyrius
  6.6.12 and 6.6.2, on every GELU-dependent case, and passes at 6.6.13. A pin
  bump that moves bits must re-bless it.

## Build artifacts

- `programs/smoke.cyr` → `build/rupantara_smoke` (link-check; 42,880 B with DCE: rosnet 1.4.1's `simd` leaf and AVX2 path).
- `dist/rupantara.cyr`: the distlib bundle for consumers (`[deps.rupantara]`).
  The sidecar is `math` and `ganita`. It compiles under cyrius 6.6.2.
- `tests/rupantara.fcyr` (fuzz) and `tests/rupantara.bcyr` (bench).
  `scripts/bench-history.sh` records into `bench-history.csv`.
- `tests/golden.cyr` (the gate's generator) and `tests/golden/*.txt` (the
  committed dumps, about 230 KB each). `make golden-bless` rewrites them, and
  `make test-aarch64` runs every suite under qemu.
- CI and release workflows in `.github/workflows/`, SHA-pinned and read-only by
  default. `cyrius.lock` is gitignored.

## Downstream follow-ups (cross-repo, the maintainer's call)

Done in the consumers since 0.5.2:

- anukūlana 1.2.2 decodes on `ru_model_fwd_row_s` with one scratch block, and
  checks the `RU_ERR_*` returns.
- **Both consumers are on rupantara 0.6.1: attn11 1.15.3 and anukūlana 1.5.1**
  (2026-11-09). Each `cyrius.lock` is re-pinned to the tag, and the vendored
  bundle is byte-identical to `dist/`.
  - **attn11** trains on `ru_gelu_fwd_t`: its backward reuses the forward's
    tanh, closing the filed issue. The default step is 14.2% faster, and 21
    run artifacts are byte-identical. Its suite passes 1,117 on x86_64 and
    1,110 on aarch64, `test_rupantara_parity` included.
  - **anukūlana** imports at the file's full context (`T_run = 0`) and runs
    short windows on `ru_model_fwd_n`, so the run-length repack is gone.
- **anukūlana's real-checkpoint gates pass on the staged GPT-2 through 0.6.1**,
  all nine commands. The fidelity gate is argmax-exact at every position, and
  its worst last-row maxrel is 1.049e-6, the 1.3.0 figure exactly. This is the
  v1.0 consumer criterion: a downstream consumer green on a real model.

Open: none for 0.6.x. The consumer releases are prepared for the maintainer to
tag.

Open from 0.6.2 (each needs the maintainer's go):

- **attn11: re-fold the modern block onto the 0.6.2 leaves.** `rms_fwd`,
  `rope_apply_fwd`, `swiglu_fwd` and the gate become calls to `ru_rms_fwd`
  (eps `ru_rms_eps()`), `ru_rope_fwd` (base `ru_rope_base()`), `ru_swiglu_fwd`
  and `ru_attn_gate_fwd`. rupantara's `modern` suite already holds each to
  attn11 1.18.1's code, bit for bit.
Open from 0.7.x (each needs the maintainer's go):


- **Both consumers: move `[deps.rupantara]` to 0.7.1.** It is additive over
  0.6.1: nothing they call changed, and every output keeps its bits.

- **attn11: add modern configs to `test_rupantara_parity`** once it re-folds.
  It will need a repack around `pos_emb` under RoPE, as `tests/tcyr/arch.tcyr`
  does.
- **anukūlana: move to the public `ru_` names** in the release that adopts
  0.7.0. For its llama import, allocate `ru_cfg_slots()` i64 and use
  `ru_cfg_init_ext`.

## Next

[`roadmap.md`](roadmap.md) plans 0.6 → 1.0. **0.6.x is complete**: rupantara
0.6.0 and 0.6.1, with both consumers moved (attn11 1.15.3, anukūlana 1.5.1).
**0.7.x is complete.** 0.7.0 shipped the extensible config and the public layout
names, and 0.7.1 the other three decisions (ADRs 0007–0009, all Accepted). Next is **0.8.x**, the freeze candidate:
`STABILITY.md`, a re-audit of what 0.6–0.7 added, and `1.0.0-rc` tags.
