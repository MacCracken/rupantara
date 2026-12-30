# rupantara — Current State

> **Last refresh**: 2026-12-30 (1.1.0) | **Cadence**: every release.
> `CLAUDE.md` is preferences/process; this file is volatile state.

## Version

**1.1.0 (2026-12-30):** a prompt without the logits nobody reads. `ru_model_fwd_row_kv_s` feeds a
prompt token and `ru_model_fwd_last_s` scores a window for its last row. A 128-token prompt at
GPT-2-small's sizes takes 5.00 s instead of 10.63 s. Additive, no bit moved, on rosnet 1.5.0.

**1.0.0 (2026-12-21):** the surface is frozen (`STABILITY.md`, `docs/api.md`). The
[re-audit](../audit/2026-12-21-audit.md) of what 0.6 and 0.7 added fixes one read past a
64-byte descriptor and four input checks. No signature changed and no bit moved.

**0.8.0 (2026-12-21):** opens the freeze candidate on cyrius 6.7.24.
- **A numerical change on aarch64:** cyrius 6.7.21's more accurate `f64_exp` moves 2,302 of the
  golden dump's 14,514 values, by at most 1.1e-14. `tests/golden/aarch64.txt` is re-blessed.
- **x86_64 keeps every bit.** No signature or behaviour changed.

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

**Suite: 443 assertions in 13 files, green on x86_64 and on aarch64 (qemu).**

| Suite | Assertions |
|---|---:|
| `smoke` | 1 |
| `ops` | 12 |
| `attn` | 12 |
| `forward` | 30 |
| `decode` | 5 |
| `gpu` | 11 |
| `guard` | 126 |
| `prompt` | 72 |
| `layout` | 37 |
| `modern` | 30 |
| `arch` | 75 |
| `reference` | 29 |
| `golden` | 3 (14,514 raw bit patterns per target, 27 cases) |

Fuzz runs 20,000 rounds × 12 properties with 0 failures, and there are 27
benchmarks. fmt, lint, vet and doc are clean.

- Execution coverage was 22/22 public functions at 0.5.2.
- The two new entries are exercised by `forward`, `guard`, `golden`'s callers
  and fuzz property P6.
- 11 mutants of the new code were all killed.
- 1.1.0: 22 faults planted in the two new entries and the K/V append were all caught by `prompt` and
  `guard`.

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
- **The parity reference is attn11 1.19.0** (2026-12-21). Its whole suite, 1,453
  assertions, passes when built against the 1.0.0 bundle, the modern-block parity
  cases included. So do anukūlana 1.10.1's 12 suites (986 assertions). As a control,
  a bundle with a wrong LayerNorm epsilon fails 14 of attn11's.
- **Real models on the 1.0.0 bundle** (anukūlana 1.10.1's commands, built against it in
  a scratch copy). Argmax matches Hugging Face at every fixture position:
  - GPT-2 small, worst last-row maxrel within its 1e-5 gate;
  - SmolLM2-135M and TinyLlama-1.1B, within the 1e-11 float64 gate.

  Greedy text matches Hugging Face id for id (4 GPT-2 and 6 SmolLM2 prompts), and signed
  tula copies of GPT-2 and SmolLM2 reload bit-identical. The GPT-2 and SmolLM2 fidelity
  runs print exactly what the released 1.10.1, on rupantara 0.7.1, prints.
- **0.6.2.** It changes no existing output: the golden re-bless only appended
  lines, on both targets. The new leaves are held to attn11 1.18.1's own code,
  carried verbatim in `tests/reference.cyr`. attn11's suite has not been run
  against the 0.6.2 bundle: that comes with its re-fold, a cross-repo step.

## Toolchain

Cyrius pin **6.7.24** (`cyrius.cyml`). Dependencies:

- `math` (`f64_exp`, `F64_PI`) and `ganita` (`f64_tanh`), both stdlib;
- **`rosnet` 1.5.0** (`linear_fwd` and the tensor helpers) via
  `[deps.rosnet]`, git + tag. rosnet pulls in `tyche` transitively, and
  the stdlib `simd` leaf through its own sidecar.
- On an AVX2 CPU, `linear_fwd` takes rosnet's 256-bit path (`vmulpd` +
  `vaddpd`, unfused). rupantara's golden dump is byte-identical on it.

**Bits across pins:**

- **6.7.18 → 6.7.24** (measured 2026-12-21): identical on x86_64. On aarch64 6.7.21 replaced
  `f64_exp`, and what uses it moves (0.8.0's numerical change).
- **6.6.20 → 6.7.18** (this and the next measured 2026-11-09): identical.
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

- `programs/smoke.cyr` → `build/rupantara_smoke` (link-check; 25,112 B with DCE: rosnet 1.4.1's `simd` leaf and AVX2 path).
- `dist/rupantara.cyr`: the distlib bundle for consumers (`[deps.rupantara]`).
  The sidecar is `ganita`; `math` and `simd` come with rosnet 1.5.0's. That rosnet needs cyrius
  6.7.21 or later.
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

Done since 0.7.1: **both consumers are on it.** attn11 1.18.2 runs its modern block on the leaves,
with eight modern configurations in `test_rupantara_parity`. anukūlana 1.7.0 calls only the public
names, and its 1.8.0 imports the llama architecture through the extended descriptor.

Both consumers moved to 1.0.0: attn11 1.19.1 and anukūlana 1.10.2.

Open: anukūlana's move to 1.1.0, which feeds its prompts through `ru_model_fwd_row_kv_s`. attn11
calls neither new entry and can stay on 1.0.0.

## Next

[`roadmap.md`](roadmap.md) holds the open work: a head dimension of its own first, then the threaded
head. Everything is additive, and backlog items land when a consumer needs them. Repairs ship as patch releases.
