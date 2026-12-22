# rupantara — Claude Code Instructions

## Identity

`rupantara` (रूपान्तर — *transformation*) — AGNOS's sovereign **transformer
forward** library (attention / MLP / norm / block / embeddings / LM head /
KV-cache decode), **extracted from attn11** so consumers run a transformer
without depending on attn11-the-binary. Pure Cyrius. GPL-3.0-only.

**Scope — IS / IS NOT:**
- IS: the transformer **forward** (inference).
- IS NOT: training/backprop (that stays in **attn11**); tensors (**rosnet**);
  the importer/adapt reference (**anukūlana**); the weight format (**tula**).

## Structure & conventions

- `src/lib.cyr` — the include chain. **Stdlib includes only here**; `src/*.cyr`
  domain modules are flat (no includes) so `cyrius distlib` produces a clean
  `dist/rupantara.cyr`. New module → add to `src/lib.cyr` AND `cyrius.cyml
  [lib].modules` (dependency order).
- `programs/smoke.cyr` — link-check (no CLI binary). `tests/tcyr/*.tcyr` —
  standalone suites (own `main` + `assert_summary`). `tests/common.cyr` (shared
  helpers) and `tests/reference.cyr` (oracles: the 0.5.1 attention cores verbatim
  plus a naive forward) are included by suites, not run. `tests/rupantara.fcyr` is
  the fuzz harness, `tests/rupantara.bcyr` the benchmarks.
- **Never `cat | cycc`** — always `cyrius build`. `lib/` is a `cyrius deps`
  artifact (gitignored), never a symlink to a cyrius checkout. `cyrius.lock`
  gitignored.
- The Cyrius pin (`cyrius = "…"` in `cyrius.cyml`) is the single source of truth.
- **Optimizations must keep every output bit-identical** (ADR 0002): the attn11
  parity contract. Gate a kernel change with the oracles in `tests/reference.cyr`
  and the committed golden gate (`tests/tcyr/golden.tcyr` against
  `tests/golden/<target>.txt`). `make golden-bless` only for a reviewed
  numerical change, named in the CHANGELOG; `make golden-diff` then classifies
  it against HEAD (append-only, or the moved cases). Patch releases move no
  existing output (ADR 0009).
- **Model entries validate, leaf kernels trust** (ADR 0003). The error codes are
  functions (`RU_ERR_*()`), not `const`, so the bundle compiles on pre-6.7 cyrius.
- The 35 underscore layout helpers (`_cfg_*`, `_ru_o_*`, `_p_*`, `_b?`, `_ru_blk*`)
  are aliases of public snake_case names (`ru_cfg_*`, `ru_o_*`, `ru_p_*`; ADR 0006).
  Keep them through 1.x: anukūlana's releases through 1.6.x call 29 of them. New
  code uses the public names, as anukūlana does since 1.7.0.
- **The surface is frozen since 1.0.0** (`STABILITY.md`). A new name starts with `ru_`,
  `_ru_`, `RU_` or `_RU_`, and is documented in `docs/api.md` with every argument
  and buffer size.
- **Do not bump VERSION; do not run git** — the maintainer cuts releases. New
  work accretes under CHANGELOG `[Unreleased]`.

## Build / test

```sh
make build   # cyrius build programs/smoke.cyr build/rupantara_smoke
make test    # cyrius test tests/tcyr/*.tcyr (the golden gate among them)
make test-aarch64  # every suite cross-built for aarch64, run under qemu-aarch64
make fuzz    # seeded property fuzzing (tests/rupantara.fcyr)
make bench   # benchmarks; scripts/bench-history.sh records medians
make dist    # cyrius distlib -> dist/rupantara.cyr
```

Definition of done each bite: `make test` and `make fuzz` green · `make fmt-check`
clean · `make lint` no `warn ` · `make doc` clean · `make dist` regenerated. See `docs/development/roadmap.md` for
the 0.6 → 1.0 plan and the post-1.0 backlog. Cross-repo items (attn11, anukūlana)
each need the maintainer's explicit go.
