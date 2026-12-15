# 0008 — The GPU path stays in the main bundle, outside the 1.x promise

**Status**: Accepted
**Date**: 2026-12-15

## Context

`linear_fwd_gpu(x, W, b, y, M, K, N)` (`src/gpu.cyr`) runs `linear_fwd` in 8×8×8 tiles on
the AGNOS GPU through syscall #83, and on the CPU otherwise. It differs from the rest of
the surface in four ways:

- **AGNOS-only for real work.** The #83 dispatch compiles only under
  `CYRIUS_TARGET_AGNOS`. Elsewhere every tile runs on the CPU.
- **Not reentrant.** Its tile scratch is module-global.
- **Bit-identical only on x86_64.** On aarch64, a ragged final tile's last `N % 4`
  columns differ from `linear_fwd` by the fused FMLA rounding.
- **Narrow.** It tiles only K ≤ 8 with no bias, and hands everything else to the CPU.

The roadmap asked 0.7.x to choose where it lives:

- **A `[lib.gpu]` profile** (`dist/rupantara-gpu.cyr`), as rosnet did. rosnet split its
  GPU backend because it needs mabda (Linux, DRM). A top-level dep would have
  contaminated rosnet's CPU bundle.
- **Or keep it in the main bundle, marked outside the frozen surface.**

rupantara's GPU path has no dependency: it is plain Cyrius plus one syscall under an
`#ifdef`. attn11 is its consumer. It calls `linear_fwd_gpu` from `qlinear_fwd`
(`src/ops.cyr`) and `programs/gpumm.cyr` in its AGNOS build, through the main bundle.

## Decision

**`linear_fwd_gpu` stays in `dist/rupantara.cyr`, and is explicitly outside the 1.x
stability promise.** It is experimental: its signature, its return value (the GPU tile
count) and the shapes it offloads may change in a minor release. The CHANGELOG will name
any such change. Everything else in the bundle is frozen at 1.0.

- **Marked where a reader looks:** `src/gpu.cyr`'s header, its row in `docs/api.md`, and
  0.8.x's `STABILITY.md`.
- **Its guarantees are unchanged and stay tested:**
  - bit-identical to `linear_fwd` on x86_64;
  - the documented aarch64 tail difference;
  - the CPU fallback for K > 8 or a bias (`tests/tcyr/gpu.tcyr`);
  - the golden gate's `linear_fwd_gpu` rows;
  - the CI compile of `programs/gpulayer.cyr`.
- **It stays out of the forward:** no rupantara entry calls it. The model entries stay
  reentrant and GPU-free.

## Consequences

- **Positive:**
  - attn11's AGNOS build keeps working, with no cross-repo migration and no second bundle
    to declare.
  - The frozen surface excludes the one non-reentrant, target-dependent function, so the
    1.x promise does not have to carry its caveats.
  - The GPU path can grow under the backlog's items without a 2.0: K > 8 and biases with
    cross-tile accumulation in `linear_fwd`'s order, and exact-shape fallback tiles.
- **Negative:**
  - The main bundle carries about 120 lines that most consumers never call. DCE removes
    the code from their binaries, but the module-global tile scratch (1.6 KB) may stay.
  - "Outside the promise" is a documentation boundary, not a build boundary. A consumer
    who calls it opts into change.
- **Neutral:**
  - A later move to a `[lib.gpu]` profile stays open. If the GPU path ever gains a
    dependency (a device library, as rosnet's has), that is the time. Because the
    function is outside the promise, the move would not be a breaking change.

## Alternatives considered

- **A `[lib.gpu]` profile now.** Rejected:
  - attn11's AGNOS build would break until it declared the second bundle, a cross-repo
    change.
  - rosnet's reason for its split, a dependency that contaminates the CPU bundle, does
    not apply here.
- **Freeze it as is.** Rejected: 1.x would then have to promise a non-reentrant,
  AGNOS-only function, with a target-dependent result and a tile-count return value
  that the backlog expects to change.
- **Remove it from rupantara and let attn11 own it.** Rejected: rupantara is where
  `linear_fwd`'s bit contract lives, and the GPU peer's proof is against that contract.
  Moving it would split the proof from its subject.
