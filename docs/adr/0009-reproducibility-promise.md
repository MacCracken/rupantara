# 0009 — The reproducibility promise: bits are keyed by release, cyrius pin and target

**Status**: Accepted
**Date**: 2026-12-15

## Context

rupantara's outputs are f64 bit patterns, and its consumers depend on them at different
strengths:

- **attn11 needs bit-identity** with its own forward. Its parity test compiles both sides
  in one binary, and its training artifacts are compared byte for byte across releases.
- **anukūlana needs closeness.** Its fidelity gate holds rupantara to a reference
  within a relative tolerance (worst 1.049e-6 on GPT-2).
- **rupantara's own suites need bit-identity** between its paths: batch and cached
  decode, the `_s` and allocating entries, a prefix and its rows, an extended descriptor
  at its defaults and a plain one.

The bits have already moved three ways:

- **Across cyrius pins.** cyrius 6.6.13 replaced `f64_tanh` with fdlibm's `expm1` form,
  and GELU moved by up to 2 ulp. The 0.4.4 pin bump crossed that line unnoticed. No gate
  existed until 0.6.0's golden gate, which now fails at 6.6.12.
- **Across targets.** aarch64 fuses the packed multiply-add (FMLA), and x86_64 rounds
  twice. Its `f64_exp` is a polyfill, up to 1 ulp from x87's. So the attention dots,
  `linear_fwd`, SwiGLU, the gate, the softmax and the sigmoid differ between targets,
  while GELU, RMSNorm and RoPE match.
- **Across rupantara releases:** never so far. ADR 0002 holds every optimization to the
  same roundings, and every re-bless since 0.6.0 has only appended lines.

The golden gate (`tests/tcyr/golden.tcyr`, one committed dump per target, run on both in
CI) enforces whatever is committed. The roadmap asked 0.7.x to decide what 1.x promises
across pins and targets, and who re-blesses the gate, and when.

## Decision

**A rupantara output is a function of its inputs and of three keys: the rupantara
release, the cyrius pin, and the target. 1.x promises bit-identity when all three
match, and states exactly when each key may move it.**

1. **Same release, pin and target: bit-identical, always.** This is enforced by the
   golden gate on both targets and by the bit-identity suites and fuzz properties. It
   covers:
   - every run of the same inputs;
   - batch and cached decode;
   - the `_s` and allocating entries;
   - a prefix and its rows;
   - an extended descriptor at its defaults and a plain one.
2. **Across rupantara releases, at the same pin and target:**
   - **A patch release moves no existing output.** Its golden change is append-only:
     new cases, or values past a case's old end.
   - **A minor release may move an existing output only for a reviewed numerical
     change:** an accuracy or correctness fix, or a pin bump that moves bits (3). The
     CHANGELOG names it under a `### Numerical changes` heading: the cases, the count of
     values, the largest difference in ulp and relative terms, and the reason.
   - **An optimization never moves a bit, in any release** (ADR 0002).
   - A major release may change anything, as for the API.
3. **Across cyrius pins: no promise; the pin is part of the key.** Every pin bump runs
   the golden gate at the new pin on both targets.
   - If nothing moves, the bump may ride any release.
   - If anything moves, it is a numerical change under (2): a minor release, a
     CHANGELOG entry and a re-bless.
4. **Across targets: no promise.**
   - **Per-target dumps:** each target has its own committed dump, and a new target
     gets its own.
   - **Documented differences:** `docs/api.md` lists the known ones (the fused FMLA,
     the `f64_exp` polyfill) and the operations observed to agree (GELU, RMSNorm,
     RoPE). The agreements are observations, not promises.
5. **attn11 parity at any shared pin.** rupantara's model forward equals attn11's
   `model_forward` bit for bit when both are built with one toolchain. That holds for
   the GPT-2 block, and for the modern block once attn11 re-folds, with the `pos_emb`
   repack (ADR 0005). A change that breaks this is a breaking change, whatever the
   version number says.
6. **Re-blessing is the maintainer's, done in one place.**
   - **Who and how:** only the maintainer re-blesses, with `make golden-bless`, which
     writes both targets.
   - **When:** in the same change as the code or pin change that moves the bits.
   - **Review:** `make golden-diff` (`scripts/golden-diff.sh`) classifies the change
     against the committed dumps, case by case: append-only (exit 0), or values moved or
     removed (exit 1). The moved cases must be exactly the ones the CHANGELOG names.
     Append-only re-blesses need no numerical-change note: the feature entry that added
     the cases covers them.

## Consequences

- **Positive:**
  - A consumer knows what can move its outputs: a minor release that names the change, a
    pin bump, or a target switch.
  - attn11's byte-identical artifacts survive every patch release, and every minor release
    that names no numerical change.
  - Review of a re-bless is mechanical. `make golden-diff` says "append-only" or names
    every moved case, so a slipped bit cannot hide in a 14,000-line file.
- **Negative:**
  - A correctness fix that moves bits has to wait for a minor release. It cannot ship in a
    patch.
  - Cross-target agreement stays unpromised, even where it holds today (GELU, RMSNorm,
    RoPE). A consumer that needs it must pin a target.
  - The policy relies on review. CI enforces the committed dumps but not whether a
    re-bless was announced, because its shallow checkout has no base to diff against.
- **Neutral:**
  - An f64-exact, portable `exp` (the backlog's "faster `tanh` and `exp`") would be a
    numerical change under (2). It could also close the cross-target gap for the softmax
    and the sigmoid, which would make a cross-target promise worth revisiting.

## Alternatives considered

- **Promise bit-identity across pins.** Rejected: cyrius's math builtins are outside
  rupantara's control, and the 6.6.13 `tanh` fix shows that an accuracy improvement
  upstream is worth taking. The promise would force rupantara to pin forever, or vendor
  its own math.
- **Promise bit-identity across targets.** Rejected: it would mean giving up the packed
  multiply-add on aarch64, or emulating x86's two roundings there. That costs speed for a
  property no consumer has asked for. attn11's parity holds per target anyway.
- **Allow numerical changes in patch releases.** Rejected: attn11's byte-identical run
  artifacts would then break on a patch bump, which semver readers do not expect.
- **Promise only a tolerance** (say, 1e-12 relative). Rejected: it would give up the
  decode == batch and attn11-parity proofs, which are bit-for-bit by nature. It would
  also blunt the golden gate, which caught the 6.6.13 move only because it compares
  bits.
- **Have CI enforce the CHANGELOG note.** Deferred: it needs the base revision's dumps,
  which CI's shallow checkout lacks. `make golden-diff` gives the same answer locally.

## Clarifications (2026-12-21, the freeze review)

- **rosnet's version is a fourth key.** The consumer declares rosnet, and rosnet's
  `linear_fwd` is every projection here. rosnet's own policy lets a minor release move
  bits, so rupantara's release, the cyrius pin and the target do not fix the output on
  their own. "The same key" above means all four, and attn11 parity needs one shared
  rosnet as well as one toolchain.
- **NaN is an exception to every bit-identity here.** Which outputs are NaN does not
  change. Their sign and payload can: rosnet's AVX2 and SSE2 paths may carry a different
  operand's (its ADR 0002). Measured: with NaN weights of mixed payloads, 66 of 66 logits
  differed in their NaN bits between the two paths, and none with finite weights.
- **Item 3 is about bits only.** A pin bump whose source no longer builds with the
  previous cyrius or rosnet needs a minor release, even if nothing moves
  (`STABILITY.md`).
- **attn11 parity covers the values attn11 has:** every combination of block pieces at eps
  1e-5, RoPE base 10000, and F = 4C, or floor(8C/3) under SwiGLU.
- **It is measured against a named attn11 release,** recorded in
  `docs/development/state.md`. A change on attn11's side is not a rupantara break. A
  numerical change both take ships together with attn11's.
