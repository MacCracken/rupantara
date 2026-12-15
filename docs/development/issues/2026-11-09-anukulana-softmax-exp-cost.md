# `ru_softmax_fwd` costs 10 ms over GPT-2's 8 × 50,257 logits, 58 % of it in the `f64_exp` builtin: a third of anukulana's head-adapter training step

**Status:** 🟢 **RESOLVED in rupantara 0.6.2** (2026-12-15). Option 2: the builtin `exp` stays and
its cost is recorded. The softmax is also 5.6% faster, bit for bit. A faster `exp` is a backlog item,
gated on attn11. See *Resolution* at the end.
**Placement:** unpinned (backlog, "Performance under the bit contract").
**Discovered:** 2026-11-09, by anukulana's 1.3.0 step profile; re-measured at anukulana 1.6.1.
**Severity:** Low. Performance only. It is the largest single piece of anukulana's LoRA
head-adapter step (about 30 ms), which dominates `gpt2-lora` (26.6 s for 800 steps).
**Affects:** `ru_softmax_fwd` (`src/head.cyr`) in rupantara 0.6.1. It calls the cyrius `f64_exp`
builtin: x87 on x86_64, `_f64_exp_polyfill` on aarch64 (`lib/math.cyr`). Measured on AMD Ryzen 7 5800H
(Zen 3), x86_64, cyrius 6.7.18. aarch64 was not measured.

## Summary

anukulana's head adapter trains against GPT-2's full vocabulary. Each step runs `ru_softmax_fwd`
over T = 8 rows of V = 50,257 logits (402,056 values), then the cross-entropy backward.

| Measured (20 repetitions, mean) | Time |
|---|---:|
| `ru_softmax_fwd`, 8 × 50,257 | **10.1 ms** (25 ns per logit) |
| one `f64_exp` builtin call, net of the loop | **14.5 ns** |
| so `exp` inside that softmax | 5.8 ms, **58 %** |

The rest of the 25 ns per logit is the three passes: the row max, the exp-and-sum, and the scale by
`1/sum`. ganita's tanh filing measured the builtin at 15–17 ns on the same Cezanne part
(`ganita/docs/development/issues/2026-11-09-tanh-cost-on-gelu-consumers.md`), so the figure agrees.

anukulana's 1.3.0 per-step profile at the real dimensions (T 8, C 768, V 50,257, rank 8), from its
`docs/benchmarks.md`:

| Piece | ms per step | Owner |
|---|---:|---|
| `ru_softmax_fwd` | 10.0 | rupantara (the `exp` is the cyrius builtin) |
| `lora_adam` on B (402k params) | 9.1 | anukulana; it is taking the bit-identical part itself |
| `lora_bwd` | 5.4 | anukulana over rosnet |
| `lora_fwd` | 4.0 | anukulana over rosnet |
| `lora_xent_bwd` | 1.4 | anukulana |

## Ask

Both options are rupantara's call. The first changes bits the bit contract (ADR 0002) protects, so it
needs attn11 for parity.

1. **A faster `exp` inside the softmax.** A polynomial `exp` may be cheaper than the x87 one and
   could be vectorized; that was not measured here. It changes bits, so it needs an explicit parity
   decision with attn11.
   - **Upside:** a portable polynomial is identical on x86_64 and aarch64. The x87 builtin is not,
     which is the cross-target gap 0.7.x's reproducibility item is about.
   - **Accuracy:** ganita's correctly rounded tier proposal
     (`ganita/docs/development/issues/2026-11-09-correctly-rounded-exp-sin-cos-hypot.md`, seeded
     from impetus's `crmath`) would give a portable `exp` that is also correctly rounded. Its speed
     against the builtin is not measured here.
2. **Or leave it, and record the cost.** 10 ms per step is fine for a reference binary. If rupantara
   keeps the builtin, a line in `docs/benchmarks.md` for `ru_softmax_fwd` at GPT-2's vocabulary would let
   consumers size it.

What this does **not** ask for: a softmax approximation, or anything that changes `ru_softmax_fwd`'s
contract (rows sum to 1 within rounding; max-subtracted for stability).

## Resolution (rupantara 0.6.2)

- **Option 2: the builtin stays, and the cost is recorded.**
  - **Bits:** `f64_exp`'s bits are the attn11 parity contract (ADR 0002), so a faster or portable
    `exp` waits for a parity decision with attn11.
  - **The backlog item:** the roadmap's "A faster `tanh` and `exp`" (Performance under the bit
    contract) now names ganita's correctly rounded tier as the likely source, and the
    cross-target gap it would close.
- **A bit-safe 5.6%.** The normalize pass is now one `f64v_scale` over the even prefix, then the
  odd last element alone.
  - **Same bits:** a multiply rounds once either way, so every output is unchanged. It is checked
    against the 0.6.1 loop (`_ref061_softmax_fwd`, kept verbatim in `tests/reference.cyr`) by
    `tests/tcyr/reference.tcyr` and fuzz P9. On both targets, the golden re-bless only appended
    lines.
  - **Measured** at 8 × 50,257 in one process, 5 alternating pairs: 9.06 → 8.56 ms (median).
- **For consumers to size a step:**
  - `docs/benchmarks.md` has a 0.6.2 section: the per-pass breakdown, with `f64_exp` about 5.5 of
    the 8.56 ms;
  - `make bench` has an `ru_softmax_fwd 8x50257` row;
  - `docs/api.md` gives about 21 ns per logit.
- **Not done:** the polynomial `exp` was not measured; this pass did not try it. The contract (rows
  sum to 1 within rounding; max-subtracted) is unchanged.
