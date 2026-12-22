# Stability Policy

`rupantara` follows [SemVer](https://semver.org/). This document is the 1.x
promise. **It takes effect at 1.0.0.** Until then the surface below is the
freeze candidate: it changes only to fix a defect, and the CHANGELOG names any
such change.

## Frozen at 1.0

Everything [`docs/api.md`](docs/api.md) documents, except what "Outside the
promise" lists below:

- **Functions:** names, argument order and meaning. That covers the model
  entries, the sizing functions, the descriptor calls and setters, the leaf
  kernels, the layout helpers and `rupantara_version()`.
- **Leaf-kernel buffers:** the size `docs/api.md` gives for each one, and the
  contents of every named output. A consumer's backward reads them: LayerNorm's
  `mean` and `rstd`, the MLP's `fc` and `gg`, SwiGLU's `fc`, `up` and `h`, the
  gate's `gs` and `cpre`, and the attention's `Pc`, at its place in the arena.
- **The error codes and their numbers:** `RU_OK` 0, `RU_ERR_CFG` -1,
  `RU_ERR_TOKEN` -2, `RU_ERR_POS` -3, `RU_ERR_ARG` -4. Success is 0 and an error
  is negative.
- **Validation:** the validated entries check before they write. A rejected call
  leaves every output untouched, the KV cache included
  ([ADR 0003](docs/adr/0003-validate-at-model-entries.md)).
- **The descriptor** ([ADR 0005](docs/adr/0005-extensible-config-descriptor.md)):
  - the plain form's 8 slots in 64 bytes, never read past byte 64;
  - the extended form's 24 slots, its marker value, and each slot's meaning.
    `ru_cfg_slots()` returns 24 throughout 1.x;
  - every 0 past slot 7 means the GPT-2 default.
- **The packed parameter layout,** for every block the descriptor selects.
- **The layout helpers' public names,** and the 35 underscore names of 0.6 as
  their aliases ([ADR 0006](docs/adr/0006-public-layout-names.md)).
- **The allocating entries,** as the one-shot convenience
  ([ADR 0007](docs/adr/0007-allocating-entries-stay.md)).
- **Memory and threads:** the `_s` entries allocate nothing, and scratch needs no
  clearing. No global state affects a result, and concurrent calls on distinct
  buffers are safe. A constant table or a CPU-feature check cached on first use
  is allowed.

## Numerical results

The policy is [ADR 0009](docs/adr/0009-reproducibility-promise.md). In short:

- **Same release, rosnet version, cyrius pin and target:** bit-identical, always.
- **A patch release** moves no existing output.
- **A minor release** may move one only for a reviewed numerical change, listed
  in the CHANGELOG under "Numerical changes". An optimization never moves a bit.
- **Across rosnet versions, cyrius pins or targets:** no promise.
- **NaN is the exception.** Which outputs are NaN is promised as above. Their sign
  and payload are not, and can differ between two x86_64 CPUs.
- **attn11 parity.** Built together with one toolchain and one rosnet, the model
  forward equals attn11's `model_forward` on the CPU bit for bit.
  - It covers every combination of block pieces the descriptor selects, at the
    values attn11 has: eps 1e-5, RoPE base 10000, and F = 4C, or floor(8C/3) under
    SwiGLU. attn11 has nothing to compare with at another value.
  - Under RoPE the parameters skip attn11's unread `pos_emb`.
  - A change in rupantara that breaks this is a breaking change. A numerical change
    that both take ships together with attn11's.
  - A change on attn11's side is not a rupantara break. The reference is the
    attn11 version named in `docs/development/state.md`.

## Targets

| Target | What a release checks |
|---|---|
| x86_64 Linux | every suite, and its own golden file |
| aarch64 Linux | every suite under qemu, and its own golden file |
| AGNOS (x86_64) | every suite builds; none is run |

Dropping one is a major change. Adding one is a minor change.

## What each bump means from 1.0

- **PATCH:** fixes, documentation, tests and bit-identical speed work.
- **MINOR:** additive.
  - New functions, new error codes, and values that were rejected and are now
    accepted, such as a RoPE scaling kind or a reserved slot.
  - A reviewed numerical change.
  - Source that needs a newer cyrius or rosnet than the release before it did.
- **MAJOR:** anything that breaks the frozen list, with a migration note in the
  CHANGELOG's Breaking section. Needing a new major version of rosnet is one: a
  build holds a single rosnet, and its consumers call it too.

**The tested versions** of cyrius and rosnet are the ones in a release's
`cyrius.cyml`. Moving them may ride any release if no bit moves and the source
still builds with the old ones. Other versions may work and are not checked.

A fix may reject, in any release, an input that was accepted before if it could
read or write out of bounds, or if `docs/api.md` already said it is invalid. The
CHANGELOG names it.

## Outside the promise

- **`linear_fwd_gpu`** and everything else in `src/gpu.cyr`. It is experimental,
  and its signature, return value and offloaded shapes may change in a minor
  release ([ADR 0008](docs/adr/0008-gpu-path-outside-frozen-surface.md)).
- **Underscore names** other than the 35 aliases.
- **The model entries' scratch:** its size and contents. Call
  `ru_model_scratch_count` or `ru_decode_scratch_count` of the version you build
  against, and never store the result. The KV cache's element count is frozen,
  and the order of its contents is not.
- **The contents of a leaf buffer `docs/api.md` calls scratch.** Its size is
  frozen.
- **Which code comes back** when a call has more than one fault.
- **Speed,** the benchmarks, the fuzz harness, and the golden files' format.

## Names

Cyrius has one flat namespace, and a duplicate function only warns: the last
definition wins. The prefixes `ru_`, `_ru_`, `RU_` and `_RU_` are therefore
rupantara's. Every name added in 1.x starts with one of them, so a consumer that
defines none can take a minor release without a clash.

## Adding to the frozen surface

- A new block piece takes a reserved slot, whose 0 keeps today's behaviour. Its
  parameters never move an offset of a descriptor that was valid before.
- A new entry validates its arguments and writes nothing on a rejection.
