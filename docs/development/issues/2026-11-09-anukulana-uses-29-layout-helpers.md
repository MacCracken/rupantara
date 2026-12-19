# anukulana uses 29 of rupantara's underscore layout helpers, not 22: the list for 0.7.x's public-names decision

**Status:** 🟢 **RESOLVED in rupantara 0.6.2** (2026-12-15) as a planning input. The 29 names
are the recorded consumer set and are pinned by a test. The roadmap counts 29, and its config item
carries the slot and size constraints. The freeze-or-rename decision itself is still the 0.7.x item.
See *Resolution* at the end.
**Placement:** 0.7.x ("Public names for the layout helpers").
**Discovered:** 2026-11-09. Counted in anukulana 1.6.1's `src/` against rupantara 0.6.1's
`dist/rupantara.cyr` (every `fn _…` it defines that anukulana's source calls).
**Severity:** None today. It matters at the freeze: if 0.7.x renames or retires any of these, anukulana's
packing breaks.
**Affects:** rupantara 0.6.1 and its 0.7.x plan, whose item still counts 22. That was the 2026-11-09 audit's
count, made before `_cfg_bias` and a few others came into use.

## Summary

anukulana maps imported checkpoints onto rupantara's packed parameter layout, so it reads that
layout through rupantara's own helpers instead of hard-coding offsets. These are the 29 it calls:

| Group | Helpers | Where anukulana calls them |
|---|---|---|
| Config fields (8) | `_cfg_V`, `_cfg_C`, `_cfg_T`, `_cfg_nh`, `_cfg_nkv`, `_cfg_NL`, `_cfg_F`, `_cfg_bias` | everywhere a model is sized, stored or reported |
| Block offsets (13) | `_ru_blk_base`, `_ru_o_ln1g`, `_ru_o_ln1b`, `_ru_o_Wq`, `_ru_o_Wk`, `_ru_o_Wv`, `_ru_o_Wo`, `_ru_o_ln2g`, `_ru_o_ln2b`, `_ru_o_Wfc`, `_ru_o_bfc`, `_ru_o_Wproj`, `_ru_o_bproj` | the two importers' packs (`src/gpt2.cyr`, `src/gpt2_gguf.cyr`), the LoRA demo |
| Whole-model pointers (4) | `_p_tokemb`, `_p_posemb`, `_p_lnfg`, `_p_lnfb` | the packs, the demos |
| Bias pointers (4) | `_bq`, `_bk`, `_bv`, `_bo` | the packs (the fused QKV bias split, the attention output bias) |

Beyond the names, anukulana depends on the config descriptor itself:

- **Its 8 slots** (V, C, T, nh, nkv, NL, F, attn_bias). anukulana stores them in every checkpoint and
  converted model as an F64 `[8]` tensor named `"cfg"`, in that order, and reads them back through
  `ru_cfg_init`.
- **Its size.** anukulana's frozen 1.x API takes a caller-allocated 64-byte `cfg` in every import
  entry (`anuk_gpt2_import(path, nh, T_run, cfg)` and its siblings).

## Ask

For 0.7.x, whichever way the public-names item goes:

1. **Use this list as the consumer set.** Either freeze these 29 names as they are, or give them
   public names and keep the underscore names as aliases through 1.x. anukulana moves to the
   public names in the release that adopts 0.7.x, as the roadmap's "migrate the consumers in the
   same release" asks.
2. **Update the roadmap's count** from 22 to 29, or link this file.
3. **For the extensible config:** keep slots 0–7 meaning what they mean now. If the descriptor grows
   past 64 bytes, a size function (the roadmap's `ru_cfg_slots()` idea) lets anukulana size its own
   allocations. But its public entries take a caller's 64-byte `cfg`, so a larger required size would
   be a 2.0 change for anukulana. An additive path keeps it a minor: new slots that default when
   absent, or a separate extension block.

anukulana's roadmap tracks its side under 1.7.x ("onto rupantara 0.7 → 1.0").

## Resolution (rupantara 0.6.2)

1. **This list is the consumer set.**
   - `docs/api.md` names the 29.
   - `tests/tcyr/layout.tcyr` (35 assertions) calls each by name, so a rename fails the build. It
     holds every offset and pointer to a value worked out by hand from the documented layout, so a
     moved field fails `make test`.
   - Whether 0.7.x freezes these names or adds public ones with these as aliases through 1.x is
     still that item's decision.
2. **The roadmap counts 29** and links this file, with the four groups listed.
3. **The extensible config item carries the constraints:**
   - slots 0–7 keep their meaning;
   - the 64-byte caller-allocated `cfg` makes a larger required descriptor a 2.0 change for
     anukūlana;
   - so growth should be additive: slots that default when absent, or a separate extension block,
     with `ru_cfg_slots()` sizing any larger form.

   `layout.tcyr` also checks that `ru_cfg_init` writes slots 0–7 in order and nothing past byte 64,
   and `docs/api.md` documents both.

## Resolution, continued (rupantara 0.7.0)

**The 0.7.x decision is made** ([ADR 0006](../../adr/0006-public-layout-names.md), Accepted):
public names, with the underscore names kept as aliases through 1.x.

- **Every helper has a public `ru_` name:** `ru_cfg_*`, `ru_o_*`, `ru_blk_base`, `ru_blk_size` and
  `ru_p_*`.
- **The 35 underscore names of 0.6 are one-line aliases,** this list's 29 among them. Each returns
  what it did, and `tests/tcyr/layout.tcyr` holds each pair equal.
- **anukūlana moves to the public names** in the release that adopts 0.7.x. That is cross-repo.
- **The extended descriptor (ADR 0005) keeps this file's constraints:**
  - slots 0–7 unchanged;
  - a 64-byte `cfg` never read past;
  - an additive, opt-in 24-slot form behind a marker in slot 7, sized by `ru_cfg_slots()`;
  - every value f64-exact.

## anukūlana's side (2026-12-15)

anukūlana declares rupantara **0.7.1** (its 1.7.0, 2026-12-15) and calls only the public names.
- **The rename:** all 233 calls to the 29 underscore helpers, in 10 source files and 6 test files,
  done mechanically by whole identifier from the alias table in `dist/rupantara.cyr`.
- **Its suites:** 691 passed on x86_64 and under qemu-aarch64.
- **Its real-checkpoint commands:** identical to anukūlana 1.6.2 on 0.6.1, all 14 on GPT-2,
  including the HF-fidelity gate. The tula files they write are byte-identical apart from the
  `anukulana.version` they record (1.7.0).

The aliases stay rupantara's 1.x promise, but its one known consumer no longer calls them.
