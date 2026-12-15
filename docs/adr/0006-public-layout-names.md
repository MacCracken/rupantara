# 0006 — Public names for the layout helpers; the underscore names stay as aliases through 1.x

**Status**: Accepted
**Date**: 2026-12-15

## Context

An importer fills rupantara's packed parameter buffer through its layout helpers instead
of hard-coding offsets. Through 0.6 those helpers had underscore names: `_cfg_*`,
`_ru_o_*`, `_ru_blk_base`, `_p_*`, `_bq` / `_bk` / `_bv` / `_bo`.

- **anukūlana calls 29 of them**
  (`docs/development/issues/2026-11-09-anukulana-uses-29-layout-helpers.md`). In Cyrius
  a leading underscore marks a private name. The docs called these "part of the layout
  contract" anyway, so the surface 1.0 freezes would have frozen private-looking names.
- **The extended descriptor (ADR 0005) adds helpers:** readers for slots 8–16, offsets
  and pointers for the modern tail, and the untied head.
- **The roadmap left the choice to 0.7.x:** freeze the underscore names as they are, or
  give them public names and keep the underscore names as aliases through 1.x.

## Decision

**Every layout helper has a public `ru_` name, which is the implementation. The 35
underscore names of 0.6 are one-line aliases of them, kept through 1.x. New code, and
every new helper, uses only the public names.**

The public names are snake_case, all lowercase (`ru_cfg_v`, `ru_o_wq`). cyrlint requires
that of a public name. It exempts underscore names, which is how `_cfg_V` and `_ru_o_Wq`
passed through 0.6.

| 0.6 name | Public name |
|---|---|
| `_cfg_V` … `_cfg_bias`, `_cfg_Ckv` | `ru_cfg_v` … `ru_cfg_bias`, `ru_cfg_ckv` |
| `_ru_o_ln1g` … `_ru_o_bproj`, `_ru_o_bq` … `_ru_o_bo` | `ru_o_ln1g` … `ru_o_bproj`, `ru_o_bq` … `ru_o_bo` |
| `_ru_blk(cfg)` | `ru_blk_size(cfg)` |
| `_ru_blk_base(cfg, L)` | `ru_blk_base(cfg, L)` |
| `_p_tokemb`, `_p_posemb`, `_p_lnfg`, `_p_lnfb` | `ru_p_tokemb`, `ru_p_posemb`, `ru_p_lnfg`, `ru_p_lnfb` |
| `_bq`, `_bk`, `_bv`, `_bo` | `ru_p_bq`, `ru_p_bk`, `ru_p_bv`, `ru_p_bo` |

- **New public helpers have no underscore twin:**
  - the readers `ru_cfg_ext`, `ru_cfg_norm_kind`, `ru_cfg_norm_eps_inv`,
    `ru_cfg_pos_kind`, `ru_cfg_rope_base`, `ru_cfg_rope_scaling`, `ru_cfg_mlp_kind`,
    `ru_cfg_head_kind`, `ru_cfg_qk_norm` and `ru_cfg_attn_gate`;
  - the offsets `ru_o_qgain`, `ru_o_kgain`, `ru_o_gate`, `ru_o_w3` and `ru_o_b3`;
  - the pointers `ru_p_head` and `ru_p_qgain` … `ru_p_b3`.
- **The arguments are the same**, in the same order. Each alias returns exactly what its
  public name returns. `tests/tcyr/layout.tcyr` checks all 35 pairs on a plain and an
  extended descriptor, and still pins the 29 names anukūlana calls, by name and by
  hand-worked value.
- **One meaning changed, for an extended descriptor only.** `ru_p_posemb` (and so
  `_p_posemb`) returns 0 under RoPE, whose layout has no `pos_emb`.

## Consequences

- **Positive:**
  - The frozen surface has public names. An importer can read `ru_o_wq(cfg)` without
    wondering whether it is private.
  - Nothing breaks. anukūlana 1.x keeps compiling and packing through the aliases, and it
    can move to the public names in the release that adopts 0.7.x.
  - Unused aliases cost a consumer nothing: DCE drops them.
- **Negative:**
  - 35 extra names to carry through 1.x.
  - An internal call through an alias costs one more call. No internal code calls them
    any more.
- **Neutral:**
  - Removing the aliases is a 2.0 change, to be listed in a deprecation note when the
    time comes.

## Alternatives considered

- **Freeze the underscore names as they are.** Rejected: the frozen API would mix
  conventions, private-looking names next to `ru_` ones. Every new helper would have
  to choose a style too.
- **Rename, with no aliases.** Rejected: it breaks anukūlana's packs the day it moves
  its pin, for a cosmetic gain. The roadmap asked for the migration to be smooth.
- **Different names** (`ru_off_wq`, `ru_layout_wq`). Rejected: `ru_o_*` and `ru_p_*`
  keep the 0.6 shape, so the alias table is the old name, lowercased, without its
  underscore. The exceptions (`ru_blk_size`, `ru_p_b?`) read clearer than the old
  names did.
- **Keep the capitals** (`ru_cfg_V`, `ru_o_Wq`), matching the math. Rejected: cyrlint
  warns on them, and `make lint` is a gate.
