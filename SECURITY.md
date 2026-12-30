# Security

## Supported versions

Fixes land on `main` and ship in the next patch release. Only the latest 1.x
release is supported. [`STABILITY.md`](STABILITY.md)
says what a fix may change.

## Reporting a vulnerability

Please report privately through GitHub's **Security → Report a vulnerability**
on the repository (a private advisory), not in a public issue. Include the
version (`rupantara_version()` or `VERSION`), the config and inputs that
trigger the problem, and what you observed.

## Trust model

rupantara runs a transformer forward over buffers its caller owns. It parses no
files and no network data, and makes no system calls of its own beyond the
allocator. On AGNOS, `linear_fwd_gpu` also makes the `#83` dispatch syscall.
The inputs that can be wrong are the config, the packed parameters, the token
ids and the decode positions.

- **Validated (0.5.2).** The model entries check the config (`ru_cfg_check`),
  every token id against `[0, V)`, the decode position against `[0, T)` and
  the run length of the variable-length forward against `[1, T]` (0.6.0;
  only the first `n` ids are read or checked).
  They also check null pointers. Every buffer size is computed with
  overflow-checked arithmetic and capped at 2^56 elements, so a hostile config
  cannot wrap a size into a small allocation. A rejected call returns a
  negative code and writes nothing. The validated entries are `ru_model_fwd`,
  `ru_model_fwd_s`, `ru_model_fwd_n`, `ru_model_fwd_n_s`, `ru_model_fwd_last_s`,
  `ru_model_fwd_row`, `ru_model_fwd_row_s`, `ru_model_fwd_row_kv_s`, `ru_attn_fwd`, `ru_argmax`, and the sizing functions.
- **The extended descriptor (0.7.x).** rupantara reads only the 64 bytes of a plain
  descriptor. It reads 192 bytes (`ru_cfg_slots()` i64) only when slot 7 carries the
  extended marker, which only `ru_cfg_init_ext` writes. The marker is a large magic
  value, so a malformed attn_bias (2–6, or any small value) is still rejected without a
  read past byte 64. The setters refuse a plain descriptor and write nothing.
  - **A descriptor from a file:** pass its fields through `ru_cfg_init`, which never
    writes the marker, so a hostile field is rejected. Through 0.8.0 it stored the
    field as given, and a 64-byte descriptor carrying the marker was read 128 bytes past its
    end.
  - A caller who writes raw slots into a 64-byte buffer by hand must check
    `ru_cfg_ext(cfg) == 0`, which reads only slot 7.
- **Caller's contract.** The leaf kernels (`ru_ln_fwd`, `ru_attn_core_fwd`,
  `ru_head_fwd_row`, …) take dims and buffers on trust and check nothing, as
  rosnet's do. Each buffer must hold what `docs/api.md` says for its dims. A
  consumer that builds its own forward from them should run `ru_cfg_check`
  once.
- **Overlap and mutation** are the caller's too. Outputs and scratch must not overlap
  the inputs, and the descriptor, parameters and token ids must not change during a
  call: they are checked once and read again.
- **Parameter values** are not checked. NaN or Inf weights give NaN or Inf
  outputs, never an out-of-bounds access. `ru_argmax` on a NaN row returns 0.
- **Memory.** `ru_model_fwd`, `ru_model_fwd_n` and `ru_model_fwd_row` allocate per
  call from a bump allocator that never frees. A long-running caller should use the
  `_s` entries, which allocate nothing.
- **A valid config can still end the process.** rosnet's allocator prints a message
  and exits when memory runs out, and for any single request over 2 GiB. A caller that
  takes a config from an untrusted file should bound the sizing functions' counts
  before allocating them.
- **Concurrency.** The forward entries keep no global state that affects a result, and
  are reentrant on distinct buffers. rosnet's `linear_fwd` fills a table of constants on
  first use, with the same values from every thread. `linear_fwd_gpu` is not reentrant, because its tile
  scratch is module-global. It is experimental, outside the 1.x promise
  (ADR 0008), and no rupantara entry calls it.

## Audits

- [`docs/audit/2026-12-21-audit.md`](docs/audit/2026-12-21-audit.md): the freeze
  candidate's re-audit of what 0.6 and 0.7 added. It fixed a 64-byte descriptor read
  past its end, two entries that crashed on a null pointer they were documented to
  reject, and an extended descriptor that could silently become the plain one.
- [`docs/audit/2026-11-09-audit.md`](docs/audit/2026-11-09-audit.md): the 0.5.2
  P(-1) sweep. It fixed a heap out-of-bounds write on decode past the context
  window, unchecked configs, and unbounded heap growth in decode loops.
