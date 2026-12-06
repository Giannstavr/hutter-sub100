"""Layer 1 V20: V19 + Brick V20-A (Causal Taxobox Taxonomy Tree + Succession Box Chaining).

100% Bit-Exact Reversible Layer 1 stack:
  - V20-A (`src/brick_v20a_taxo_succ.py`):
      * {{Taxobox}} deterministic bottom-up causal taxonomy tree (predicts
        ancestor ranks familia/ordo/classis/phylum/regnum/color at 0 bits!)
      * {{start box}} / {{succession box}} / {{end box}} field extraction +
        `before == prev_after` & `title == prev_title` chaining at 0 bits!
  - Full V19 stack (`src/layer1_v19.py`):
      * B1+ US Census Rambot + UT Austin + {{yearbox}}
      * V5 + lcp_suffix_pipes + B3/B4 + V15 ISBN/a-an/P3/nums
      * V19 C-speed XML entities + Wiki/HTML markup + Exact Boilerplate Table
      * V18 Front-Coded MDL Dict + V18b/V19 Binary Numbers + MTF Side-Streams
"""

from __future__ import annotations

from dataclasses import dataclass

from .brick_v20a_taxo_succ import decode_v20a_taxo_succ, encode_v20a_taxo_succ
from .layer1_v19 import Layer1V19Config, decode_layer1_v19, encode_layer1_v19, extract_b2_prewarm_bytes

_V20A_KEYS = (
    "b1_taxo_meta",
    "b1_taxo_n",
    "b1_taxo_kid",
    "b1_taxo_kraw",
    "b1_taxo_fl",
    "b1_taxo_val",
    "b1_succ_meta",
    "b1_succ_n",
    "b1_succ_kid",
    "b1_succ_kraw",
    "b1_succ_fl",
    "b1_succ_val",
)


@dataclass
class Layer1V20Config(Layer1V19Config):
    enable_v20a_taxo_succ: bool = True


def encode_layer1_v20(
    raw_bytes: bytes,
    cfg: Layer1V20Config | None = None,
    verbose: bool = False,
) -> dict[str, bytes]:
    cfg = cfg or Layer1V20Config()
    v20a_sides: dict[str, bytes] = {}
    work = raw_bytes
    if cfg.enable_v20a_taxo_succ:
        work, v20a_sides, stats = encode_v20a_taxo_succ(raw_bytes)
        if verbose:
            print(
                f"  [V20-A] taxo={stats['taxo_n']} (pred={stats['taxo_pred']}) | "
                f"succ={stats['succ_n']} (chain={stats['succ_chain']}) | "
                f"raw_stripped={stats['raw_stripped']:,} B"
            )
    streams = encode_layer1_v19(work, cfg=cfg, verbose=verbose)
    for k, v in v20a_sides.items():
        streams[k] = v
    return streams


def decode_layer1_v20(
    streams: dict[str, bytes],
    cfg: Layer1V20Config | None = None,
) -> bytes:
    cfg = cfg or Layer1V20Config()
    v20a_sides = {k: streams[k] for k in _V20A_KEYS if k in streams}
    v19_streams = {k: v for k, v in streams.items() if k not in v20a_sides}
    work = decode_layer1_v19(v19_streams, cfg=cfg)
    if cfg.enable_v20a_taxo_succ and v20a_sides:
        return decode_v20a_taxo_succ(work, v20a_sides)
    return work


__all__ = [
    "Layer1V20Config",
    "encode_layer1_v20",
    "decode_layer1_v20",
    "extract_b2_prewarm_bytes",
]
