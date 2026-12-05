"""Layer 1 V17: Fast V16 + Brick B1+ Multi-Bot & Columnar Arithmetic Extractor.

100% Bit-Exact Reversible Layer 1 transform combining:
  - Brick B1+ (`src/brick_b1_bot_templates.py`):
      * US Census 2000 Rambot lead/coords/geography/demographics/Mapit extraction
        with deterministic math prediction (DMS from lat/lon, km^2 from mi^2,
        White% & Age 25-44% from 100% sum, cross-block pop/hh/Mapit dedup,
        correlated income deltas)
      * {{yearbox|...}} deterministic 17-field calendar math
      * UT Austin 2,616-page public-domain map boilerplate
  - Fast Numba-JIT V16 (`src/layer1_v16.py`):
      * V5 XML/Wiki decomposition + V15 comment dedup + B3a/B3b + B4b IPv4 pack
      * ISBN-10 + a/an 44-exception rule + P3 case folding + multi-digit number
        isolation + Space-Absorbed MDL Dictionary (V14/V15)
"""

from __future__ import annotations

from dataclasses import dataclass

from .brick_b1_bot_templates import BrickB1BotExtractor
from .layer1_v16 import Layer1V16Config, decode_layer1_v16, encode_layer1_v16


@dataclass
class Layer1V17Config(Layer1V16Config):
    enable_b1_bots: bool = True


def encode_layer1_v17(
    raw_bytes: bytes,
    cfg: Layer1V17Config | None = None,
    verbose: bool = False,
) -> dict[str, bytes]:
    cfg = cfg or Layer1V17Config()
    b1_sides: dict[str, bytes] = {}
    work = raw_bytes
    if cfg.enable_b1_bots:
        ext = BrickB1BotExtractor()
        work, b1_sides, stats = ext.encode(raw_bytes)
        if verbose:
            print(
                f"  [V17 B1+] matched={stats['raw_matched_bytes']:,} B "
                f"({100.0 * stats['raw_matched_bytes'] / max(1, len(raw_bytes)):.2f}%) "
                f"| lead={stats['lead']} coord={stats['coord']} "
                f"geog={stats['geog_nw'] + stats['geog_w']} dem1={stats['dem1']} "
                f"mapit={stats['mapit']} utex={stats['utex']} ybox={stats['ybox']}"
            )
    streams = encode_layer1_v16(work, cfg=cfg, verbose=verbose)
    for k, v in b1_sides.items():
        streams[k] = v
    return streams


def decode_layer1_v17(
    streams: dict[str, bytes],
    cfg: Layer1V17Config | None = None,
) -> bytes:
    cfg = cfg or Layer1V17Config()
    b1_sides = {k: v for k, v in streams.items() if k.startswith("b1_")}
    v16_streams = {k: v for k, v in streams.items() if not k.startswith("b1_")}
    work = decode_layer1_v16(v16_streams, cfg=cfg)
    if cfg.enable_b1_bots and b1_sides:
        ext = BrickB1BotExtractor()
        return ext.decode(work, b1_sides)
    return work
