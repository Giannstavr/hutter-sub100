"""Brick V20-A: {{Taxobox}} Deterministic Causal Taxonomy Tree + {{succession box}} Chaining.

100% Bit-Exact Reversible pre-V5 extractor operating directly on raw Wikipedia XML:
  1. {{Taxobox}} Causal Taxonomy Tree:
     - Extracts {{Taxobox ... \\n}} blocks into compact columnar side-streams
       (`b1_taxo_meta`, `b1_taxo_keys`, `b1_taxo_flags`, `b1_taxo_vals`).
     - Maintains a strictly causal online parent map learned from earlier pages:
       lowest present descendant rank (genus/familia/ordo/classis/phylum/regnum)
       predicts every ancestor rank (familia/ordo/classis/phylum/regnum/color) at 0 bits!
  2. {{start box}} / {{succession box}} / {{end box}} Chaining:
     - Strips repeated template/field wrappers into `b1_succ_*` side-streams.
     - Predicts `before == prev_after` (succession chaining!) and `title == prev_title` at 0 bits!
"""

from __future__ import annotations

import re
import struct

# Taxonomic ranks ordered strictly from most specific (child) to most general (ancestor)
_TAXO_RANKS: tuple[str, ...] = (
    "species",
    "genus",
    "subfamilia",
    "familia",
    "superfamilia",
    "subordo",
    "ordo",
    "infraclassis",
    "subclassis",
    "classis",
    "subphylum",
    "phylum",
    "divisio",
    "regnum",
    "color",
)
_RANK_IDX: dict[str, int] = {r: i for i, r in enumerate(_TAXO_RANKS)}

# Match {{Taxobox ... \n}} without nested {{Taxobox
_TAXO_RE = re.compile(rb"\{\{[Tt]axobox\r?\n(?:(?!\{\{[Tt]axobox)[\s\S]){20,4000}?\r?\n\}\}")
_KV_LINE_RE = re.compile(rb"^(\|\s*([a-zA-Z0-9_]+)\s*=\s*)(.*)$")

# Match {{start box}} ... {{end box}}
_SUCC_RE = re.compile(rb"\{\{start box\}\}[\s\S]{15,6000}?\{\{end box\}\}")

_TAXO_MARK = b"\x02TX\x03"
_SUCC_MARK = b"\x02SX\x03"


def _parse_taxo_lines(block: bytes) -> tuple[bytes, list[tuple[bytes, str, bytes]]]:
    """Split a {{Taxobox ... \\n}} block into (header_line, [(key_prefix, rank_name, val), ...])."""
    lines = block.split(b"\n")
    hdr = lines[0]
    # lines[-1] is "}}" (or "\r}}")
    items: list[tuple[bytes, str, bytes]] = []
    for ln in lines[1:-1]:
        m = _KV_LINE_RE.match(ln)
        if m:
            kp, kname, val = m.group(1), m.group(2).decode("ascii", errors="ignore").lower(), m.group(3)
            items.append((kp, kname, val))
        else:
            items.append((b"", "", ln))
    return hdr, items


def encode_v20a_taxo_succ(raw: bytes) -> tuple[bytes, dict[str, bytes], dict[str, int]]:
    """Extract {{Taxobox}} and {{start box}}..{{end box}} with causal prediction. 100% bit-exact."""
    # Guard markers if ever present in raw
    if _TAXO_MARK in raw or _SUCC_MARK in raw:
        # Rare fallback: do nothing if markers already appear in raw
        return raw, {}, {"taxo_n": 0, "taxo_pred": 0, "succ_n": 0, "succ_chain": 0, "raw_stripped": 0}

    # --- 1. Taxobox extraction with causal taxonomy tree ---
    # parent_map[(child_rank_idx, child_val, parent_rank_idx)] = parent_val
    parent_map: dict[tuple[int, bytes, int], bytes] = {}
    taxo_hdrs: list[bytes] = []
    taxo_trail: list[bytes] = []
    taxo_nlines = bytearray()
    taxo_keys: list[bytes] = []
    taxo_flags = bytearray()
    taxo_vals: list[bytes] = []
    taxo_key_vocab: dict[bytes, int] = {}
    taxo_key_list: list[bytes] = []
    taxo_key_ids = bytearray()

    n_taxo = 0
    n_taxo_pred = 0
    raw_stripped = 0

    def _get_key_id(kp: bytes) -> int:
        kid = taxo_key_vocab.get(kp)
        if kid is None:
            if len(taxo_key_list) < 250:
                kid = len(taxo_key_list)
                taxo_key_vocab[kp] = kid
                taxo_key_list.append(kp)
            else:
                return 255
        return kid

    def _sub_taxo(m: re.Match[bytes]) -> bytes:
        nonlocal n_taxo, n_taxo_pred, raw_stripped
        blk = m.group(0)
        lines = blk.split(b"\n")
        if len(lines) < 3 or len(lines) > 250:
            return blk
        hdr, items = _parse_taxo_lines(blk)
        n_taxo += 1
        raw_stripped += len(blk) - len(_TAXO_MARK)

        taxo_hdrs.append(hdr)
        taxo_trail.append(lines[-1])
        taxo_nlines.append(len(items))

        # Collect present ranks in this box: ridx -> val (first occurrence if duplicated)
        rank_val: dict[int, bytes] = {}
        for _, rname, val in items:
            ridx = _RANK_IDX.get(rname)
            if ridx is not None and val and ridx not in rank_val:
                rank_val[ridx] = val
        present_sorted = sorted(rank_val.items())  # bottom-up: most specific (lowest ridx) first!

        # For each line, check if the lowest present descendant c_idx < ridx with an entry
        # in parent_map predicts val! Decoder reconstructs bottom-up so all c_idx < ridx are known!
        for kp, rname, val in items:
            kid = _get_key_id(kp)
            taxo_key_ids.append(kid)
            if kid == 255:
                taxo_keys.append(kp)

            ridx = _RANK_IDX.get(rname)
            predicted = False
            if ridx is not None and val:
                for c_idx, c_val in present_sorted:
                    if c_idx >= ridx:
                        break
                    pred_val = parent_map.get((c_idx, c_val, ridx))
                    if pred_val is not None:
                        predicted = (pred_val == val)
                        break

            if predicted:
                taxo_flags.append(1)
                n_taxo_pred += 1
            else:
                taxo_flags.append(0)
                taxo_vals.append(val)

        # Update causal parent_map from all (child, ancestor) pairs in this box
        for i in range(len(present_sorted)):
            c_idx, c_val = present_sorted[i]
            for j in range(i + 1, len(present_sorted)):
                p_idx, p_val = present_sorted[j]
                parent_map[(c_idx, c_val, p_idx)] = p_val

        return _TAXO_MARK

    work = _TAXO_RE.sub(_sub_taxo, raw)

    # --- 2. Succession Box extraction with before==prev_after & title==prev_title chaining ---
    succ_nlines = bytearray()
    succ_key_vocab: dict[bytes, int] = {}
    succ_key_list: list[bytes] = []
    succ_key_ids = bytearray()
    succ_keys: list[bytes] = []
    succ_flags = bytearray()  # 0=literal, 1=before==prev_after, 2=title==prev_title
    succ_vals: list[bytes] = []

    n_succ = 0
    n_succ_chain = 0

    def _get_skey_id(kp: bytes) -> int:
        kid = succ_key_vocab.get(kp)
        if kid is None:
            if len(succ_key_list) < 250:
                kid = len(succ_key_list)
                succ_key_vocab[kp] = kid
                succ_key_list.append(kp)
            else:
                return 255
        return kid

    def _sub_succ(m: re.Match[bytes]) -> bytes:
        nonlocal n_succ, n_succ_chain, raw_stripped
        blk = m.group(0)
        lines = blk.split(b"\n")
        if len(lines) < 3 or len(lines) > 250:
            return blk
        n_succ += 1
        raw_stripped += len(blk) - len(_SUCC_MARK)
        succ_nlines.append(len(lines))

        prev_after: bytes | None = None
        prev_title: bytes | None = None
        for ln in lines:
            km = _KV_LINE_RE.match(ln)
            if km:
                kp, kname, val = km.group(1), km.group(2).decode("ascii", errors="ignore").lower(), km.group(3)
            else:
                kp, kname, val = b"", "", ln

            kid = _get_skey_id(kp)
            succ_key_ids.append(kid)
            if kid == 255:
                succ_keys.append(kp)

            if kname == "before" and prev_after is not None and val == prev_after:
                succ_flags.append(1)
                n_succ_chain += 1
            elif kname == "title" and prev_title is not None and val == prev_title:
                succ_flags.append(2)
                n_succ_chain += 1
            else:
                succ_flags.append(0)
                succ_vals.append(val)

            if kname == "after" and val:
                prev_after = val
            elif kname == "title" and val:
                prev_title = val

        return _SUCC_MARK

    work = _SUCC_RE.sub(_sub_succ, work)

    sides: dict[str, bytes] = {}
    if n_taxo > 0:
        sides["b1_taxo_meta"] = (
            struct.pack("<I", len(taxo_key_list))
            + b"\x00".join(taxo_key_list)
            + b"\x01"
            + b"\n".join(taxo_hdrs)
            + b"\x01"
            + b"\n".join(taxo_trail)
        )
        sides["b1_taxo_n"] = bytes(taxo_nlines)
        sides["b1_taxo_kid"] = bytes(taxo_key_ids)
        if taxo_keys:
            sides["b1_taxo_kraw"] = b"\x00".join(taxo_keys)
        sides["b1_taxo_fl"] = bytes(taxo_flags)
        sides["b1_taxo_val"] = b"\n".join(taxo_vals)

    if n_succ > 0:
        sides["b1_succ_meta"] = struct.pack("<I", len(succ_key_list)) + b"\x00".join(succ_key_list)
        sides["b1_succ_n"] = bytes(succ_nlines)
        sides["b1_succ_kid"] = bytes(succ_key_ids)
        if succ_keys:
            sides["b1_succ_kraw"] = b"\x00".join(succ_keys)
        sides["b1_succ_fl"] = bytes(succ_flags)
        sides["b1_succ_val"] = b"\n".join(succ_vals)

    stats = {
        "taxo_n": n_taxo,
        "taxo_pred": n_taxo_pred,
        "succ_n": n_succ,
        "succ_chain": n_succ_chain,
        "raw_stripped": raw_stripped,
    }
    return work, sides, stats


def decode_v20a_taxo_succ(work: bytes, sides: dict[str, bytes]) -> bytes:
    """Exact bit-for-bit inverse of encode_v20a_taxo_succ."""
    res = work

    # --- 1. Undo Succession Boxes ---
    if "b1_succ_n" in sides:
        meta = sides["b1_succ_meta"]
        n_kv = struct.unpack("<I", meta[:4])[0]
        key_list = meta[4:].split(b"\x00") if n_kv > 0 else []
        nlines = sides["b1_succ_n"]
        kids = sides["b1_succ_kid"]
        kraw = sides.get("b1_succ_kraw", b"").split(b"\x00") if "b1_succ_kraw" in sides else []
        flags = sides["b1_succ_fl"]
        vals = sides["b1_succ_val"].split(b"\n") if sides["b1_succ_val"] or (0 in flags) else []

        parts = res.split(_SUCC_MARK)
        assert len(parts) == len(nlines) + 1, f"succ marker count mismatch: {len(parts)-1} vs {len(nlines)}"
        out = [parts[0]]
        pi = 0
        ki = 0
        vi = 0
        for bi, nl in enumerate(nlines):
            prev_after: bytes | None = None
            prev_title: bytes | None = None
            blines: list[bytes] = []
            for _ in range(nl):
                kid = kids[pi]
                fl = flags[pi]
                pi += 1
                if kid == 255:
                    kp = kraw[ki]
                    ki += 1
                else:
                    kp = key_list[kid]

                kname = ""
                if kp:
                    km = _KV_LINE_RE.match(kp)
                    if km:
                        kname = km.group(2).decode("ascii", errors="ignore").lower()

                if fl == 1:
                    val = prev_after if prev_after is not None else b""
                elif fl == 2:
                    val = prev_title if prev_title is not None else b""
                else:
                    val = vals[vi]
                    vi += 1

                if kname == "after" and val:
                    prev_after = val
                elif kname == "title" and val:
                    prev_title = val
                blines.append(kp + val)
            out.append(b"\n".join(blines))
            out.append(parts[bi + 1])
        res = b"".join(out)

    # --- 2. Undo Taxoboxes (with identical causal parent_map!) ---
    if "b1_taxo_n" in sides:
        meta = sides["b1_taxo_meta"]
        n_kv = struct.unpack("<I", meta[:4])[0]
        rest = meta[4:]
        # Split into key_list, hdrs, trail by \x01
        p1, p2, p3 = rest.split(b"\x01", 2)
        key_list = p1.split(b"\x00") if n_kv > 0 else []
        hdrs = p2.split(b"\n")
        trails = p3.split(b"\n")
        nlines = sides["b1_taxo_n"]
        kids = sides["b1_taxo_kid"]
        kraw = sides.get("b1_taxo_kraw", b"").split(b"\x00") if "b1_taxo_kraw" in sides else []
        flags = sides["b1_taxo_fl"]
        vals = sides["b1_taxo_val"].split(b"\n") if sides["b1_taxo_val"] or (0 in flags) else []

        parts = res.split(_TAXO_MARK)
        assert len(parts) == len(nlines) + 1, f"taxo marker count mismatch: {len(parts)-1} vs {len(nlines)}"
        parent_map: dict[tuple[int, bytes, int], bytes] = {}
        out = [parts[0]]
        pi = 0
        ki = 0
        vi = 0
        for bi, nl in enumerate(nlines):
            # Pass 1: read all literal lines and record line slots
            raw_items: list[tuple[bytes, int | None, int, bytes | None]] = []
            decoded_ranks: dict[int, bytes] = {}
            for _ in range(nl):
                kid = kids[pi]
                fl = flags[pi]
                pi += 1
                if kid == 255:
                    kp = kraw[ki]
                    ki += 1
                else:
                    kp = key_list[kid]
                ridx = None
                if kp:
                    km = _KV_LINE_RE.match(kp)
                    if km:
                        ridx = _RANK_IDX.get(km.group(2).decode("ascii", errors="ignore").lower())
                if fl == 0:
                    val = vals[vi]
                    vi += 1
                    raw_items.append((kp, ridx, 0, val))
                    if ridx is not None and val and ridx not in decoded_ranks:
                        decoded_ranks[ridx] = val
                else:
                    raw_items.append((kp, ridx, 1, None))

            # Pass 2: resolve predicted lines strictly BOTTOM-UP (lowest ridx first!)
            pred_indices = sorted(
                [idx for idx, (_, ridx, fl, _) in enumerate(raw_items) if fl == 1 and ridx is not None],
                key=lambda idx: raw_items[idx][1],  # type: ignore[arg-type]
            )
            resolved: dict[int, bytes] = {}
            for idx in pred_indices:
                _, ridx, _, _ = raw_items[idx]
                assert ridx is not None
                pval = None
                for c_idx in sorted(decoded_ranks.keys()):
                    if c_idx >= ridx:
                        break
                    cand = parent_map.get((c_idx, decoded_ranks[c_idx], ridx))
                    if cand is not None:
                        pval = cand
                        break
                assert pval is not None, f"Taxobox decode failed for ridx={ridx}"
                resolved[idx] = pval
                if ridx not in decoded_ranks:
                    decoded_ranks[ridx] = pval

            blines = [hdrs[bi]]
            for idx, (kp, _, fl, val) in enumerate(raw_items):
                if fl == 1:
                    blines.append(kp + resolved[idx])
                else:
                    blines.append(kp + (val if val is not None else b""))
            blines.append(trails[bi])

            # Update causal parent_map identically to encoder!
            present_sorted = sorted(decoded_ranks.items())
            for i in range(len(present_sorted)):
                c_idx, c_val = present_sorted[i]
                for j in range(i + 1, len(present_sorted)):
                    p_idx, p_val = present_sorted[j]
                    parent_map[(c_idx, c_val, p_idx)] = p_val

            out.append(b"\n".join(blines))
            out.append(parts[bi + 1])
        res = b"".join(out)

    return res
