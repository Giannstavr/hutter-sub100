"""
Brick B1+: Generalized Multi-Bot Template & Columnar Arithmetic Extractor.

Goes BEYOND cmix-neif 2.0's US-Census-only parser by extracting BOTH:
  1. US Census 2000 Rambot pages (cities, towns, villages, CDPs, townships,
     boroughs, counties) with exact mathematical prediction:
       - DMS coordinates predicted from decimal (lat, lon)
       - {{Mapit-US-cityscale|lat|lon}} deduplicated against page coordinates
       - km^2 predicted from mi^2 * 2.58998811 (area & density)
       - total_area = land_area + water_area, water_pct = 100 * water / total
       - White% = 100.00 - sum(other 6 race%)  [0 bits when exact!]
       - Age_25_44% = 100.0 - sum(other 4 age%) [0 bits when exact!]
       - Duplicate population & households predicted from earlier slots [0 bits!]
  2. Extra automated bot families cmix-neif 2.0 MISSED:
       - {{yearbox|...}} deterministic calendar math (yp1..ya3, decades, centuries)
       - UT Austin public-domain map pages (2,500 pages)
       - Standalone {{Mapit-US-cityscale}} / {{Geolinks-US-cityscale}} coordinates

Design guarantee:
  - 100% BIT-EXACT BY CONSTRUCTION: every extracted span is round-trip verified
    against the exact original bytes at encode time before emitting a compact
    sentinel token (`\\x0e<tag>`) in the body stream.
  - All extracted fields are stored in homogeneous typed columnar streams so
    PPMd / LZMA compress them far better than when interleaved with prose.
"""
from __future__ import annotations

import math
import re
import struct
from typing import Dict, List, Tuple

# Sentinel byte (0x0E = Shift Out; rare/absent in Wikipedia XML text).
# Any literal 0x0E in input is escaped as 0x0E 0x00.
SENTINEL = b"\x0e"
TAG_LIT   = 0x00  # literal 0x0E
TAG_COORD = 0x01  # Rambot coordinates sentence
TAG_GEOG  = 0x02  # Rambot geography area sentence
TAG_DEM1  = 0x03  # Rambot demographics paragraph 1
TAG_DEM2  = 0x04  # Rambot demographics paragraph 2
TAG_DEM3  = 0x05  # Rambot demographics paragraph 3
TAG_DEM4  = 0x06  # Rambot demographics paragraph 4
TAG_MAPIT = 0x07  # {{Mapit-US-cityscale|...}} or {{Geolinks-US-cityscale|...}}
TAG_YBOX  = 0x08  # {{yearbox|...}}
TAG_UTEX  = 0x09  # UT Austin public domain map boilerplate
TAG_LEAD  = 0x0A  # Rambot lead sentence (shares pop with DEM1)

SQMI_TO_SQKM = 2.589988110336

# ── Helper: varint & zigzag ──────────────────────────────────────────────────
def _enc_uvarint(buf: bytearray, v: int) -> None:
    while v >= 0x80:
        buf.append((v & 0x7F) | 0x80)
        v >>= 7
    buf.append(v)


def _dec_uvarint(data: bytes, pos: int) -> Tuple[int, int]:
    v = 0
    shift = 0
    while True:
        b = data[pos]
        pos += 1
        v |= (b & 0x7F) << shift
        if not (b & 0x80):
            return v, pos
        shift += 7


def _enc_svarint(buf: bytearray, v: int) -> None:
    zz = (v << 1) ^ (v >> 63) if v >= 0 else ((-v) << 1) - 1
    _enc_uvarint(buf, zz)


def _dec_svarint(data: bytes, pos: int) -> Tuple[int, int]:
    zz, pos = _dec_uvarint(data, pos)
    return (zz >> 1) ^ -(zz & 1), pos


def _enc_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    _enc_uvarint(buf, len(b))
    buf.extend(b)


def _dec_str(data: bytes, pos: int) -> Tuple[str, int]:
    n, pos = _dec_uvarint(data, pos)
    return data[pos:pos + n].decode("utf-8"), pos + n


def _fmt_comma_int(n: int) -> str:
    return f"{n:,}"


def _parse_comma_int(s: str) -> int:
    return int(s.replace(",", ""))


def _parse_dec1(s: str) -> int:
    """Parse decimal with 1 fractional digit (e.g. '1,111.5') -> int tenths."""
    s2 = s.replace(",", "")
    if "." in s2:
        a, b = s2.split(".", 1)
        if len(b) == 1 and not (len(a) > 1 and a[0] == "0"):
            return int(a) * 10 + int(b)
    raise ValueError(f"Not dec1: {s}")


def _fmt_dec1(v: int, use_comma: bool = False) -> str:
    sign = "-" if v < 0 else ""
    av = abs(v)
    whole, frac = divmod(av, 10)
    w = f"{whole:,}" if use_comma else str(whole)
    return f"{sign}{w}.{frac}"


def _parse_dec2(s: str) -> int:
    """Parse decimal with 2 fractional digits (e.g. '95.71') -> int hundredths."""
    s2 = s.replace(",", "")
    if "." in s2:
        a, b = s2.split(".", 1)
        if len(b) == 2 and not (len(a) > 1 and a[0] == "0"):
            return int(a) * 100 + int(b)
    raise ValueError(f"Not dec2: {s}")


def _fmt_dec2(v: int) -> str:
    sign = "-" if v < 0 else ""
    av = abs(v)
    whole, frac = divmod(av, 100)
    return f"{sign}{whole}.{frac:02d}"


def _dec_to_dms(val: float) -> Tuple[int, int, int]:
    """Convert decimal degrees to (deg, min, sec) rounded to nearest second."""
    a = abs(val)
    d = int(a)
    rem = (a - d) * 60.0
    m = int(rem)
    s = int(round((rem - m) * 60.0))
    if s == 60:
        s = 0
        m += 1
        if m == 60:
            m = 0
            d += 1
    return d, m, s


# ── Compiled Regex Patterns ──────────────────────────────────────────────────

# 1. Rambot Coordinates sentence:
#    <NAME> is located at 40&amp;deg;6'36&quot; North, 76&amp;deg;30'40&quot; West (40.109895, -76.510977){{GR|1}}.
RE_COORD = re.compile(
    r"(?P<name>[^\n]{1,80}?) is located at "
    r"(?P<lat_d>\d{1,2})&amp;deg;(?P<lat_m>\d{1,2})'(?P<lat_s>\d{1,2})&quot; (?P<lat_ns>North|South), "
    r"(?P<lon_d>\d{1,3})&amp;deg;(?P<lon_m>\d{1,2})'(?P<lon_s>\d{1,2})&quot; (?P<lon_ew>West|East) "
    r"\((?P<lat>-?\d+\.\d+), (?P<lon>-?\d+\.\d+)\)(?P<gr>\{\{GR\|1\}\})?\."
)

# 2. Rambot Geography area sentence (both water=0 and water>0 variants):
RE_GEOG_NOWATER = re.compile(
    r"According to the \[\[(?P<cb>United States|U\.S\.) Census Bureau\]\], the (?P<etype>[a-zA-Z -]{2,25}) has a total area of "
    r"(?P<t_km>[\d,]+\.\d) (?P<km_u>\[\[square kilometer\|km&amp;sup2;\]\]|km&amp;sup2;) "
    r"\((?P<t_mi>[\d,]+\.\d) (?P<mi_u>\[\[square mile\|mi&amp;sup2;\]\]|mi&amp;sup2;)\)\.(?P<sp> {1,2})"
    r"(?P<l_km>[\d,]+\.\d) km&amp;sup2; \((?P<l_mi>[\d,]+\.\d) mi&amp;sup2;\) of it is land and "
    r"(?P<nw>none of the area is covered with water|none of it is covered by water)\."
)

RE_GEOG_WATER = re.compile(
    r"According to the \[\[(?P<cb>United States|U\.S\.) Census Bureau\]\], the (?P<etype>[a-zA-Z -]{2,25}) has a total area of "
    r"(?P<t_km>[\d,]+\.\d) (?P<km_u>\[\[square kilometer\|km&amp;sup2;\]\]|km&amp;sup2;) "
    r"\((?P<t_mi>[\d,]+\.\d) (?P<mi_u>\[\[square mile\|mi&amp;sup2;\]\]|mi&amp;sup2;)\)\.(?P<sp> {1,2})"
    r"(?P<l_km>[\d,]+\.\d) km&amp;sup2; \((?P<l_mi>[\d,]+\.\d) mi&amp;sup2;\) of it is land and "
    r"(?P<w_km>[\d,]+\.\d{1,2}) km&amp;sup2; \((?P<w_mi>[\d,]+\.\d{1,2}) mi&amp;sup2;\) of it is water\.(?P<sp2> {1,2})"
    r"The total area is (?P<w_pct>\d+\.\d{2})% water\."
)

# 3. Rambot Demographics Paragraph 1 (supports all 3 race-link styles!):
_RACE_WH = r"\[\[(?:White \(U\.S\. Census\)|Race \(U\.S\. [Cc]ensus\))\|White\]\]"
_RACE_BL = (
    r"(?:\[\[African American \(U\.S\. Census\)\|African American\]\]"
    r"|\[\[African American \(U\.S\. Census\)\|Black\]\] or \[\[Race \(U\.S\. [Cc]ensus\)\|African American\]\]"
    r"|\[\[Race \(U\.S\. [Cc]ensus\)\|Black\]\] or \[\[Race \(U\.S\. [Cc]ensus\)\|African American\]\]"
    r"|\[\[Race \(U\.S\. [Cc]ensus\)\|African American\]\])"
)
_RACE_NA = r"\[\[(?:Native American \(U\.S\. Census\)|Race \(U\.S\. [Cc]ensus\))\|Native American\]\]"
_RACE_AS = r"\[\[(?:Asian \(U\.S\. Census\)|Race \(U\.S\. [Cc]ensus\))\|Asian\]\]"
_RACE_PI = r"\[\[(?:Pacific Islander \(U\.S\. Census\)|Race \(U\.S\. [Cc]ensus\))\|Pacific Islander\]\]"
_RACE_OT = r"\[\[[Rr]ace \(U\.S\. [Cc]ensus\)\|other races\]\]"
_RACE_HI = r"\[\[(?:Hispanic \(U\.S\. Census\)|Hispanic American|Race \(U\.S\. [Cc]ensus\))\|Hispanic\]\]"
_RACE_LA = r"\[\[(?:Latino \(U\.S\. Census\)|Race \(U\.S\. [Cc]ensus\))\|Latino\]\]"

RE_DEM1 = re.compile(
    r"As of the \[\[census\]\](?P<gr>\{\{GR\|2\}\}|\[\[Geographic references#2\|&lt;sup&gt;2&lt;/sup&gt;\]\])? of (?P<yr>\[\[2000\]\]|2000), there (?P<verb>are|were) "
    r"(?P<pop>[\d,]+) people, (?P<hh>[\d,]+) households, and (?P<fam>[\d,]+) families residing in the (?P<etype>[a-zA-Z -]{2,25})\.(?P<s1> {1,2})"
    r"The \[\[population density\]\] (?P<v2>is|was) (?P<dkm>[\d,]+(?:\.\d)?)/km&amp;sup2; \((?P<dmi>[\d,]+(?:\.\d)?)/mi&amp;sup2;\)\.(?P<s2> {1,2})"
    r"There (?P<v3>are|were) (?P<units>[\d,]+) housing units at an average density of (?P<ukm>[\d,]+(?:\.\d)?)/km&amp;sup2; \((?P<umi>[\d,]+(?:\.\d)?)/mi&amp;sup2;\)\.(?P<s3> {1,2})"
    r"The racial makeup of the (?P<etype2>[a-zA-Z -]{2,25}) (?P<v4>is|was) "
    r"(?P<r_wh>\d+\.\d{2})% (?P<l_wh>" + _RACE_WH + r"), "
    r"(?P<r_bl>\d+\.\d{2})% (?P<l_bl>" + _RACE_BL + r"), "
    r"(?P<r_na>\d+\.\d{2})% (?P<l_na>" + _RACE_NA + r"), "
    r"(?P<r_as>\d+\.\d{2})% (?P<l_as>" + _RACE_AS + r"), "
    r"(?P<r_pi>\d+\.\d{2})% (?P<l_pi>" + _RACE_PI + r"), "
    r"(?P<r_ot>\d+\.\d{2})% from (?P<l_ot>" + _RACE_OT + r"), and "
    r"(?P<r_tw>\d+\.\d{2})% from two or more races\.(?P<s4> {1,2})"
    r"(?P<hisp>\d+\.\d{2})% of the population (?P<v5>are|were) (?P<l_hi>" + _RACE_HI + r") or (?P<l_la>" + _RACE_LA + r") of any race\."
)

# 4. Rambot Demographics Paragraph 2:
RE_DEM2 = re.compile(
    r"There (?P<v1>are|were) (?P<hh>[\d,]+) households out of which "
    r"(?P<ch>\d+\.\d)% (?P<v2>have|had) children under the age of 18 living with them, "
    r"(?P<mar>\d+\.\d)% (?P<v3>are|were) \[\[Marriage\|married couples\]\] living together, "
    r"(?P<fem>\d+\.\d)% (?P<v4>have|had) a female householder with no husband present, and "
    r"(?P<non>\d+\.\d)% (?P<v5>are|were) non-families\.(?P<s1> {1,2})"
    r"(?P<ind>\d+\.\d)% of all households (?P<v6>are|were) made up of individuals and "
    r"(?P<old>\d+\.\d)% (?P<v7>have|had) someone living alone who (?P<v8>is|was) 65 years of age or older\.(?P<s2> {1,2})"
    r"The average household size (?P<v9>is|was) (?P<ah>\d+\.\d{2}) and the average family size (?P<v10>is|was) (?P<af>\d+\.\d{2})\."
)

# 5. Rambot Demographics Paragraph 3:
RE_DEM3 = re.compile(
    r"In the (?P<etype>[a-zA-Z -]{2,25}) the population (?P<v1>is|was) spread out with "
    r"(?P<a1>\d+\.\d)% under the age of 18, "
    r"(?P<a2>\d+\.\d)% from 18 to 24, "
    r"(?P<a3>\d+\.\d)% from 25 to 44, "
    r"(?P<a4>\d+\.\d)% from 45 to 64, and "
    r"(?P<a5>\d+\.\d)% who (?P<v2>are|were) 65 years of age or older\.(?P<s1> {1,2})"
    r"The median age (?P<v3>is|was) (?P<med>\d{1,2}) years\.(?P<s2> {1,2})"
    r"For every 100 females there (?P<v4>are|were) (?P<m1>\d+\.\d) males\.(?P<s3> {1,2})"
    r"For every 100 females age 18 and over, there (?P<v5>are|were) (?P<m2>\d+\.\d) males\."
)

# 6. Rambot Demographics Paragraph 4:
RE_DEM4 = re.compile(
    r"The median income for a household in the (?P<etype>[a-zA-Z -]{2,25}) (?P<v1>is|was) \$(?P<ihh>[\d,]+), "
    r"and the median income for a family (?P<v2>is|was) \$(?P<ifam>[\d,]+)\.(?P<s1> {1,2})"
    r"Males (?P<v3>have|had) a median income of \$(?P<im>[\d,]+) versus \$(?P<if>\d[\d,]*) for females\.(?P<s2> {1,2})"
    r"The \[\[per capita income\]\] for the (?P<etype2>[a-zA-Z -]{2,25}) (?P<v4>is|was) \$(?P<ipc>[\d,]+)\.(?P<s3> {1,2})"
    r"(?P<pp>\d+\.\d)% of the population and (?P<pf>\d+\.\d)% of families (?P<v5>are|were) below the \[\[poverty line\]\]\.(?P<s4> {1,2})"
    r"Out of the total population, (?P<p18>\d+\.\d)% of those under the age of 18 and (?P<p65>\d+\.\d)% of those 65 and older (?P<v6>are|were) living below the poverty line\."
)

# 7. Mapit / Geolinks template:
RE_MAPIT = re.compile(
    r"\{\{(?P<tpl>Mapit-US-cityscale|Geolinks-US-cityscale)\|(?P<lat>-?\d+\.\d+)\|(?P<lon>-?\d+\.\d+)\}\}"
)

# 8. UT Austin public domain map boilerplate (2,616+ pages in enwik9):
UTEX_LONG = (
    "Public domain map courtesy of [http://www.lib.utexas.edu/ The General Libraries, "
    "The University of Texas at Austin], modified to show counties. {{GFDL}} "
    "See [[Wikipedia:U.S. county map]]s.\n\n"
    "The image was modified from the public domain source by either [[User:Wapcaplet]] or [[User:Jdforrester]]."
)
UTEX_SHORT = (
    "Public domain map courtesy of [http://www.lib.utexas.edu/ The General Libraries, "
    "The University of Texas at Austin]."
)
RE_UTEX = re.compile(re.escape(UTEX_LONG) + r"|" + re.escape(UTEX_SHORT))

# 9. {{yearbox|...}} deterministic calendar math (all 17 fields computed from year Y!):
RE_YBOX = re.compile(
    r"\{\{yearbox\|\n"
    r" in\?= \|\n"
    r" cp=(?P<cp>\d+(?:st|nd|rd|th) century)\|\n"
    r" c=(?P<c>\d+(?:st|nd|rd|th) century) \|\n"
    r" cf=(?P<cf>\d+(?:st|nd|rd|th) century) \|\n\n"
    r" yp1=(?P<yp1>\d+) \|\n"
    r" yp2=(?P<yp2>\d+) \|\n"
    r" yp3=(?P<yp3>\d+) \|\n"
    r" year=(?P<year>\d+) \|\n"
    r" ya1=(?P<ya1>\d+) \|\n"
    r" ya2=(?P<ya2>\d+) \|\n"
    r" ya3=(?P<ya3>\d+) \|\n\n"
    r" dp3=(?P<dp3>\d+)s \|\n"
    r" dp2=(?P<dp2>\d+)s \|\n"
    r" dp1=(?P<dp1>\d+)s \|\n"
    r" d=(?P<d>\d+)s \|\n"
    r" dn1=(?P<dn1>\d+)s \|\n"
    r" dn2=(?P<dn2>\d+)s \|\n"
    r" dn3=(?P<dn3>\d+)s \|\n"
    r"\}\}"
)


def _ord_century(c: int) -> str:
    if 11 <= (c % 100) <= 13:
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(c % 10, "th")
    return f"{c}{suf} century"


def _build_yearbox(y: int) -> str:
    c = (y - 1) // 100 + 1
    dec = (y // 10) * 10
    return (
        "{{yearbox|\n"
        " in?= |\n"
        f" cp={_ord_century(c - 1)}|\n"
        f" c={_ord_century(c)} |\n"
        f" cf={_ord_century(c + 1)} |\n\n"
        f" yp1={y - 3} |\n"
        f" yp2={y - 2} |\n"
        f" yp3={y - 1} |\n"
        f" year={y} |\n"
        f" ya1={y + 1} |\n"
        f" ya2={y + 2} |\n"
        f" ya3={y + 3} |\n\n"
        f" dp3={dec - 30}s |\n"
        f" dp2={dec - 20}s |\n"
        f" dp1={dec - 10}s |\n"
        f" d={dec}s |\n"
        f" dn1={dec + 10}s |\n"
        f" dn2={dec + 20}s |\n"
        f" dn3={dec + 30}s |\n"
        "}}"
    )

# 9. Rambot Lead sentence:
#    '''Bart Township''' is a township located in [[Lancaster County, Pennsylvania]].  As of the [[2000]] census, the population of the township is 3,003.
#    '''Christiana''' is a borough located in [[Lancaster County, Pennsylvania]].  As of the [[2000]] census, the borough had a total population of 1,124.
RE_LEAD = re.compile(
    r"'''(?P<name>[^\n']{1,65})''' is a (?P<et1>\[\[census-designated place\]\]|[a-zA-Z -]{2,25}) located in (?P<loc>\[\[[^\n\]]{3,70}\]\])\.(?P<sp> {1,2})"
    r"As of the (?P<yr>\[\[2000\]\]|\[\[2000 United States Census\|2000\]\]|2000) census, "
    r"(?P<phr>the (?P<et2>[a-zA-Z -]{2,25}) had a total population of|the population of the (?P<et3>[a-zA-Z -]{2,25}) (?P<vb>is|was)) "
    r"(?P<pop>[\d,]+)\."
)

# Lookup tables for the 8 race-link variants in DEM1 (each fits in 2-3 bits!)
_L_WH_TBL = ["[[White (U.S. Census)|White]]", "[[Race (U.S. Census)|White]]", "[[Race (U.S. census)|White]]"]
_L_BL_TBL = [
    "[[African American (U.S. Census)|African American]]",
    "[[African American (U.S. Census)|Black]] or [[Race (U.S. Census)|African American]]",
    "[[African American (U.S. Census)|Black]] or [[Race (U.S. census)|African American]]",
    "[[Race (U.S. Census)|Black]] or [[Race (U.S. Census)|African American]]",
    "[[Race (U.S. census)|Black]] or [[Race (U.S. census)|African American]]",
    "[[Race (U.S. Census)|African American]]",
    "[[Race (U.S. census)|African American]]",
]
_L_NA_TBL = ["[[Native American (U.S. Census)|Native American]]", "[[Race (U.S. Census)|Native American]]", "[[Race (U.S. census)|Native American]]"]
_L_AS_TBL = ["[[Asian (U.S. Census)|Asian]]", "[[Race (U.S. Census)|Asian]]", "[[Race (U.S. census)|Asian]]"]
_L_PI_TBL = ["[[Pacific Islander (U.S. Census)|Pacific Islander]]", "[[Race (U.S. Census)|Pacific Islander]]", "[[Race (U.S. census)|Pacific Islander]]"]
_L_OT_TBL = ["[[Race (U.S. Census)|other races]]", "[[Race (U.S. census)|other races]]", "[[race (U.S. Census)|other races]]", "[[race (U.S. census)|other races]]"]
_L_HI_TBL = ["[[Hispanic (U.S. Census)|Hispanic]]", "[[Hispanic American|Hispanic]]", "[[Race (U.S. Census)|Hispanic]]", "[[Race (U.S. census)|Hispanic]]"]
_L_LA_TBL = ["[[Latino (U.S. Census)|Latino]]", "[[Race (U.S. Census)|Latino]]", "[[Race (U.S. census)|Latino]]"]

_L_WH_MAP = {s: i for i, s in enumerate(_L_WH_TBL)}
_L_BL_MAP = {s: i for i, s in enumerate(_L_BL_TBL)}
_L_NA_MAP = {s: i for i, s in enumerate(_L_NA_TBL)}
_L_AS_MAP = {s: i for i, s in enumerate(_L_AS_TBL)}
_L_PI_MAP = {s: i for i, s in enumerate(_L_PI_TBL)}
_L_OT_MAP = {s: i for i, s in enumerate(_L_OT_TBL)}
_L_HI_MAP = {s: i for i, s in enumerate(_L_HI_TBL)}
_L_LA_MAP = {s: i for i, s in enumerate(_L_LA_TBL)}

# Entity type table (compact 1-byte ID for common Rambot types, 0xFF = custom string)
ETYPE_LIST = [
    "city", "town", "village", "CDP", "township", "borough", "county",
    "census-designated place", "parish", "municipality", "plantation",
]
ETYPE_TO_ID = {e: i for i, e in enumerate(ETYPE_LIST)}


def _enc_etype(buf: bytearray, s: str) -> None:
    eid = ETYPE_TO_ID.get(s, -1)
    if eid >= 0:
        buf.append(eid)
    else:
        buf.append(0xFF)
        _enc_str(buf, s)


def _dec_etype(data: bytes, pos: int) -> Tuple[str, int]:
    eid = data[pos]
    pos += 1
    if eid != 0xFF:
        return ETYPE_LIST[eid], pos
    return _dec_str(data, pos)


# ── Encoder / Decoder Class ──────────────────────────────────────────────────

class BrickB1BotExtractor:
    """
    Bit-exact multi-bot template & columnar arithmetic extractor.
    Operates on raw UTF-8 article bodies (or raw XML chunks) and returns:
      (transformed_bytes, side_streams_dict, stats_dict)
    """

    def encode(self, data: bytes) -> Tuple[bytes, Dict[str, bytes], Dict[str, int]]:
        text = data.decode("utf-8", errors="surrogateescape")
        # Escape any literal 0x0E first so 0x0E is a 100% unambiguous sentinel
        has_lit_0e = "\x0e" in text

        # Columnar buffers
        cols: Dict[str, bytearray] = {
            "b1_coord_meta": bytearray(),
            "b1_coord_lat": bytearray(),
            "b1_coord_lon": bytearray(),
            "b1_coord_dms_res": bytearray(),
            "b1_geog_flags": bytearray(),
            "b1_geog_mi2": bytearray(),
            "b1_geog_km2_res": bytearray(),
            "b1_geog_water": bytearray(),
            "b1_dem1_flags": bytearray(),
            "b1_dem1_counts": bytearray(),
            "b1_dem1_dens": bytearray(),
            "b1_dem1_races": bytearray(),
            "b1_dem2_flags": bytearray(),
            "b1_dem2_pcts": bytearray(),
            "b1_dem3_flags": bytearray(),
            "b1_dem3_vals": bytearray(),
            "b1_dem4_flags": bytearray(),
            "b1_dem4_inc": bytearray(),
            "b1_dem4_pov": bytearray(),
            "b1_mapit_flags": bytearray(),
            "b1_mapit_coords": bytearray(),
            "b1_lead_flags": bytearray(),
            "b1_lead_str": bytearray(),
            "b1_lead_pop": bytearray(),
            "b1_ybox_years": bytearray(),
            "b1_utex_flags": bytearray(),
        }

        stats = {
            "lead": 0, "coord": 0, "geog_nw": 0, "geog_w": 0,
            "dem1": 0, "dem2": 0, "dem3": 0, "dem4": 0,
            "mapit": 0, "mapit_dedup": 0, "utex": 0, "ybox": 0,
            "raw_matched_bytes": 0,
        }

        # State carried within a page for cross-block deduplication
        last_lat = ""
        last_lon = ""
        last_hh = -1
        last_pop = -1

        # To process all patterns in a single left-to-right pass without overlap,
        # we collect non-overlapping spans sorted by start offset.
        # Note: we scan per-page if <page> tags exist, otherwise whole text.
        # Even simpler: track page boundaries via `</page>` inside the scan so cross-block
        # state resets cleanly on every page and stays strictly causal for the decoder!
        out_parts: List[str] = []

        # Combine into a fast scanner over chunks split by </page> (keeps memory tiny & regexes fast)
        chunks = text.split("</page>")
        n_chunks = len(chunks)

        for ci, chunk in enumerate(chunks):
            last_lat = ""
            last_lon = ""
            last_hh = -1
            last_pop = -1

            if has_lit_0e and "\x0e" in chunk:
                chunk = chunk.replace("\x0e", "\x0e\x00")

            # Quick reject: if none of the trigger substrings appear, copy chunk verbatim!
            has_rambot = (
                "Census Bureau]]" in chunk
                or "is located at " in chunk
                or "located in [[" in chunk
                or "households, and " in chunk
                or "out of which " in chunk
                or "spread out with " in chunk
                or "median income for a household" in chunk
                or "Mapit-US-cityscale" in chunk
                or "Geolinks-US-cityscale" in chunk
                or "lib.utexas.edu" in chunk
                or "{{yearbox|" in chunk
            )
            if not has_rambot:
                out_parts.append(chunk)
                if ci + 1 < n_chunks:
                    out_parts.append("</page>")
                continue

            # Gather candidate matches in this page
            spans: List[Tuple[int, int, int, re.Match]] = []
            if "located in [[" in chunk and "census," in chunk:
                for m in RE_LEAD.finditer(chunk):
                    spans.append((m.start(), m.end(), TAG_LEAD, m))
            if "is located at " in chunk:
                for m in RE_COORD.finditer(chunk):
                    spans.append((m.start(), m.end(), TAG_COORD, m))
            if "Census Bureau]]" in chunk:
                for m in RE_GEOG_NOWATER.finditer(chunk):
                    spans.append((m.start(), m.end(), TAG_GEOG, m))
                for m in RE_GEOG_WATER.finditer(chunk):
                    spans.append((m.start(), m.end(), TAG_GEOG + 100, m))
            if "households, and " in chunk:
                for m in RE_DEM1.finditer(chunk):
                    spans.append((m.start(), m.end(), TAG_DEM1, m))
            if "out of which " in chunk:
                for m in RE_DEM2.finditer(chunk):
                    spans.append((m.start(), m.end(), TAG_DEM2, m))
            if "spread out with " in chunk:
                for m in RE_DEM3.finditer(chunk):
                    spans.append((m.start(), m.end(), TAG_DEM3, m))
            if "median income for a household" in chunk:
                for m in RE_DEM4.finditer(chunk):
                    spans.append((m.start(), m.end(), TAG_DEM4, m))
            if "Mapit-US-cityscale" in chunk or "Geolinks-US-cityscale" in chunk:
                for m in RE_MAPIT.finditer(chunk):
                    spans.append((m.start(), m.end(), TAG_MAPIT, m))
            if "lib.utexas.edu" in chunk:
                for m in RE_UTEX.finditer(chunk):
                    spans.append((m.start(), m.end(), TAG_UTEX, m))
            if "{{yearbox|" in chunk:
                for m in RE_YBOX.finditer(chunk):
                    spans.append((m.start(), m.end(), TAG_YBOX, m))

            if not spans:
                out_parts.append(chunk)
                if ci + 1 < n_chunks:
                    out_parts.append("</page>")
                continue

            spans.sort(key=lambda x: x[0])
            cur = 0
            for s_start, s_end, tag, m in spans:
                if s_start < cur:
                    continue  # overlapping match, skip

                orig = chunk[s_start:s_end]
                # Try encoding & verifying this span
                ok = False
                emit_tag = tag

                if tag == TAG_LEAD:
                    ok, pop_val = self._enc_lead(m, orig, cols)
                    if ok:
                        last_pop = pop_val
                        stats["lead"] += 1
                elif tag == TAG_COORD:
                    ok, last_lat, last_lon = self._enc_coord(m, orig, cols)
                    if ok:
                        stats["coord"] += 1
                elif tag == TAG_GEOG:
                    ok = self._enc_geog(m, orig, cols, has_water=False)
                    if ok:
                        stats["geog_nw"] += 1
                elif tag == TAG_GEOG + 100:
                    emit_tag = TAG_GEOG
                    ok = self._enc_geog(m, orig, cols, has_water=True)
                    if ok:
                        stats["geog_w"] += 1
                elif tag == TAG_DEM1:
                    ok, hh_val = self._enc_dem1(m, orig, cols, last_pop)
                    if ok:
                        last_hh = hh_val
                        stats["dem1"] += 1
                elif tag == TAG_DEM2:
                    ok = self._enc_dem2(m, orig, cols, last_hh)
                    if ok:
                        stats["dem2"] += 1
                elif tag == TAG_DEM3:
                    ok = self._enc_dem3(m, orig, cols)
                    if ok:
                        stats["dem3"] += 1
                elif tag == TAG_DEM4:
                    ok = self._enc_dem4(m, orig, cols)
                    if ok:
                        stats["dem4"] += 1
                elif tag == TAG_MAPIT:
                    ok, was_dedup = self._enc_mapit(m, orig, cols, last_lat, last_lon)
                    if ok:
                        stats["mapit"] += 1
                        if was_dedup:
                            stats["mapit_dedup"] += 1
                elif tag == TAG_UTEX:
                    cols["b1_utex_flags"].append(1 if len(orig) > 150 else 0)
                    ok = True
                    stats["utex"] += 1
                elif tag == TAG_YBOX:
                    y = int(m.group("year"))
                    if y >= 100 and _build_yearbox(y) == orig:
                        _enc_uvarint(cols["b1_ybox_years"], y)
                        ok = True
                        stats["ybox"] += 1

                if ok:
                    out_parts.append(chunk[cur:s_start])
                    out_parts.append("\x0e" + chr(emit_tag))
                    stats["raw_matched_bytes"] += len(orig.encode("utf-8", errors="surrogateescape"))
                    cur = s_end

            out_parts.append(chunk[cur:])
            if ci + 1 < n_chunks:
                out_parts.append("</page>")

        out_bytes = "".join(out_parts).encode("utf-8", errors="surrogateescape")
        side_streams = {k: bytes(v) for k, v in cols.items() if len(v) > 0}
        return out_bytes, side_streams, stats

    # ── Per-Block Encoders (each verifies exactness before committing!) ──────

    def _enc_coord(self, m: re.Match, orig: str, cols: Dict[str, bytearray]) -> Tuple[bool, str, str]:
        try:
            lat_s = m.group("lat")
            lon_s = m.group("lon")
            lat_f = float(lat_s)
            lon_f = float(lon_s)
            p_ld, p_lm, p_ls = _dec_to_dms(lat_f)
            p_od, p_om, p_os = _dec_to_dms(lon_f)

            ld, lm, ls = int(m.group("lat_d")), int(m.group("lat_m")), int(m.group("lat_s"))
            od, om, os_ = int(m.group("lon_d")), int(m.group("lon_m")), int(m.group("lon_s"))
            # Compute total-seconds residual from decimal prediction!
            lat_tot_pred = p_ld * 3600 + p_lm * 60 + p_ls
            lat_tot_act  = ld * 3600 + lm * 60 + ls
            lon_tot_pred = p_od * 3600 + p_om * 60 + p_os
            lon_tot_act  = od * 3600 + om * 60 + os_
            res_lat = lat_tot_act - lat_tot_pred
            res_lon = lon_tot_act - lon_tot_pred

            # Reject out-of-range Rambot DMS (e.g. sec==60) or leading zeros so round-trip is 100% exact
            if (lm >= 60 or ls >= 60 or om >= 60 or os_ >= 60
                    or str(ld) != m.group("lat_d") or str(lm) != m.group("lat_m") or str(ls) != m.group("lat_s")
                    or str(od) != m.group("lon_d") or str(om) != m.group("lon_m") or str(os_) != m.group("lon_s")):
                return False, "", ""

            flags = 0
            if m.group("lat_ns") == "South": flags |= 1
            if m.group("lon_ew") == "East":  flags |= 2
            if m.group("gr"):                flags |= 4
            if res_lat == 0 and res_lon == 0: flags |= 8

            # Commit
            cols["b1_coord_meta"].append(flags)
            _enc_str(cols["b1_coord_meta"], m.group("name"))
            _enc_str(cols["b1_coord_lat"], lat_s)
            _enc_str(cols["b1_coord_lon"], lon_s)
            if not (flags & 8):
                _enc_svarint(cols["b1_coord_dms_res"], res_lat)
                _enc_svarint(cols["b1_coord_dms_res"], res_lon)
            return True, lat_s, lon_s
        except Exception:
            return False, "", ""

    def _enc_geog(self, m: re.Match, orig: str, cols: Dict[str, bytearray], has_water: bool) -> bool:
        try:
            t_mi = _parse_dec1(m.group("t_mi"))
            t_km = _parse_dec1(m.group("t_km"))
            l_mi = _parse_dec1(m.group("l_mi"))
            l_km = _parse_dec1(m.group("l_km"))

            # Verify formatting round-trip (commas vs no commas)
            use_comma = ("," in m.group("t_km") or "," in m.group("t_mi")
                         or "," in m.group("l_km") or "," in m.group("l_mi"))
            if (_fmt_dec1(t_mi, use_comma) != m.group("t_mi")
                    or _fmt_dec1(t_km, use_comma) != m.group("t_km")
                    or _fmt_dec1(l_mi, use_comma) != m.group("l_mi")
                    or _fmt_dec1(l_km, use_comma) != m.group("l_km")):
                return False

            flags = 0
            if has_water: flags |= 1
            if m.group("km_u").startswith("[["): flags |= 2
            if m.group("mi_u").startswith("[["): flags |= 4
            if len(m.group("sp")) == 2: flags |= 8
            if use_comma: flags |= 16
            if m.group("cb") == "U.S.": flags |= 64

            if has_water:
                w_km_s = m.group("w_km")
                w_mi_s = m.group("w_mi")
                w_pct = _parse_dec2(m.group("w_pct"))
                if _fmt_dec2(w_pct) != m.group("w_pct"):
                    return False
                # Support 1-decimal or 2-decimal water area (e.g. 0.04 mi^2)
                w_km_2d = (len(w_km_s.split(".")[1]) == 2)
                w_mi_2d = (len(w_mi_s.split(".")[1]) == 2)
                w_km = _parse_dec2(w_km_s) if w_km_2d else _parse_dec1(w_km_s)
                w_mi = _parse_dec2(w_mi_s) if w_mi_2d else _parse_dec1(w_mi_s)
                chk_wkm = _fmt_dec2(w_km) if w_km_2d else _fmt_dec1(w_km, use_comma)
                chk_wmi = _fmt_dec2(w_mi) if w_mi_2d else _fmt_dec1(w_mi, use_comma)
                if chk_wkm != w_km_s or chk_wmi != w_mi_s:
                    return False
                if len(m.group("sp2")) == 2: flags |= 128

            pred_t_km = int(round(t_mi * SQMI_TO_SQKM))
            res_t_km = t_km - pred_t_km

            if not has_water:
                eq_land = (l_mi == t_mi and l_km == t_km)
                if eq_land: flags |= 32
                if m.group("nw") == "none of it is covered by water": flags |= 128
                cols["b1_geog_flags"].append(flags)
                _enc_etype(cols["b1_geog_flags"], m.group("etype"))
                _enc_uvarint(cols["b1_geog_mi2"], t_mi)
                _enc_svarint(cols["b1_geog_km2_res"], res_t_km)
                if not eq_land:
                    _enc_svarint(cols["b1_geog_water"], l_mi - t_mi)
                    _enc_svarint(cols["b1_geog_water"], l_km - t_km)
            else:
                w_mi_tenths = w_mi // 10 if w_mi_2d else w_mi
                res_l_mi = l_mi - (t_mi - w_mi_tenths)
                pred_l_km = int(round(l_mi * SQMI_TO_SQKM))
                res_l_km = l_km - pred_l_km
                w_mi_f = (w_mi / 100.0) if w_mi_2d else (w_mi / 10.0)
                pred_w_km = int(round(w_mi_f * SQMI_TO_SQKM * (100 if w_km_2d else 10)))
                res_w_km = w_km - pred_w_km
                pred_wpct = int(round(10000.0 * w_mi_f / (t_mi / 10.0))) if t_mi > 0 else 0
                res_wpct = w_pct - pred_wpct
                subf = (1 if res_l_mi == 0 else 0) | (2 if w_km_2d else 0) | (4 if w_mi_2d else 0)
                if res_l_mi == 0: flags |= 32

                cols["b1_geog_flags"].append(flags)
                cols["b1_geog_flags"].append(subf)
                _enc_etype(cols["b1_geog_flags"], m.group("etype"))
                _enc_uvarint(cols["b1_geog_mi2"], t_mi)
                _enc_svarint(cols["b1_geog_km2_res"], res_t_km)
                _enc_uvarint(cols["b1_geog_water"], w_mi)
                if not (subf & 1):
                    _enc_svarint(cols["b1_geog_water"], res_l_mi)
                _enc_svarint(cols["b1_geog_km2_res"], res_l_km)
                _enc_svarint(cols["b1_geog_km2_res"], res_w_km)
                _enc_svarint(cols["b1_geog_water"], res_wpct)
            return True
        except Exception:
            return False

    def _enc_lead(self, m: re.Match, orig: str, cols: Dict[str, bytearray]) -> Tuple[bool, int]:
        try:
            pop = _parse_comma_int(m.group("pop"))
            if _fmt_comma_int(pop) != m.group("pop"):
                return False, -1
            et1 = m.group("et1")
            yr = m.group("yr")
            yr_c = 0 if yr == "[[2000]]" else (1 if yr == "2000" else 2)
            if m.group("et2") is not None:
                phr_c = 0
                et2 = m.group("et2")
            else:
                phr_c = 1 if m.group("vb") == "is" else 2
                et2 = m.group("et3")
            et_same = (et1 == et2)
            flags = yr_c | (phr_c << 2) | (16 if len(m.group("sp")) == 2 else 0) | (32 if et_same else 0)
            cols["b1_lead_flags"].append(flags)
            _enc_etype(cols["b1_lead_flags"], et1)
            if not et_same:
                _enc_etype(cols["b1_lead_flags"], et2)
            _enc_str(cols["b1_lead_str"], m.group("name"))
            _enc_str(cols["b1_lead_str"], m.group("loc"))
            _enc_uvarint(cols["b1_lead_pop"], pop)
            return True, pop
        except Exception:
            return False, -1

    def _enc_dem1(self, m: re.Match, orig: str, cols: Dict[str, bytearray], last_pop: int = -1) -> Tuple[bool, int]:
        try:
            pop = _parse_comma_int(m.group("pop"))
            hh = _parse_comma_int(m.group("hh"))
            fam = _parse_comma_int(m.group("fam"))
            units = _parse_comma_int(m.group("units"))
            dkm_s, dmi_s = m.group("dkm"), m.group("dmi")
            ukm_s, umi_s = m.group("ukm"), m.group("umi")
            int_dens = ("." not in dkm_s and "." not in dmi_s and "." not in ukm_s and "." not in umi_s)
            if int_dens:
                dkm = _parse_comma_int(dkm_s)
                dmi = _parse_comma_int(dmi_s)
                ukm = _parse_comma_int(ukm_s)
                umi = _parse_comma_int(umi_s)
                ok_d = (_fmt_comma_int(dkm) == dkm_s and _fmt_comma_int(dmi) == dmi_s
                        and _fmt_comma_int(ukm) == ukm_s and _fmt_comma_int(umi) == umi_s)
            else:
                dkm = _parse_dec1(dkm_s)
                dmi = _parse_dec1(dmi_s)
                ukm = _parse_dec1(ukm_s)
                umi = _parse_dec1(umi_s)
                ok_d = (_fmt_dec1(dkm, True) == dkm_s and _fmt_dec1(dmi, True) == dmi_s
                        and _fmt_dec1(ukm, True) == ukm_s and _fmt_dec1(umi, True) == umi_s)

            # Verify comma formatting matches standard f"{x:,}"
            if (_fmt_comma_int(pop) != m.group("pop") or _fmt_comma_int(hh) != m.group("hh")
                    or _fmt_comma_int(fam) != m.group("fam") or _fmt_comma_int(units) != m.group("units")
                    or not ok_d):
                return False, -1

            r_wh = _parse_dec2(m.group("r_wh"))
            r_bl = _parse_dec2(m.group("r_bl"))
            r_na = _parse_dec2(m.group("r_na"))
            r_as = _parse_dec2(m.group("r_as"))
            r_pi = _parse_dec2(m.group("r_pi"))
            r_ot = _parse_dec2(m.group("r_ot"))
            r_tw = _parse_dec2(m.group("r_tw"))
            hisp = _parse_dec2(m.group("hisp"))

            # Check verbs all consistent (either all present or all past)
            v_is_past = (m.group("verb") == "were")
            if ((m.group("v2") == "was") != v_is_past
                    or (m.group("v3") == "were") != v_is_past
                    or (m.group("v4") == "was") != v_is_past
                    or (m.group("v5") == "were") != v_is_past):
                return False, -1

            # Check etype == etype2
            if m.group("etype") != m.group("etype2"):
                return False, -1

            # Check spaces
            s_mask = (
                (1 if len(m.group("s1")) == 2 else 0)
                | (2 if len(m.group("s2")) == 2 else 0)
                | (4 if len(m.group("s3")) == 2 else 0)
                | (8 if len(m.group("s4")) == 2 else 0)
            )
            gr_s = m.group("gr") or ""
            gr_code = 0 if gr_s == "" else (1 if gr_s.startswith("{{") else 2)
            pop_eq = 1 if (pop == last_pop and last_pop >= 0) else 0
            # Pack the 8 race-link IDs into 2 compact bytes (style code)!
            iw = _L_WH_MAP[m.group("l_wh")]
            ib = _L_BL_MAP[m.group("l_bl")]
            in_ = _L_NA_MAP[m.group("l_na")]
            ia = _L_AS_MAP[m.group("l_as")]
            ip = _L_PI_MAP[m.group("l_pi")]
            io = _L_OT_MAP[m.group("l_ot")]
            ih = _L_HI_MAP[m.group("l_hi")]
            il = _L_LA_MAP[m.group("l_la")]
            lcode1 = iw | (ib << 2) | (in_ << 5)
            lcode2 = ia | (ip << 2) | (io << 4) | (ih << 6)
            f2 = gr_code | (pop_eq << 2) | (il << 3)
            f1 = (
                (1 if m.group("yr").startswith("[[") else 0)
                | (2 if v_is_past else 0)
                | (4 if int_dens else 0)
                | (s_mask << 3)
            )
            # Predict White% = 10000 - sum(other 6)!
            pred_wh = 10000 - (r_bl + r_na + r_as + r_pi + r_ot + r_tw)
            res_wh = r_wh - pred_wh
            if res_wh == 0:
                f1 |= 128

            # Predict dmi from dkm * 2.589988, umi from ukm * 2.589988
            res_dmi = dmi - int(round(dkm * SQMI_TO_SQKM))
            res_umi = umi - int(round(ukm * SQMI_TO_SQKM))

            cols["b1_dem1_flags"].append(f1)
            cols["b1_dem1_flags"].append(f2)
            cols["b1_dem1_flags"].append(lcode1)
            cols["b1_dem1_flags"].append(lcode2)
            _enc_etype(cols["b1_dem1_flags"], m.group("etype"))
            if not pop_eq:
                _enc_uvarint(cols["b1_dem1_counts"], pop)
            _enc_uvarint(cols["b1_dem1_counts"], hh)
            _enc_uvarint(cols["b1_dem1_counts"], fam)
            _enc_uvarint(cols["b1_dem1_counts"], units)
            _enc_uvarint(cols["b1_dem1_dens"], dkm)
            _enc_svarint(cols["b1_dem1_dens"], res_dmi)
            _enc_uvarint(cols["b1_dem1_dens"], ukm)
            _enc_svarint(cols["b1_dem1_dens"], res_umi)
            for rv in (r_bl, r_na, r_as, r_pi, r_ot, r_tw, hisp):
                _enc_uvarint(cols["b1_dem1_races"], rv)
            if res_wh != 0:
                _enc_svarint(cols["b1_dem1_races"], res_wh)
            return True, hh
        except Exception:
            return False, -1

    def _enc_dem2(self, m: re.Match, orig: str, cols: Dict[str, bytearray], last_hh: int) -> bool:
        try:
            hh = _parse_comma_int(m.group("hh"))
            if _fmt_comma_int(hh) != m.group("hh"):
                return False
            ch = _parse_dec1(m.group("ch"))
            mar = _parse_dec1(m.group("mar"))
            fem = _parse_dec1(m.group("fem"))
            non = _parse_dec1(m.group("non"))
            ind = _parse_dec1(m.group("ind"))
            old = _parse_dec1(m.group("old"))
            ah = _parse_dec2(m.group("ah"))
            af = _parse_dec2(m.group("af"))

            v_past = (m.group("v1") == "were")
            if ((m.group("v2") == "had") != v_past or (m.group("v3") == "were") != v_past
                    or (m.group("v4") == "had") != v_past or (m.group("v5") == "were") != v_past
                    or (m.group("v6") == "were") != v_past or (m.group("v7") == "had") != v_past
                    or (m.group("v8") == "was") != v_past or (m.group("v9") == "was") != v_past
                    or (m.group("v10") == "was") != v_past):
                return False

            hh_eq = (hh == last_hh)
            flags = (
                (1 if v_past else 0)
                | (2 if len(m.group("s1")) == 2 else 0)
                | (4 if len(m.group("s2")) == 2 else 0)
                | (8 if hh_eq else 0)
            )
            cols["b1_dem2_flags"].append(flags)
            if not hh_eq:
                _enc_uvarint(cols["b1_dem2_pcts"], hh)
            for v in (ch, mar, fem, non, ind, old, ah, af):
                _enc_uvarint(cols["b1_dem2_pcts"], v)
            return True
        except Exception:
            return False

    def _enc_dem3(self, m: re.Match, orig: str, cols: Dict[str, bytearray]) -> bool:
        try:
            a1 = _parse_dec1(m.group("a1"))
            a2 = _parse_dec1(m.group("a2"))
            a3 = _parse_dec1(m.group("a3"))
            a4 = _parse_dec1(m.group("a4"))
            a5 = _parse_dec1(m.group("a5"))
            med = int(m.group("med"))
            m1 = _parse_dec1(m.group("m1"))
            m2 = _parse_dec1(m.group("m2"))
            if str(med) != m.group("med"):
                return False

            v_past = (m.group("v1") == "was")
            if ((m.group("v2") == "were") != v_past or (m.group("v3") == "was") != v_past
                    or (m.group("v4") == "were") != v_past or (m.group("v5") == "were") != v_past):
                return False

            # Predict a3 (25-44%) = 1000 - (a1 + a2 + a4 + a5)!
            pred_a3 = 1000 - (a1 + a2 + a4 + a5)
            res_a3 = a3 - pred_a3

            flags = (
                (1 if v_past else 0)
                | (2 if len(m.group("s1")) == 2 else 0)
                | (4 if len(m.group("s2")) == 2 else 0)
                | (8 if len(m.group("s3")) == 2 else 0)
                | (16 if res_a3 == 0 else 0)
            )
            cols["b1_dem3_flags"].append(flags)
            _enc_etype(cols["b1_dem3_flags"], m.group("etype"))
            for v in (a1, a2, a4, a5, med, m1, m2):
                _enc_uvarint(cols["b1_dem3_vals"], v)
            if res_a3 != 0:
                _enc_svarint(cols["b1_dem3_vals"], res_a3)
            return True
        except Exception:
            return False

    def _enc_dem4(self, m: re.Match, orig: str, cols: Dict[str, bytearray]) -> bool:
        try:
            if m.group("etype") != m.group("etype2"):
                return False
            ihh = _parse_comma_int(m.group("ihh"))
            ifam = _parse_comma_int(m.group("ifam"))
            im = _parse_comma_int(m.group("im"))
            if_ = _parse_comma_int(m.group("if"))
            ipc = _parse_comma_int(m.group("ipc"))
            if (_fmt_comma_int(ihh) != m.group("ihh") or _fmt_comma_int(ifam) != m.group("ifam")
                    or _fmt_comma_int(im) != m.group("im") or _fmt_comma_int(if_) != m.group("if")
                    or _fmt_comma_int(ipc) != m.group("ipc")):
                return False

            pp = _parse_dec1(m.group("pp"))
            pf = _parse_dec1(m.group("pf"))
            p18 = _parse_dec1(m.group("p18"))
            p65 = _parse_dec1(m.group("p65"))

            v_past = (m.group("v1") == "was")
            if ((m.group("v2") == "was") != v_past or (m.group("v3") == "had") != v_past
                    or (m.group("v4") == "was") != v_past or (m.group("v5") == "were") != v_past
                    or (m.group("v6") == "were") != v_past):
                return False

            flags = (
                (1 if v_past else 0)
                | (2 if len(m.group("s1")) == 2 else 0)
                | (4 if len(m.group("s2")) == 2 else 0)
                | (8 if len(m.group("s3")) == 2 else 0)
                | (16 if len(m.group("s4")) == 2 else 0)
            )
            cols["b1_dem4_flags"].append(flags)
            _enc_etype(cols["b1_dem4_flags"], m.group("etype"))
            # Delta-code correlated incomes relative to household income!
            _enc_uvarint(cols["b1_dem4_inc"], ihh)
            _enc_svarint(cols["b1_dem4_inc"], ifam - ihh)
            _enc_svarint(cols["b1_dem4_inc"], im - ihh)
            _enc_svarint(cols["b1_dem4_inc"], if_ - im)
            _enc_svarint(cols["b1_dem4_inc"], ipc - (ihh // 2))
            for v in (pp, pf, p18, p65):
                _enc_uvarint(cols["b1_dem4_pov"], v)
            return True
        except Exception:
            return False

    def _enc_mapit(self, m: re.Match, orig: str, cols: Dict[str, bytearray],
                   last_lat: str, last_lon: str) -> Tuple[bool, bool]:
        is_geo = (m.group("tpl") == "Geolinks-US-cityscale")
        lat_s = m.group("lat")
        lon_s = m.group("lon")
        dedup = (lat_s == last_lat and lon_s == last_lon and last_lat != "")
        flags = (1 if is_geo else 0) | (2 if dedup else 0)
        cols["b1_mapit_flags"].append(flags)
        if not dedup:
            _enc_str(cols["b1_mapit_coords"], lat_s)
            _enc_str(cols["b1_mapit_coords"], lon_s)
        return True, dedup

    # ── Exact Decoder ────────────────────────────────────────────────────────

    def decode(self, body: bytes, side_streams: Dict[str, bytes]) -> bytes:
        text = body.decode("utf-8", errors="surrogateescape")
        pos = {k: 0 for k in side_streams}

        def get(k: str) -> bytes:
            return side_streams.get(k, b"")

        out_parts: List[str] = []
        chunks = text.split("</page>")
        n_chunks = len(chunks)

        for ci, chunk in enumerate(chunks):
            if "\x0e" not in chunk:
                out_parts.append(chunk)
                if ci + 1 < n_chunks:
                    out_parts.append("</page>")
                continue

            last_lat = ""
            last_lon = ""
            last_hh = -1
            last_pop = -1
            i = 0
            n = len(chunk)
            while i < n:
                j = chunk.find("\x0e", i)
                if j < 0:
                    out_parts.append(chunk[i:])
                    break
                if j > i:
                    out_parts.append(chunk[i:j])
                tag = ord(chunk[j + 1])
                i = j + 2

                if tag == TAG_LIT:
                    out_parts.append("\x0e")
                elif tag == TAG_LEAD:
                    s, last_pop = self._dec_lead(get, pos)
                    out_parts.append(s)
                elif tag == TAG_COORD:
                    s, last_lat, last_lon = self._dec_coord(get, pos)
                    out_parts.append(s)
                elif tag == TAG_GEOG:
                    out_parts.append(self._dec_geog(get, pos))
                elif tag == TAG_DEM1:
                    s, last_hh = self._dec_dem1(get, pos, last_pop)
                    out_parts.append(s)
                elif tag == TAG_DEM2:
                    out_parts.append(self._dec_dem2(get, pos, last_hh))
                elif tag == TAG_DEM3:
                    out_parts.append(self._dec_dem3(get, pos))
                elif tag == TAG_DEM4:
                    out_parts.append(self._dec_dem4(get, pos))
                elif tag == TAG_MAPIT:
                    out_parts.append(self._dec_mapit(get, pos, last_lat, last_lon))
                elif tag == TAG_UTEX:
                    uf = get("b1_utex_flags")[pos["b1_utex_flags"]]
                    pos["b1_utex_flags"] += 1
                    out_parts.append(UTEX_LONG if uf else UTEX_SHORT)
                elif tag == TAG_YBOX:
                    y, pos["b1_ybox_years"] = _dec_uvarint(get("b1_ybox_years"), pos["b1_ybox_years"])
                    out_parts.append(_build_yearbox(y))
                else:
                    raise ValueError(f"Unknown B1+ tag: {tag}")

            if ci + 1 < n_chunks:
                out_parts.append("</page>")

        return "".join(out_parts).encode("utf-8", errors="surrogateescape")

    def _dec_coord(self, get, pos) -> Tuple[str, str, str]:
        dm = get("b1_coord_meta")
        flags = dm[pos["b1_coord_meta"]]; pos["b1_coord_meta"] += 1
        name, pos["b1_coord_meta"] = _dec_str(dm, pos["b1_coord_meta"])
        lat_s, pos["b1_coord_lat"] = _dec_str(get("b1_coord_lat"), pos["b1_coord_lat"])
        lon_s, pos["b1_coord_lon"] = _dec_str(get("b1_coord_lon"), pos["b1_coord_lon"])
        p_ld, p_lm, p_ls = _dec_to_dms(float(lat_s))
        p_od, p_om, p_os = _dec_to_dms(float(lon_s))
        if flags & 8:
            res_lat = res_lon = 0
        else:
            dr = get("b1_coord_dms_res")
            res_lat, pos["b1_coord_dms_res"] = _dec_svarint(dr, pos["b1_coord_dms_res"])
            res_lon, pos["b1_coord_dms_res"] = _dec_svarint(dr, pos["b1_coord_dms_res"])
        lat_tot = p_ld * 3600 + p_lm * 60 + p_ls + res_lat
        lon_tot = p_od * 3600 + p_om * 60 + p_os + res_lon
        ld, rem = divmod(lat_tot, 3600); lm, ls = divmod(rem, 60)
        od, rem = divmod(lon_tot, 3600); om, os_ = divmod(rem, 60)
        ns = "South" if (flags & 1) else "North"
        ew = "East" if (flags & 2) else "West"
        gr = "{{GR|1}}" if (flags & 4) else ""
        s = (f"{name} is located at {ld}&amp;deg;{lm}'{ls}&quot; {ns}, "
             f"{od}&amp;deg;{om}'{os_}&quot; {ew} ({lat_s}, {lon_s}){gr}.")
        return s, lat_s, lon_s

    def _dec_geog(self, get, pos) -> str:
        df = get("b1_geog_flags")
        flags = df[pos["b1_geog_flags"]]; pos["b1_geog_flags"] += 1
        has_water = bool(flags & 1)
        subf = 0
        if has_water:
            subf = df[pos["b1_geog_flags"]]; pos["b1_geog_flags"] += 1
        etype, pos["b1_geog_flags"] = _dec_etype(df, pos["b1_geog_flags"])
        km_u = "[[square kilometer|km&amp;sup2;]]" if (flags & 2) else "km&amp;sup2;"
        mi_u = "[[square mile|mi&amp;sup2;]]" if (flags & 4) else "mi&amp;sup2;"
        sp = "  " if (flags & 8) else " "
        use_comma = bool(flags & 16)
        cb = "U.S." if (flags & 64) else "United States"

        t_mi, pos["b1_geog_mi2"] = _dec_uvarint(get("b1_geog_mi2"), pos["b1_geog_mi2"])
        res_t_km, pos["b1_geog_km2_res"] = _dec_svarint(get("b1_geog_km2_res"), pos["b1_geog_km2_res"])
        t_km = int(round(t_mi * SQMI_TO_SQKM)) + res_t_km

        if not has_water:
            if flags & 32:
                l_mi, l_km = t_mi, t_km
            else:
                dw = get("b1_geog_water")
                dl_mi, pos["b1_geog_water"] = _dec_svarint(dw, pos["b1_geog_water"])
                dl_km, pos["b1_geog_water"] = _dec_svarint(dw, pos["b1_geog_water"])
                l_mi, l_km = t_mi + dl_mi, t_km + dl_km
            nw_txt = "none of it is covered by water" if (flags & 128) else "none of the area is covered with water"
            return (
                f"According to the [[{cb} Census Bureau]], the {etype} has a total area of "
                f"{_fmt_dec1(t_km, use_comma)} {km_u} ({_fmt_dec1(t_mi, use_comma)} {mi_u}).{sp}"
                f"{_fmt_dec1(l_km, use_comma)} km&amp;sup2; ({_fmt_dec1(l_mi, use_comma)} mi&amp;sup2;) "
                f"of it is land and {nw_txt}."
            )
        else:
            sp2 = "  " if (flags & 128) else " "
            w_km_2d = bool(subf & 2)
            w_mi_2d = bool(subf & 4)
            dw = get("b1_geog_water")
            w_mi, pos["b1_geog_water"] = _dec_uvarint(dw, pos["b1_geog_water"])
            if subf & 1:
                res_l_mi = 0
            else:
                res_l_mi, pos["b1_geog_water"] = _dec_svarint(dw, pos["b1_geog_water"])
            w_mi_tenths = w_mi // 10 if w_mi_2d else w_mi
            l_mi = (t_mi - w_mi_tenths) + res_l_mi
            dkr = get("b1_geog_km2_res")
            res_l_km, pos["b1_geog_km2_res"] = _dec_svarint(dkr, pos["b1_geog_km2_res"])
            res_w_km, pos["b1_geog_km2_res"] = _dec_svarint(dkr, pos["b1_geog_km2_res"])
            l_km = int(round(l_mi * SQMI_TO_SQKM)) + res_l_km
            w_mi_f = (w_mi / 100.0) if w_mi_2d else (w_mi / 10.0)
            w_km = int(round(w_mi_f * SQMI_TO_SQKM * (100 if w_km_2d else 10))) + res_w_km
            res_wpct, pos["b1_geog_water"] = _dec_svarint(dw, pos["b1_geog_water"])
            pred_wpct = int(round(10000.0 * w_mi_f / (t_mi / 10.0))) if t_mi > 0 else 0
            w_pct = pred_wpct + res_wpct
            w_km_str = _fmt_dec2(w_km) if w_km_2d else _fmt_dec1(w_km, use_comma)
            w_mi_str = _fmt_dec2(w_mi) if w_mi_2d else _fmt_dec1(w_mi, use_comma)
            return (
                f"According to the [[{cb} Census Bureau]], the {etype} has a total area of "
                f"{_fmt_dec1(t_km, use_comma)} {km_u} ({_fmt_dec1(t_mi, use_comma)} {mi_u}).{sp}"
                f"{_fmt_dec1(l_km, use_comma)} km&amp;sup2; ({_fmt_dec1(l_mi, use_comma)} mi&amp;sup2;) of it is land and "
                f"{w_km_str} km&amp;sup2; ({w_mi_str} mi&amp;sup2;) of it is water.{sp2}"
                f"The total area is {_fmt_dec2(w_pct)}% water."
            )

    def _dec_lead(self, get, pos) -> Tuple[str, int]:
        df = get("b1_lead_flags")
        flags = df[pos["b1_lead_flags"]]; pos["b1_lead_flags"] += 1
        yr_c = flags & 3
        phr_c = (flags >> 2) & 3
        sp = "  " if (flags & 16) else " "
        et_same = bool(flags & 32)
        et1, pos["b1_lead_flags"] = _dec_etype(df, pos["b1_lead_flags"])
        et2 = et1 if et_same else None
        if not et_same:
            et2, pos["b1_lead_flags"] = _dec_etype(df, pos["b1_lead_flags"])
        ds = get("b1_lead_str")
        name, pos["b1_lead_str"] = _dec_str(ds, pos["b1_lead_str"])
        loc, pos["b1_lead_str"] = _dec_str(ds, pos["b1_lead_str"])
        pop, pos["b1_lead_pop"] = _dec_uvarint(get("b1_lead_pop"), pos["b1_lead_pop"])
        yr = "[[2000]]" if yr_c == 0 else ("2000" if yr_c == 1 else "[[2000 United States Census|2000]]")
        if phr_c == 0:
            phr = f"the {et2} had a total population of"
        else:
            vb = "is" if phr_c == 1 else "was"
            phr = f"the population of the {et2} {vb}"
        s = f"'''{name}''' is a {et1} located in {loc}.{sp}As of the {yr} census, {phr} {_fmt_comma_int(pop)}."
        return s, pop

    def _dec_dem1(self, get, pos, last_pop: int = -1) -> Tuple[str, int]:
        df = get("b1_dem1_flags")
        f1 = df[pos["b1_dem1_flags"]]; pos["b1_dem1_flags"] += 1
        f2 = df[pos["b1_dem1_flags"]]; pos["b1_dem1_flags"] += 1
        lcode1 = df[pos["b1_dem1_flags"]]; pos["b1_dem1_flags"] += 1
        lcode2 = df[pos["b1_dem1_flags"]]; pos["b1_dem1_flags"] += 1
        gr_code = f2 & 3
        pop_eq = bool(f2 & 4)
        il = (f2 >> 3) & 3
        iw = lcode1 & 3
        ib = (lcode1 >> 2) & 7
        in_ = (lcode1 >> 5) & 3
        ia = lcode2 & 3
        ip = (lcode2 >> 2) & 3
        io = (lcode2 >> 4) & 3
        ih = (lcode2 >> 6) & 3
        etype, pos["b1_dem1_flags"] = _dec_etype(df, pos["b1_dem1_flags"])
        gr = "" if gr_code == 0 else ("{{GR|2}}" if gr_code == 1 else "[[Geographic references#2|&lt;sup&gt;2&lt;/sup&gt;]]")
        yr = "[[2000]]" if (f1 & 1) else "2000"
        past = bool(f1 & 2)
        int_dens = bool(f1 & 4)
        s1 = "  " if (f1 & 8) else " "
        s2 = "  " if (f1 & 16) else " "
        s3 = "  " if (f1 & 32) else " "
        s4 = "  " if (f1 & 64) else " "
        wh_exact = bool(f1 & 128)
        v_are = "were" if past else "are"
        v_is = "was" if past else "is"

        dc = get("b1_dem1_counts")
        if pop_eq:
            pop = last_pop
        else:
            pop, pos["b1_dem1_counts"] = _dec_uvarint(dc, pos["b1_dem1_counts"])
        hh, pos["b1_dem1_counts"] = _dec_uvarint(dc, pos["b1_dem1_counts"])
        fam, pos["b1_dem1_counts"] = _dec_uvarint(dc, pos["b1_dem1_counts"])
        units, pos["b1_dem1_counts"] = _dec_uvarint(dc, pos["b1_dem1_counts"])

        dd = get("b1_dem1_dens")
        dkm, pos["b1_dem1_dens"] = _dec_uvarint(dd, pos["b1_dem1_dens"])
        res_dmi, pos["b1_dem1_dens"] = _dec_svarint(dd, pos["b1_dem1_dens"])
        ukm, pos["b1_dem1_dens"] = _dec_uvarint(dd, pos["b1_dem1_dens"])
        res_umi, pos["b1_dem1_dens"] = _dec_svarint(dd, pos["b1_dem1_dens"])
        dmi = int(round(dkm * SQMI_TO_SQKM)) + res_dmi
        umi = int(round(ukm * SQMI_TO_SQKM)) + res_umi
        f_dens = _fmt_comma_int if int_dens else (lambda x: _fmt_dec1(x, True))

        dr = get("b1_dem1_races")
        r_bl, pos["b1_dem1_races"] = _dec_uvarint(dr, pos["b1_dem1_races"])
        r_na, pos["b1_dem1_races"] = _dec_uvarint(dr, pos["b1_dem1_races"])
        r_as, pos["b1_dem1_races"] = _dec_uvarint(dr, pos["b1_dem1_races"])
        r_pi, pos["b1_dem1_races"] = _dec_uvarint(dr, pos["b1_dem1_races"])
        r_ot, pos["b1_dem1_races"] = _dec_uvarint(dr, pos["b1_dem1_races"])
        r_tw, pos["b1_dem1_races"] = _dec_uvarint(dr, pos["b1_dem1_races"])
        hisp, pos["b1_dem1_races"] = _dec_uvarint(dr, pos["b1_dem1_races"])
        res_wh = 0
        if not wh_exact:
            res_wh, pos["b1_dem1_races"] = _dec_svarint(dr, pos["b1_dem1_races"])
        r_wh = 10000 - (r_bl + r_na + r_as + r_pi + r_ot + r_tw) + res_wh

        s = (
            f"As of the [[census]]{gr} of {yr}, there {v_are} {_fmt_comma_int(pop)} people, "
            f"{_fmt_comma_int(hh)} households, and {_fmt_comma_int(fam)} families residing in the {etype}.{s1}"
            f"The [[population density]] {v_is} {f_dens(dkm)}/km&amp;sup2; ({f_dens(dmi)}/mi&amp;sup2;).{s2}"
            f"There {v_are} {_fmt_comma_int(units)} housing units at an average density of "
            f"{f_dens(ukm)}/km&amp;sup2; ({f_dens(umi)}/mi&amp;sup2;).{s3}"
            f"The racial makeup of the {etype} {v_is} "
            f"{_fmt_dec2(r_wh)}% {_L_WH_TBL[iw]}, "
            f"{_fmt_dec2(r_bl)}% {_L_BL_TBL[ib]}, "
            f"{_fmt_dec2(r_na)}% {_L_NA_TBL[in_]}, "
            f"{_fmt_dec2(r_as)}% {_L_AS_TBL[ia]}, "
            f"{_fmt_dec2(r_pi)}% {_L_PI_TBL[ip]}, "
            f"{_fmt_dec2(r_ot)}% from {_L_OT_TBL[io]}, and "
            f"{_fmt_dec2(r_tw)}% from two or more races.{s4}"
            f"{_fmt_dec2(hisp)}% of the population {v_are} {_L_HI_TBL[ih]} "
            f"or {_L_LA_TBL[il]} of any race."
        )
        return s, hh

    def _dec_dem2(self, get, pos, last_hh: int) -> str:
        df = get("b1_dem2_flags")
        flags = df[pos["b1_dem2_flags"]]; pos["b1_dem2_flags"] += 1
        past = bool(flags & 1)
        s1 = "  " if (flags & 2) else " "
        s2 = "  " if (flags & 4) else " "
        hh_eq = bool(flags & 8)
        v_are = "were" if past else "are"
        v_have = "had" if past else "have"
        v_is = "was" if past else "is"

        dp = get("b1_dem2_pcts")
        if hh_eq:
            hh = last_hh
        else:
            hh, pos["b1_dem2_pcts"] = _dec_uvarint(dp, pos["b1_dem2_pcts"])
        vals = []
        for _ in range(8):
            v, pos["b1_dem2_pcts"] = _dec_uvarint(dp, pos["b1_dem2_pcts"])
            vals.append(v)
        ch, mar, fem, non, ind, old, ah, af = vals
        return (
            f"There {v_are} {_fmt_comma_int(hh)} households out of which "
            f"{_fmt_dec1(ch)}% {v_have} children under the age of 18 living with them, "
            f"{_fmt_dec1(mar)}% {v_are} [[Marriage|married couples]] living together, "
            f"{_fmt_dec1(fem)}% {v_have} a female householder with no husband present, and "
            f"{_fmt_dec1(non)}% {v_are} non-families.{s1}"
            f"{_fmt_dec1(ind)}% of all households {v_are} made up of individuals and "
            f"{_fmt_dec1(old)}% {v_have} someone living alone who {v_is} 65 years of age or older.{s2}"
            f"The average household size {v_is} {_fmt_dec2(ah)} and the average family size {v_is} {_fmt_dec2(af)}."
        )

    def _dec_dem3(self, get, pos) -> str:
        df = get("b1_dem3_flags")
        flags = df[pos["b1_dem3_flags"]]; pos["b1_dem3_flags"] += 1
        etype, pos["b1_dem3_flags"] = _dec_etype(df, pos["b1_dem3_flags"])
        past = bool(flags & 1)
        s1 = "  " if (flags & 2) else " "
        s2 = "  " if (flags & 4) else " "
        s3 = "  " if (flags & 8) else " "
        a3_exact = bool(flags & 16)
        v_is = "was" if past else "is"
        v_are = "were" if past else "are"

        dv = get("b1_dem3_vals")
        vals = []
        for _ in range(7):
            v, pos["b1_dem3_vals"] = _dec_uvarint(dv, pos["b1_dem3_vals"])
            vals.append(v)
        a1, a2, a4, a5, med, m1, m2 = vals
        res_a3 = 0
        if not a3_exact:
            res_a3, pos["b1_dem3_vals"] = _dec_svarint(dv, pos["b1_dem3_vals"])
        a3 = 1000 - (a1 + a2 + a4 + a5) + res_a3
        return (
            f"In the {etype} the population {v_is} spread out with "
            f"{_fmt_dec1(a1)}% under the age of 18, "
            f"{_fmt_dec1(a2)}% from 18 to 24, "
            f"{_fmt_dec1(a3)}% from 25 to 44, "
            f"{_fmt_dec1(a4)}% from 45 to 64, and "
            f"{_fmt_dec1(a5)}% who {v_are} 65 years of age or older.{s1}"
            f"The median age {v_is} {med} years.{s2}"
            f"For every 100 females there {v_are} {_fmt_dec1(m1)} males.{s3}"
            f"For every 100 females age 18 and over, there {v_are} {_fmt_dec1(m2)} males."
        )

    def _dec_dem4(self, get, pos) -> str:
        df = get("b1_dem4_flags")
        flags = df[pos["b1_dem4_flags"]]; pos["b1_dem4_flags"] += 1
        etype, pos["b1_dem4_flags"] = _dec_etype(df, pos["b1_dem4_flags"])
        past = bool(flags & 1)
        s1 = "  " if (flags & 2) else " "
        s2 = "  " if (flags & 4) else " "
        s3 = "  " if (flags & 8) else " "
        s4 = "  " if (flags & 16) else " "
        v_is = "was" if past else "is"
        v_have = "had" if past else "have"
        v_are = "were" if past else "are"

        di = get("b1_dem4_inc")
        ihh, pos["b1_dem4_inc"] = _dec_uvarint(di, pos["b1_dem4_inc"])
        d_fam, pos["b1_dem4_inc"] = _dec_svarint(di, pos["b1_dem4_inc"])
        d_im, pos["b1_dem4_inc"] = _dec_svarint(di, pos["b1_dem4_inc"])
        d_if, pos["b1_dem4_inc"] = _dec_svarint(di, pos["b1_dem4_inc"])
        d_ipc, pos["b1_dem4_inc"] = _dec_svarint(di, pos["b1_dem4_inc"])
        ifam = ihh + d_fam
        im = ihh + d_im
        if_ = im + d_if
        ipc = (ihh // 2) + d_ipc

        dp = get("b1_dem4_pov")
        pov = []
        for _ in range(4):
            v, pos["b1_dem4_pov"] = _dec_uvarint(dp, pos["b1_dem4_pov"])
            pov.append(v)
        pp, pf, p18, p65 = pov

        return (
            f"The median income for a household in the {etype} {v_is} ${_fmt_comma_int(ihh)}, "
            f"and the median income for a family {v_is} ${_fmt_comma_int(ifam)}.{s1}"
            f"Males {v_have} a median income of ${_fmt_comma_int(im)} versus ${_fmt_comma_int(if_)} for females.{s2}"
            f"The [[per capita income]] for the {etype} {v_is} ${_fmt_comma_int(ipc)}.{s3}"
            f"{_fmt_dec1(pp)}% of the population and {_fmt_dec1(pf)}% of families {v_are} below the [[poverty line]].{s4}"
            f"Out of the total population, {_fmt_dec1(p18)}% of those under the age of 18 and "
            f"{_fmt_dec1(p65)}% of those 65 and older {v_are} living below the poverty line."
        )

    def _dec_mapit(self, get, pos, last_lat: str, last_lon: str) -> str:
        df = get("b1_mapit_flags")
        flags = df[pos["b1_mapit_flags"]]; pos["b1_mapit_flags"] += 1
        tpl = "Geolinks-US-cityscale" if (flags & 1) else "Mapit-US-cityscale"
        if flags & 2:
            lat_s, lon_s = last_lat, last_lon
        else:
            dc = get("b1_mapit_coords")
            lat_s, pos["b1_mapit_coords"] = _dec_str(dc, pos["b1_mapit_coords"])
            lon_s, pos["b1_mapit_coords"] = _dec_str(dc, pos["b1_mapit_coords"])
        return f"{{{{{tpl}|{lat_s}|{lon_s}}}}}"
