"""Bomb 2: FULL 1,000,000,000-byte (1 GB) `enwik9` Bot-Template & Hidden-Skeleton Audit on Kaggle CPU (Free, ~60s!).

Downloads `enwik9.zip` directly on Kaggle Linux (0 GPU quota, 0s queue), scans ALL
~243,000 Wikipedia articles in 1 GB `enwik9`, and discovers every massive
machine-generated / templated article family beyond `cmix-neif 2.0`'s US Census 2000 transform!
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

REPO_ROOT = Path(__file__).resolve().parent.parent


def _enum_name(v) -> str:
    name = getattr(v, "name", None) or str(v)
    return name.split(".")[-1].lower()


_REMOTE_SCRIPT = r'''import collections, lzma, os, re, time, urllib.request, zipfile
from pathlib import Path

t0 = time.time()
work = Path("/tmp/enwik9_audit")
work.mkdir(parents=True, exist_ok=True)
zpath = work / "enwik9.zip"
print("Downloading enwik9.zip (322 MB)...", flush=True)
urllib.request.urlretrieve("https://mattmahoney.net/dc/enwik9.zip", zpath)
print(f"Downloaded in {time.time()-t0:.1f}s. Extracting...", flush=True)
with zipfile.ZipFile(zpath, "r") as zf:
    zf.extractall(work)
zpath.unlink()
raw = (work / "enwik9").read_bytes()
print(f"Loaded enwik9: {len(raw):,} bytes in {time.time()-t0:.1f}s\n", flush=True)

_PAGE_RE = re.compile(rb"<page>(.*?)</page>", re.DOTALL)
_TITLE_RE = re.compile(rb"<title>(.*?)</title>", re.DOTALL)
_TEXT_RE = re.compile(rb"<text[^>]*>(.*?)</text>", re.DOTALL)
_TPL_RE = re.compile(rb"\{\{\s*([A-Za-z0-9 _\-/]{2,40})")
_YEAR_TITLE_RE = re.compile(rb"^(?:\d{1,4}(?: BC)?|\d{3}0s|January|February|March|April|May|June|July|August|September|October|November|December) ?\d{0,2}$")
_SKELETON_NUM_RE = re.compile(rb"\d+(?:[.,]\d+)*")
_SKELETON_LINK_RE = re.compile(rb"\[\[[^\]]{1,60}\]\]")

family_bytes = collections.defaultdict(int)
family_count = collections.defaultdict(int)
family_blobs = collections.defaultdict(bytearray)
tpl_counts = collections.Counter()
skeleton_counts = collections.Counter()
skeleton_bytes = collections.Counter()

t1 = time.time()
n_pages = 0
total_text = 0
for m in _PAGE_RE.finditer(raw):
    n_pages += 1
    page = m.group(1)
    tm = _TITLE_RE.search(page)
    xm = _TEXT_RE.search(page)
    if not tm or not xm:
        continue
    title = tm.group(1)
    text = xm.group(1)
    tlen = len(text)
    total_text += tlen

    tags = []
    if text[:12].upper().startswith(b"#REDIRECT"):
        tags.append("redirect")
    else:
        if b"United States Census Bureau" in text or b"As of the [[census]] of [[2000]]" in text or b"As of the census of 2000" in text:
            tags.append("us_census_2000_(IN_NEIF2)")
        if b"is a [[commune in France|commune]]" in text or b"commune in the [[" in text or b"commune in the " in text:
            tags.append("french_communes")
        if b"''[[comune]]''" in text or b"comune in the" in text or b"Province of " in text and b"Italy" in text:
            tags.append("italian_comuni")
        if b"[[Gmina" in text or b"gmina in " in text or b"voivodeship" in text.lower():
            tags.append("polish_gminas")
        if b"municipality in " in text or b"Gemeinde" in text or b"Landkreis" in text:
            tags.append("german_other_municipalities")
        if b"Township, " in title or b"County, " in title:
            tags.append("us_townships_counties_title")
        if _YEAR_TITLE_RE.match(title) or b"==Events==" in text or b"== Events ==" in text or b"==Births==" in text:
            tags.append("year_date_calendar_lists")
        if b"Taxobox" in text or b"taxobox" in text:
            tags.append("biology_taxobox")
        if b"{{Infobox" in text or b"{{infobox" in text:
            tags.append("infobox_articles")
        if b"{|" in text and text.count(b"\n|-") >= 5:
            tags.append("heavy_wikitable_5plus_rows")
        if b"{{s-start}}" in text or b"{{start box}}" in text:
            tags.append("succession_boxes")
        if b"{{disambig" in text.lower() or b"may refer to:" in text:
            tags.append("disambiguation")
        if b"minor planet" in text.lower() or (b"asteroid" in text.lower() and b"Orbital" in text):
            tags.append("astronomy_asteroids")
        if b"Infobox Album" in text or b"==Track listing==" in text or b"== Track listing ==" in text:
            tags.append("music_albums")
        if b"Infobox Film" in text or b"==Filmography==" in text or b"== Filmography ==" in text:
            tags.append("film_filmography")
        if b"is a [[census-designated place]]" in text or b"unincorporated community" in text:
            tags.append("us_cdp_unincorporated")
        if title.startswith(b"List of "):
            tags.append("list_of_articles")
        if text.count(b"\n* ") + text.count(b"\n*[[") >= 25:
            tags.append("heavy_bullet_lists_25plus")

    for tag in tags:
        family_count[tag] += 1
        family_bytes[tag] += tlen
        if len(family_blobs[tag]) < 4_000_000:
            family_blobs[tag].extend(text)
            family_blobs[tag].append(10)

    for tm2 in _TPL_RE.finditer(text):
        tpl_counts[tm2.group(1).strip()] += 1

    if not text[:12].upper().startswith(b"#REDIRECT") and tlen >= 120:
        head = text[:220].replace(b"\n", b" ")
        skel = _SKELETON_LINK_RE.sub(b"[[L]]", head)
        skel = _SKELETON_NUM_RE.sub(b"#", skel)
        idx = skel.find(b"\x27\x27\x27 ")
        if idx != -1 and idx < 60:
            skel = skel[idx + 4 : idx + 84]
        else:
            skel = skel[:80]
        skeleton_counts[skel] += 1
        skeleton_bytes[skel] += tlen

lines = []
lines.append(f"=== FULL 1 GB enwik9 BOT-TEMPLATE AUDIT ({n_pages:,} pages, {total_text/1e6:.1f} MB text in {time.time()-t1:.1f}s) ===\n")
lines.append(f"{'Family':<34} {'Pages':>8} {'Raw MB':>8} {'% Text':>7} {'LZMA bpb':>9} {'Est LZMA MB':>11}")
lines.append("-" * 82)
for tag, rb in sorted(family_bytes.items(), key=lambda x: -x[1]):
    blob = bytes(family_blobs[tag])
    c_sz = len(lzma.compress(blob, preset=6)) if blob else 0
    bpb = (c_sz * 8.0 / len(blob)) if blob else 0.0
    est_mb = rb * bpb / 8.0 / 1e6
    lines.append(f"{tag:<34} {family_count[tag]:>8,} {rb/1e6:>8.2f} {rb/total_text*100:>6.1f}% {bpb:>9.3f} {est_mb:>9.2f} MB")

lines.append("\nTOP 25 MEDIAWIKI TEMPLATES in 1 GB enwik9:")
for tpl, cnt in tpl_counts.most_common(25):
    lines.append(f"  {cnt:>8,}x  {{{{{tpl.decode('utf-8', errors='replace')}}}}}")

lines.append("\nTOP 30 AUTO-DISCOVERED HIDDEN BOT SKELETONS in 1 GB enwik9 (sorted by Raw MB!):")
for skel, rb in skeleton_bytes.most_common(30):
    cnt = skeleton_counts[skel]
    if cnt < 20:
        continue
    s_txt = skel.decode("utf-8", errors="replace").replace("\r", "")
    lines.append(f"  {cnt:>6,} pages | {rb/1e6:>7.2f} MB raw | {s_txt}")

report = "\n".join(lines)
print(report, flush=True)
Path("/kaggle/working/enwik9_bot_audit.txt").write_text(report, encoding="utf-8")
'''


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    username = api.get_config_value("username")
    slug = "hutter-sub100-enwik9-bot-audit"
    kernel_ref = f"{username}/{slug}"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "run.py").write_text(_REMOTE_SCRIPT, encoding="utf-8")
        meta = {
            "id": kernel_ref,
            "title": "hutter-sub100 enwik9 bot audit",
            "code_file": "run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (tmp / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Pushing 60s 1GB enwik9 bot-audit kernel '{kernel_ref}'...", flush=True)
        resp = api.kernels_push(str(tmp))
        print(f"Pushed! URL: {resp.url} (v{resp.versionNumber})", flush=True)

    t0 = time.time()
    while True:
        time.sleep(10)
        st = api.kernels_status(kernel_ref)
        status_str = _enum_name(st.status)
        print(f"  [{int(time.time()-t0):4d}s] status={status_str}", flush=True)
        if status_str == "complete":
            break
        if status_str in ("error", "cancel_acknowledged"):
            out_dir = REPO_ROOT / "runs" / "kaggle" / slug
            out_dir.mkdir(parents=True, exist_ok=True)
            api.kernels_output(kernel_ref, path=str(out_dir))
            raise RuntimeError(f"Kernel ended with {status_str}")

    out_dir = REPO_ROOT / "runs" / "kaggle" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    api.kernels_output(kernel_ref, path=str(out_dir))
    res_path = out_dir / "enwik9_bot_audit.txt"
    if res_path.exists():
        print("\n" + res_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
