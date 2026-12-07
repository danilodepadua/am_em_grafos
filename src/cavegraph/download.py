"""Download dos modelos 3D de cavernas.

Fontes:

* planetcaver.net (https://planetcaver.net/modellist.html): STL em arkko.com
  (Jari Arkko e colaboradores); URLs em ``data/catalog/caves.csv``.
  ``refresh_catalog_from_planetcaver`` acrescenta cavernas novas, com
  ambiente desconhecido.
* Sketchfab (coleção "caves" de apo11o): requer ``SKETCHFAB_API_TOKEN`` e
  download liberado pelo autor. Modelos em glTF/GLB.
"""
from __future__ import annotations

import html
import io
import os
import re
import urllib.parse
import zipfile
from pathlib import Path

import requests

from .environment import read_catalog, write_catalog

UA = {"User-Agent": "cavegraph-research/1.0"}
PLANETCAVER_LIST = "https://planetcaver.net/modellist.html"
SKETCHFAB_COLLECTION = "07ee4f88db6a433b95f505477bbc9c23"


def _filename(url: str) -> str:
    return Path(urllib.parse.urlparse(url).path).name


def download_file(url: str, dest: Path, max_mb: float, timeout: float = 120) -> str:
    """Baixa ``url`` para ``dest``. Retorna 'ok', 'cached', 'too_big' ou 'error:<msg>'."""
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    try:
        h = requests.head(url, headers=UA, timeout=timeout, allow_redirects=True)
        size = int(h.headers.get("content-length", 0) or 0)
        if size and size > max_mb * 1e6:
            return f"too_big ({size / 1e6:.0f} MB)"
        r = requests.get(url, headers=UA, timeout=timeout, stream=True)
        r.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        got = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                got += len(chunk)
                if got > max_mb * 1e6:
                    f.close()
                    tmp.unlink(missing_ok=True)
                    return "too_big"
                f.write(chunk)
        tmp.replace(dest)
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


def download_catalog(catalog: Path, raw_dir: Path, max_mb: float, timeout: float = 120,
                     ids: list[str] | None = None) -> list[tuple[str, str]]:
    out = []
    for row in read_catalog(catalog):
        if ids and row["id"] not in ids:
            continue
        urls = [u for u in (row.get("url", ""), row.get("url_alt", "")) if u and u.startswith("http")]
        if not urls or local_mesh_path(row, raw_dir) is not None:
            if urls:
                out.append((row["id"], "cached"))
                print(f"  {row['id']:<32} cached")
            continue
        status = "sem URL"
        for url in urls:  # tenta a URL principal e depois a alternativa (ex.: GLB quando o STL dá 404)
            ext = Path(_filename(url)).suffix.lower()
            dest = raw_dir / row.get("source", "misc") / f"{row['id']}{ext}"
            status = download_file(url, dest, max_mb, timeout)
            if status in ("ok", "cached"):
                break
        out.append((row["id"], status))
        print(f"  {row['id']:<32} {status}")
    return out


def local_mesh_path(row: dict, raw_dir: Path) -> Path | None:
    """Arquivo local de uma linha do catálogo (baixado ou fornecido manualmente)."""
    base = raw_dir / row.get("source", "misc")
    for ext in (".stl", ".ply", ".obj", ".glb", ".zip"):
        p = base / f"{row['id']}{ext}"
        if p.exists():
            return p
    return None


def refresh_catalog_from_planetcaver(catalog: Path, timeout: float = 60) -> int:
    """Acrescenta ao catálogo cavernas da planetcaver que ainda não estão nele."""
    text = requests.get(PLANETCAVER_LIST, headers=UA, timeout=timeout).text
    rows = read_catalog(catalog)
    known = {r["url"] for r in rows}
    ids = {r["id"] for r in rows}
    added = 0
    for tr in re.findall(r"<tr>(.*?)</tr>", text, re.S):
        stl = re.findall(r'href="(https://www\.arkko\.com[^"]+-3D[^"]*\.st[lL])"', tr)
        if not stl or stl[0] in known:
            continue
        p = re.search(r'luolakartat\.html\?p=([^"]+)"', tr)
        label = urllib.parse.unquote(html.unescape(p.group(1))) if p else _filename(stl[0])
        nums = re.findall(r'<td align="right">([\d.]+)</td>', tr)
        name, _, loc = label.partition(",")
        cid = re.sub(r"[^a-z0-9]+", "-", _filename(stl[0]).lower().replace("-3d-stl.stl", "")).strip("-")
        if cid in ids:
            continue
        rows.append({"id": cid, "name": name.strip(), "location": loc.strip(), "length_m": nums[0] if nums else "",
                     "url": stl[0], "source": "planetcaver", "split": "train", "env_source": "desconhecido",
                     "notes": "adicionado automaticamente; preencher lat/lon/litologia/gênese"})
        ids.add(cid)
        added += 1
    write_catalog(catalog, rows)
    return added


# --------------------------------------------------------------------------- Sketchfab

def download_sketchfab_collection(raw_dir: Path, catalog: Path, collection: str = SKETCHFAB_COLLECTION,
                                  token: str | None = None, timeout: float = 120) -> list[tuple[str, str]]:
    token = token or os.environ.get("SKETCHFAB_API_TOKEN")
    if not token:
        raise RuntimeError("Defina SKETCHFAB_API_TOKEN (https://sketchfab.com/settings/password -> API token)")
    hdr = {"Authorization": f"Token {token}", **UA}
    url = f"https://api.sketchfab.com/v3/collections/{collection}/models"
    models = []
    while url:
        r = requests.get(url, headers=hdr, timeout=timeout)
        r.raise_for_status()
        js = r.json()
        models += js.get("results", [])
        url = js.get("next")
    rows = read_catalog(catalog)
    ids = {r["id"] for r in rows}
    out = []
    for m in models:
        uid, name = m["uid"], m.get("name", m["uid"])
        cid = "sf-" + re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40]
        dest = raw_dir / "sketchfab" / f"{cid}.glb"
        if not m.get("isDownloadable"):
            out.append((cid, "não liberado para download"))
            continue
        if not dest.exists():
            r = requests.get(f"https://api.sketchfab.com/v3/models/{uid}/download", headers=hdr, timeout=timeout)
            if r.status_code != 200:
                out.append((cid, f"erro {r.status_code}"))
                continue
            links = r.json()
            if "glb" in links:
                data = requests.get(links["glb"]["url"], timeout=timeout).content
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            elif "gltf" in links:  # zip com .gltf + .bin: guardamos o zip
                data = requests.get(links["gltf"]["url"], timeout=timeout).content
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    if not any(n.lower().endswith(".glb") for n in z.namelist()):
                        out.append((cid, "apenas .gltf (não-binário) — converta para GLB/STL manualmente"))
                        continue
                dest = dest.with_suffix(".zip")
                dest.write_bytes(data)
        if cid not in ids:
            rows.append({"id": cid, "name": name, "url": f"https://sketchfab.com/3d-models/{uid}",
                         "source": "sketchfab", "split": "train", "env_source": "desconhecido",
                         "notes": "Sketchfab; preencher localização/ambiente se conhecido"})
            ids.add(cid)
        out.append((cid, "ok"))
    write_catalog(catalog, rows)
    return out
