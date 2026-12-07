"""Variáveis geográficas, geológicas e climáticas de cada caverna.

Cada caverna recebe um vetor ambiental ``env`` (dimensão ``ENV_DIM``) que
condiciona o modelo. Ele codifica:

* posição geográfica: sen/cos da latitude e longitude, altitude
* clima: temperatura média anual, precipitação anual, índice de aridez de
  De Martonne ``I = P / (T + 10)``, indicador de congelamento (T < 3 °C),
  grupo principal de Köppen (A, B, C, D, E)
* geologia: grupo litológico (carbonática, evaporito, cristalina, clástica, vulcânica)
* gênese: cárstica, tubo de lava, blocos (boulder), fenda tectônica,
  marinha (abrasão), erosiva/abrigo, antrópica
* máscara ``known`` (1 se o ambiente é conhecido, 0 se desconhecido)

O clima pode ser atualizado a partir da API pública Open-Meteo (reanálise
ERA5, normais 1991–2020) com ``python run.py climate``.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

KOPPEN = ["A", "B", "C", "D", "E"]
LITHO_GROUPS = {
    "carbonate": ["limestone", "marble", "dolomite", "chalk", "calcarenite"],
    "evaporite": ["gypsum", "salt"],
    "crystalline": ["granite", "gneiss", "schist", "quartzite"],
    "clastic": ["sandstone", "conglomerate", "marl", "shale"],
    "volcanic": ["basalt", "tuff", "lava"],
}
LITHO = list(LITHO_GROUPS)
GENESIS = ["karst", "lava_tube", "boulder", "crevice", "sea", "erosion", "anthropogenic"]

ENV_NAMES = (["sin_lat", "cos_lat", "sin_lon", "cos_lon", "elev_km", "temp_10c", "log_precip",
              "aridity", "frost"]
             + [f"koppen_{k}" for k in KOPPEN] + [f"litho_{k}" for k in LITHO]
             + [f"gen_{k}" for k in GENESIS] + ["known"])
ENV_DIM = len(ENV_NAMES)


def litho_group(lithology: str) -> str | None:
    s = (lithology or "").lower()
    for g, names in LITHO_GROUPS.items():
        if s == g or any(n in s for n in names):
            return g
    return None


def _f(x, default=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def encode_env(row: dict | None) -> np.ndarray:
    """Converte uma linha do catálogo (dict) no vetor ambiental normalizado."""
    v = np.zeros(ENV_DIM, dtype=np.float32)
    if not row:
        return v
    lat, lon = _f(row.get("lat")), _f(row.get("lon"))
    elev = _f(row.get("elevation_m"), 0.0)
    t, p = _f(row.get("mean_temp_c")), _f(row.get("annual_precip_mm"))
    known = not (math.isnan(lat) or math.isnan(t) or math.isnan(p))
    if not math.isnan(lat):
        v[0], v[1] = math.sin(math.radians(lat)), math.cos(math.radians(lat))
        v[2], v[3] = math.sin(math.radians(lon)), math.cos(math.radians(lon))
    v[4] = elev / 1000.0
    if not math.isnan(t):
        v[5] = t / 10.0
        v[8] = 1.0 if t < 3.0 else 0.0
    if not math.isnan(p):
        v[6] = math.log1p(max(p, 0)) / 7.0
        if not math.isnan(t):
            v[7] = math.log1p(max(p, 0) / max(t + 10.0, 1.0)) / 4.0
    i = 9
    k = (row.get("koppen") or "").strip()[:1].upper()
    if k in KOPPEN:
        v[i + KOPPEN.index(k)] = 1
    i += len(KOPPEN)
    g = litho_group(row.get("lithology", ""))
    if g:
        v[i + LITHO.index(g)] = 1
    i += len(LITHO)
    gen = (row.get("genesis") or "").strip().lower()
    if gen in GENESIS:
        v[i + GENESIS.index(gen)] = 1
    v[-1] = 1.0 if known else 0.0
    return v


# --------------------------------------------------------------------------- catálogo

CATALOG_FIELDS = ["id", "name", "location", "country", "length_m", "url", "url_alt", "source", "lat", "lon",
                  "elevation_m", "mean_temp_c", "annual_precip_mm", "koppen", "lithology", "genesis",
                  "split", "env_source", "notes"]


def read_catalog(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def write_catalog(path: str | Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CATALOG_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CATALOG_FIELDS})


# --------------------------------------------------------------------------- clima (Open-Meteo)

def koppen_main_group(monthly_t: np.ndarray, monthly_p: np.ndarray, lat: float) -> str:
    """Grupo principal de Köppen–Geiger (Peel et al., 2007) a partir de 12 médias mensais."""
    mat, map_ = float(np.mean(monthly_t)), float(np.sum(monthly_p))
    summer = [3, 4, 5, 6, 7, 8] if lat >= 0 else [9, 10, 11, 0, 1, 2]
    ps = float(np.sum(monthly_p[summer]))
    if ps >= 0.7 * map_:
        pth = 2 * mat + 28
    elif map_ - ps >= 0.7 * map_:
        pth = 2 * mat
    else:
        pth = 2 * mat + 14
    if np.max(monthly_t) < 10:
        return "E"
    if map_ < 10 * pth:
        return "B"
    if np.min(monthly_t) >= 18:
        return "A"
    return "C" if np.min(monthly_t) > 0 else "D"


def fetch_climate(lat: float, lon: float, start: str = "1991-01-01", end: str = "2020-12-31",
                  timeout: float = 60) -> dict:
    """Normais climatológicas via Open-Meteo (ERA5). Requer internet; sem chave de API."""
    import requests

    headers = {"User-Agent": "cavegraph-research/1.0"}
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", params={
        "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
        "daily": "temperature_2m_mean,precipitation_sum", "timezone": "UTC"}, timeout=timeout, headers=headers)
    r.raise_for_status()
    d = r.json()
    days = np.array(d["daily"]["time"], dtype="datetime64[D]")
    t = np.array(d["daily"]["temperature_2m_mean"], dtype=float)
    p = np.array(d["daily"]["precipitation_sum"], dtype=float)
    months = days.astype("datetime64[M]").astype(int) % 12
    years = (days.astype("datetime64[Y]").astype(int)).astype(int)
    n_years = len(np.unique(years))
    mt = np.array([np.nanmean(t[months == m]) for m in range(12)])
    mp = np.array([np.nansum(p[months == m]) / n_years for m in range(12)])
    elev = d.get("elevation")
    return {"mean_temp_c": round(float(np.nanmean(t)), 2), "annual_precip_mm": round(float(mp.sum()), 1),
            "koppen": koppen_main_group(mt, mp, lat), "elevation_m": elev,
            "monthly_temp_c": mt.round(2).tolist(), "monthly_precip_mm": mp.round(1).tolist()}
