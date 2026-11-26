"""Étape 1 : liste les granules GEDI L2A qui survolent la France et estime le volume.

Stdlib uniquement (tourne même avec le Python 3.9 système d'un nœud de login). Interroge l'API CMR
de la NASA : la recherche ne demande pas de compte Earthdata (le téléchargement, si).
  python pipeline/01_list_granules.py      → data/granules_france.csv
"""
from __future__ import annotations

import csv
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CMR = "https://cmr.earthdata.nasa.gov/search"
SHORT_NAME = "GEDI02_A"
PREFERRED_VERSIONS = ("003", "002")
# France métropolitaine + Corse, EPSG:4326 (lon_min, lat_min, lon_max, lat_max)
FRANCE_BBOX = (-5.2, 41.3, 9.6, 51.1)
START = "2019-04-01T00:00:00Z"
LEAF_ON_MONTHS = range(5, 10)  # mai–septembre
PAGE_SIZE = 2000
TIMEOUT_S = 60
ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = Path(os.environ.get("GEDI_DATA_DIR", ROOT / "data")) / "granules_france.csv"


def get_json(path: str, params: dict, search_after: str | None = None) -> tuple[dict, str | None]:
    url = f"{CMR}/{path}?{urllib.parse.urlencode(params, doseq=True)}"
    headers = {"User-Agent": "gedi-europe-script"}
    if search_after:
        headers["CMR-Search-After"] = search_after
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=TIMEOUT_S) as resp:
            return json.load(resp), resp.headers.get("CMR-Search-After")
    except urllib.error.HTTPError as e:
        sys.exit(f"CMR a répondu {e.code} pour {url} : {e.read()[:300]!r}")
    except urllib.error.URLError as e:
        sys.exit(f"CMR injoignable ({e.reason}) pour {url}")


def pick_collection() -> dict:
    data, _ = get_json("collections.json", {"short_name": SHORT_NAME})
    # ponytail: LPCLOUD trié en dernier pour gagner si une version existe chez deux fournisseurs
    entries = sorted(data["feed"]["entry"], key=lambda c: c.get("data_center") == "LPCLOUD")
    by_version = {c["version_id"]: c for c in entries}
    for version in PREFERRED_VERSIONS:
        if version in by_version:
            return by_version[version]
    sys.exit(f"Aucune version {PREFERRED_VERSIONS} de {SHORT_NAME} (trouvé : {sorted(by_version)})")


def service_names(concept_id: str) -> list[str]:
    data, _ = get_json("collections.umm_json", {"concept_id": concept_id})
    ids = data["items"][0]["meta"].get("associations", {}).get("services", [])
    if not ids:
        return []
    svc, _ = get_json("services.umm_json", {"concept_id": ids})
    return [f"{s['umm'].get('Name')} ({s['umm'].get('Type')})" for s in svc["items"]]


def list_granules(concept_id: str) -> list[dict]:
    params = {
        "collection_concept_id": concept_id,
        "bounding_box": ",".join(map(str, FRANCE_BBOX)),
        "temporal": f"{START},",
        "page_size": PAGE_SIZE,
    }
    granules, search_after = [], None
    while True:
        data, search_after = get_json("granules.json", params, search_after)
        page = data["feed"]["entry"]
        granules = granules + page
        if len(page) < PAGE_SIZE or not search_after:
            return granules


def data_url(granule: dict) -> str:
    return next((link["href"] for link in granule.get("links", [])
                 if link["href"].startswith("https") and link["href"].endswith(".h5")), "")


def is_leaf_on(time_start: str) -> bool:
    return int(time_start[5:7]) in LEAF_ON_MONTHS


def count_and_gb(rows: list[dict]) -> tuple[int, float]:
    return len(rows), sum(r["size_mb"] for r in rows) / 1024


def main() -> None:
    assert is_leaf_on("2021-07-14T03:12:00.000Z") and not is_leaf_on("2021-01-03T03:12:00.000Z")

    coll = pick_collection()
    print(f"Collection : {SHORT_NAME} v{coll['version_id']} ({coll['id']}, {coll.get('data_center')})")
    print("Services de sous-échantillonnage associés :", service_names(coll["id"]) or "aucun")

    rows = [{"granule": g["title"], "time_start": g["time_start"],
             "size_mb": float(g.get("granule_size") or 0), "url": data_url(g)}
            for g in list_granules(coll["id"])]
    missing_size = sum(1 for r in rows if r["size_mb"] == 0)
    missing_url = sum(1 for r in rows if not r["url"])
    if missing_size or missing_url:
        print(f"ATTENTION : {missing_size} granules sans taille, {missing_url} sans lien .h5")

    print(f"\n{'année':>5} | {'granules':>8} {'Go':>8} | {'mai–sept':>8} {'Go':>8}")
    for year in sorted({r["time_start"][:4] for r in rows}):
        yr = [r for r in rows if r["time_start"].startswith(year)]
        n, gb = count_and_gb(yr)
        nl, gbl = count_and_gb([r for r in yr if is_leaf_on(r["time_start"])])
        print(f"{year:>5} | {n:8d} {gb:8.0f} | {nl:8d} {gbl:8.0f}")
    n, gb = count_and_gb(rows)
    nl, gbl = count_and_gb([r for r in rows if is_leaf_on(r["time_start"])])
    print(f"{'total':>5} | {n:8d} {gb:8.0f} | {nl:8d} {gbl:8.0f}")
    print("\nNB : tailles de granules entiers (un quart d'orbite chacun) ; "
          "la part au-dessus de la France n'en est qu'une petite fraction.")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["granule", "time_start", "size_mb", "url"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Liste écrite dans {OUT_CSV} ({len(rows)} lignes)")


if __name__ == "__main__":
    main()
