# GEDI Canopy HPC Pipeline

[![tests](https://github.com/Pleym/gedi-canopy-hpc-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/Pleym/gedi-canopy-hpc-pipeline/actions/workflows/tests.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-black)](LICENSE)
[![data: GEDI L2A V003](https://img.shields.io/badge/data-GEDI%20L2A%20V003-black)](https://doi.org/10.5067/GEDI/GEDI02_A.003)

Canopy heights over mainland France from NASA's GEDI spaceborne lidar (L2A V003, leaf-on months May–September, 2019–2026). 388 million shots are subset on NASA's servers, filtered to 37.6 million quality footprints on the ROMEO supercomputer, checked against the IGN LiDAR HD airborne survey, and rendered as a 3D point cloud that builds itself beam track by beam track, in the order the International Space Station flew them.

**[Open the 3D viewer →](https://pleym.github.io/gedi-canopy-hpc-pipeline/)**

[![3D viewer of GEDI footprints over France](docs/viewer.jpg)](https://pleym.github.io/gedi-canopy-hpc-pipeline/)

## Results

Every count below is written to the job logs by the pipeline and recomputed by `pipeline/06_export_web.py` into [`site/data/stats.json`](site/data/stats.json).

| Stage | Footprints | Kept |
|---|---:|---:|
| Raw shots in the download box (5.2° W – 9.6° E, 41.3° – 51.1° N), May–September | 387,944,291 | |
| NASA quality flags: `l2a_quality_flag_rel3 = 1`, `degrade_flag = 0` | 139,983,339 | 36.1 % |
| Beam sensitivity ≥ 0.95 | 64,289,490 | 45.9 % |
| RH98 within [0, 60] m | 64,221,582 | 99.9 % |
| Inside France (Natural Earth 1:10M mask, 544,232 km²) | 37,551,567 | 58.5 % |
| Viewer sample: 1 in 50 along each of 13,708 beam tracks | 757,944 | |

Validation against the IGN LiDAR HD canopy height model (tallest value under each 25 m footprint):

| Forest | Terrain | Footprints | r | Bias (GEDI − LiDAR HD) | MAE |
|---|---|---:|---:|---:|---:|
| Fontainebleau | flat; oak and beech | 5,699 | 0.81 | +3.0 m | 4.0 m |
| Landes | flat; maritime pine, clear-cuts | 7,383 | 0.87 | +2.2 m | 3.0 m |

| Mean RH98 per ~300 m pixel (step 4) | GEDI over the LiDAR HD canopy model (step 3) |
|---|---|
| [![Static map](figs/04_carte_finale_apercu.jpg)](figs/04_carte_finale_apercu.jpg) | [![Check figure](figs/03_zoom_fontainebleau.jpg)](figs/03_zoom_fontainebleau.jpg) |

The track-by-track animation (35 s, 1,806 ISS passes, 1920×1080) is [`figs/05_animation.mp4`](figs/05_animation.mp4).

What the data show:

- **Bare ground reads about 3 m, not 0 m**: RH98 cannot go below the length of the laser pulse. It is the narrow peak of the height histogram.
- **Mountain forests read tallest** (Vosges, Jura, northern Alps). Part of this is real (silver fir and spruce reach 30–40 m) and part is slope bias: on a 30° slope the ground already spans ~14 m inside one footprint. The bias is not yet quantified, see Limitations.
- **June loses 2–3× more shots to the quality filter** than other months, with as many raw shots. Likely cause: more daytime passes over France in June (solar background noise). Not yet tested.
- **2023 is empty**: GEDI was in storage on the ISS from March 2023 to April 2024. The data end on 10 June 2026, the last granule published when the pipeline ran.

## Pipeline

```mermaid
flowchart LR
  CMR[(NASA CMR)] --> S1[01 granule inventory]
  HAR[(NASA Harmony)] --> S2[02 subset → monthly Parquet]
  S2 --> S3[03 visual gates]
  IGN[(IGN WMS: BD ORTHO, LiDAR HD)] --> S3
  S3 --> S4[04 static map]
  S3 --> S5[05 animation]
  S3 --> S6[06 web export]
  S6 --> S7[site/build_site.py → index.html]
```

| Step | What it does | Where, runtime | Code |
|---|---|---|---|
| 1 | Granule inventory over France from NASA CMR, volume estimate (7,661 granules, 3,373 leaf-on) | stdlib only, ~1 min | `pipeline/01_list_granules.py` |
| 2 | Server-side subset by NASA Harmony (France box, 8 variables: ~13 MB per granule instead of ~1.5 GB), HDF5 read in node-local `/tmp`, quality filter, one Parquet file per month | 1 Slurm job, 2 cores, 6 h 04 min for 35 months, resumable | `pipeline/02_download_gedi.py`, `slurm/download.sbatch` |
| 3 | Verification gates (below): footprints against borders on raw coordinates, feature-scale zooms over the IGN orthophoto and LiDAR HD canopy model, row accounting, plausibility | ~25 s | `pipeline/03_visual_check.py` |
| 4 | Static map: mean RH98 on a ~300 m grid, France mask rasterised on the same grid | ~20 s | `pipeline/04_static_map.py` |
| 5 | Animation: passes split on time gaps > 5 min, two per frame, MP4 with libx264 | ~2 min 20 s, 4 cores | `pipeline/05_animation.py` |
| 6 | Web export: 1 footprint in 50 per beam track, coordinates on 16 bits (~20 m), RH98 on 8 bits (0.25 m) | ~15 s | `pipeline/06_export_web.py` → `site/data/` |
| 7 | Self-contained viewer (WebGL 2, data embedded, no external request) | any laptop, NumPy + Pillow | `site/build_site.py` → `index.html` |

### Verification gates

Spatial errors rarely raise exceptions, so every result is looked at before it is trusted:

1. **Look before reading metadata.** Footprints and country borders on the same axes, raw longitude/latitude, axes visible (`figs/01_*`, `figs/02_*`). Axes are hidden only on the final exports.
2. **Zoom to feature scale.** GEDI footprints over the IGN orthophoto and LiDAR HD canopy model on two forests (`figs/03_*`); the WMS requests use `CRS:84` so the bounding box is unambiguously longitude, latitude.
3. **Count rows at every filter** (table above), and count NaN and fill values (−9999) before any computation: 0 and 0.
4. **State plausibility before looking**: forest RH98 median 15–25 m, above 50 m suspect. The RH98 histogram shows a separate artefact population between 60 and 110 m, which justifies the 60 m cap.
5. **Check one known quantity**: the rasterised France mask must cover 530,000–570,000 km² (it covers 544,232 km²), or the run stops.
6. **Test the geometry on synthetic data**: every step ships a `selftest()` (pixel orientation, polygon rasterisation with holes, pass detection, quantisation), run by `pytest` in CI.

## Reproduce

### Prerequisites

- A [NASA Earthdata](https://urs.earthdata.nasa.gov) account. Generate a user token, save it as `~/.edl_token` with `chmod 600` (the download refuses a token readable by others), and log in once at [harmony.earthdata.nasa.gov](https://harmony.earthdata.nasa.gov) to authorise the Harmony application. A `~/.netrc` entry for `urs.earthdata.nasa.gov` also works.
- A Slurm cluster whose compute nodes reach the internet (NASA Harmony and IGN Géoplateforme), and about 5 GB of disk.
- Python 3.13.

### Setup

```bash
git clone https://github.com/Pleym/gedi-canopy-hpc-pipeline && cd gedi-canopy-hpc-pipeline
python3 -m venv venv && venv/bin/pip install --no-cache-dir -r requirements.txt
export SBATCH_ACCOUNT=<project> SBATCH_PARTITION=<partition allowing 1-day jobs>
export SBATCH_CONSTRAINT=x64cpu          # ROMEO only: x64 CPU nodes
export GEDI_DATA_DIR=/scratch/$USER/gedi # optional, defaults to data/ in the repository
```

### Run

```bash
sbatch slurm/download.sbatch --month 2021-07 --max-results 1   # smoke test: one granule, ~2 min
bash slurm/run_pipeline.sh                                     # whole chain, ~6.5 h, results in figs/ and site/data/
bash slurm/run_pipeline.sh --from 3                            # after the download: steps 3–7 in ~5 min
sbatch slurm/step.sbatch pipeline/04_static_map.py             # any single step
```

Jobs write to `logs/<step>-<jobid>.out`; the counts in Results are printed there. The download is resumable: re-submit after a timeout and finished months are skipped.

### Rebuild the viewer only (no HPC, no account)

```bash
pip install numpy pillow
python site/build_site.py        # index.html from the versioned site/data/
python -m http.server 8000       # then open http://localhost:8000
```

### Tests

```bash
pytest tests                     # synthetic data only, no download
```

## Storage and quotas

About 45 GB pass through the compute node's local `/tmp`, one granule subset at a time, and 3.6 GB of Parquet stay on disk. Before each month the download reads the GPFS soft quota (`mmlsquota`, as on ROMEO) or, elsewhere, the free disk space, and stops cleanly 1 GB before the limit.

## Limitations

- **Slope**: RH98 is inflated on steep slopes; the validation covers two flat forests only, and no slope filter is applied yet.
- **France mask** from Natural Earth 1:10M: about 1 km of uncertainty along coasts and borders.
- **Mean RH98 per pixel** mixes fields and forests; there is no forest mask yet.
- **Validation** uses the LiDAR HD canopy model served by WMS, resampled to ~7 m by the server, which likely explains part of the +2–3 m bias.
- **Viewer**: 1 footprint in 50 is shown. With *Height contrast* above 1 the vertical scale is deliberately non-linear; the interface says so.

## Roadmap

- Mean RH98 on a 1 km grid in EPSG:3035 (LAEA Europe), exported as GeoTIFF.
- Validation on native 50 cm LiDAR HD tiles over 2–3 massifs, including a mountain one, with the bias plotted against slope.
- Extension to Europe south of 51.6° N, GEDI's orbital limit.

## Repository layout

```
pipeline/    steps 01–06, one script per step, each with a selftest
slurm/       generic step job, download job, chained submission
site/        viewer template and builder, versioned web data (site/data/)
figs/        results of steps 3–5
docs/        project brief (French), viewer screenshot
tests/       pytest suite on synthetic data
index.html   generated viewer, served by GitHub Pages
```

## Data and licence

Code: [MIT](LICENSE). Data keep their own terms, see [DATA_LICENSES.md](DATA_LICENSES.md). GEDI L2A V003: Dubayah, R., Hofton, M., Blair, J., Armston, J., Tang, H., Luthcke, S. (2026), NASA LP DAAC, doi:[10.5067/GEDI/GEDI02_A.003](https://doi.org/10.5067/GEDI/GEDI02_A.003). Contains IGN BD ORTHO® and LiDAR HD data (Licence Ouverte Etalab 2.0) and Natural Earth data (public domain).
