# Divar Housing Price Prediction

Spatiotemporal valuation of Iranian residential real-estate listings (`1,000,000` raw ads → `434,208` cleaned deduplicated sales) across a **~2-year inflationary distribution shift** (`2024` training ads → `late 2026` test listings), built with a single **PyTorch Wide-and-Deep Residual MLP**, **km-scaled multi-scale spatial `k`-NN**, and **hedonic inflation calibration**.

> **Design constraints:** Built under strict single-model rules — **one** fully-connected neural network with **no normalization layers** (`BatchNorm`/`LayerNorm`), **no Conv/RNN/Attention**, **no tree ensembles**, and **no pretrained embeddings**. Fully deterministic (`SEED = 42`).

---

## Problem & Key Challenges

1. **Severe Temporal & Inflation Shift (~2 Years)**: Training data (`divarofficial/real_estate_ads`, primarily `2024-05` to `2024-12`) precedes the `20,000`-listing test set (`2026-09` to `2026-11`) by ~24 months of housing inflation and market-mix shift (`apartment-sell`: `54.3% → 42.0%`, `house-villa-sell`: `21.8% → 32.0%`, `plot-old`: `23.9% → 26.0%`).
2. **Unseen Cities & Sparse Neighborhoods**: `24.4%` of test listings fall in unseen `city_slug × cat3_slug` cells (and `neighborhood_slug` is missing in `80.5%` of test rows), causing naive target encodings to collapse to national averages.
3. **Heavy-Tailed Land Plots & Noisy User-Entered Data**: `plot-old` spans `20–200,000 m²` (urban residential lots vs. agricultural/industrial land) and accounts for ~66–67% of clean validation squared error, alongside `30.7%` raw fingerprint duplicates and `11,017` repeated-digit sentinel prices (e.g., `1111111`).

---

## Solution Architecture

### 1. Data Cleaning, Deduplication & Chronological Validation
- **Property-type-aware effective area & bounds**: Routes `plot-old` to `land_size` (fallback `building_size`) and apartments/villas to `building_size`, retaining both raw sizes. Enforces type-specific bounds (`[25, 1200]`, `[25, 4000]`, `[20, 200000]`), filters `< 10M` / `> 5T` Toman and repeated-digit sentinels, and trims `log(price/area)` tails at `[0.5%, 99.5%]` per `city_slug × cat3_slug`.
- **Leak-free deduplication & frozen holdout**: Deduplicates reposted listings on `(city_slug, cat3_slug, neighborhood_slug, lat_r2, lon_r2, area, rooms_count, floor, construction_year)` (`12.55%` removed) *before* holding out `2024-12` (`63,600` validation listings, `60,504` clean inliers; `373,124` training listings).

### 2. Hedonic Month Demeaning & Level Calibration
- Estimates monthly log price movements via **composition-adjusted fixed effects** (`city_slug × cat3_slug`), subtracting `GRAND_PPM + BETA_PPM[month]` to obtain a month-neutral log price-per-m² target `z` (and `z_total` for total price).
- Aligns 2024 relative predictions to late-2026 market prices using a single reproducible scalar shift `DELTA = +0.96069` (`×2.613`), anchored to the quadratic two-point calibration derived from Quera public leaderboard feedback.

### 3. Feature Engineering & Multi-Scale Spatial `k`-NN (`141` fields → `270` encoded dims)
- **Persian NLP & temporal alignment**: Parses Persian numerals and words (`بدون اتاق`, `یک`..`پنج یا بیشتر`, `همکف`, `زیرزمین`, `نیمه‌طبقه`, `قبل از ۱۳۷۰`) and computes `building_age` relative to each listing's Solar Hijri year (`created_at_month`) so brand-new `1403` train builds and `1405` test builds both map to `age = 0`.
- **Domain interactions**: Adds walk-up penalties (`walkup_floors`, `is_top_walkup`), `amenity_count` / `amenity_known_count`, neighborhood-relative `age_minus_hood` and `rooms_minus_hood`, and type-specific quadratic area curvature (`log_area_sq_x_plot`, `log_area_sq_x_villa`).
- **Km-scaled `BallTree` spatial `k`-NN (no train/serve skew)**: Scales `(lat, lon)` by `(111.0, 90.0)` km around Iran (~35°N), queries `k = 50` once per property type, and computes both **unweighted** (`k = 5, 15, 50`, `knn_median_k15`, `knn_std_k15`, `log1p` min/mean distances) and **Gaussian log-area-weighted** (`sigma = 0.75`, `k = 15, 50`) spatial target encodings **uniformly** inside 5-fold OOF training, validation, and test—plus cross-type `k = 15` spatial smoothing.
- **Unseen-city recovery**: Adds global coordinate cells (`geo_cg`, `geo_cg_type`), nearest-seen-city `BallTree` lookup (`te_nearest_city_type`, `log_dist_nearest_seen_city_km`), and `log1p` distances to 10 major Iranian cities (`tehran`, `karaj`, `isfahan`, `shiraz`, `mashhad`, `tabriz`, `rasht`, `chalus`, `sari`, `ahvaz`)—recovering spatial price signal for `15.9%` of test rows that have unseen `city_type` with coordinates.
- **Clean preprocessing**: Continuous features (`103`) are median-imputed, standardized, and clipped to `[-5, 5]` (after `log1p` on skewed positive ratios); binary flags (`12`), `MissingIndicator` flags, and `OneHotEncoder(min_frequency=10)` categoricals (`26`) remain unscaled `{0, 1}`.

### 4. Single Model Architecture (`ResidualTabularMLP`)
```text
x (270-d) ─┬─► Linear(270, 1) ───────────────────────────────────┐
           └─► Linear(270, 384) ─► SiLU ─► [3 × ResFCBlock] ─► Linear(384, 1) ─┴─► (+) ─► z_hat
                                           (x + (1/√3)·Linear(Dropout(SiLU(Linear(x)))))
```
- **Training**: `MSELoss`, `AdamW(lr=1.5e-3, weight_decay=5e-3)`, `CosineAnnealingLR(T_max=30, eta_min=1e-5)`, batch size `2048`, gradient clipping (`2.0`), checkpointed on `test.csv`-mix-reweighted validation inlier RMSLE (`0.42·MSE_apt + 0.32·MSE_villa + 0.26·MSE_plot`), then refitted on all `434,208` cleaned listings for `best_epoch = 26`.

---

## Validation Results (`2024-12` Chronological Holdout)

| Pipeline / Model | Best Epoch | Inlier RMSLE (`60,504`) | Test-Reweighted Inlier RMSLE | All-Rows RMSLE (`63,600`) | `apartment-sell` | `house-villa-sell` | `plot-old` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`LEVEL_REF_PPM + log(area)`) | — | `1.20633` | — | `1.57793` | — | — | — |
| `DecisionTreeRegressor(d=18, leaf=150)` | — | `0.57241` | — | `1.14271` | — | — | — |
| Archived `sklearn.MLPRegressor(512, 256)` *(Public LB: `0.79608`)* | 13 | `0.53898` | `0.63245` | `1.11179` | `0.2667` | `0.5323` | `1.0367` |
| Upgraded Features + `sklearn.MLPRegressor(512, 256)` | 13 | `0.53359` | `0.62681` | `1.10881` | `0.26153` | `0.53211` | `1.02573` |
| PyTorch `ResSiLU-256x3` (`MSE`, `b=4096`) | 24 | `0.52134` | `0.61190` | `1.10464` | `0.25592` | `0.50652` | `1.00922` |
| PyTorch `ResSiLU-256x3` (`Huber(1.0)`, `b=4096`) | 26 | `0.52138` | `0.61234` | `1.10522` | `0.25391` | `0.50535` | `1.01178` |
| **Final: PyTorch `ResSiLU-384x3` (`MSE`, `drop=0.15`, `wd=5e-3`, `b=2048`)** | **26** | **`0.52017`** | **`0.61073`** | **`1.10444`** | **`0.25435`** | **`0.50489`** | **`1.00813`** |

---

## Repository Contents

- [`divar_price_prediction.ipynb`](divar_price_prediction.ipynb): Complete reproducible end-to-end notebook (EDA, cleaning, OOF spatial/target encodings, PyTorch validation, error audit, full refit, `DELTA` calibration, and submission diagnostics).
- [`experiment_history.csv`](experiment_history.csv): Chronological log of validation runs across targets, scalers, and architectures.
- [`requirements.txt`](requirements.txt): Exact Python `3.12` environment dependencies (`pip freeze`).

---

## Quickstart

```bash
pip install -r requirements.txt
```

1. Place `test.csv` in the repository root.
2. Open and run `divar_price_prediction.ipynb` top-to-bottom (`real_estate_ads.csv` is automatically downloaded from Hugging Face [`divarofficial/real_estate_ads`](https://huggingface.co/datasets/divarofficial/real_estate_ads) if not cached locally).
3. The final cells generate `submission.csv` (`20,000` rows, verified finite and non-negative) and diagnostic summaries.
