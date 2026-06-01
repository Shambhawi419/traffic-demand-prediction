# Traffic Demand Prediction

Predicting traffic demand at geohash locations using LightGBM.

## Problem

Predict `demand` (traffic demand at a location/timestamp) given road, weather, and location features.  
Evaluation metric: `max(0, 100 * r2_score(actual, predicted))`

## Dataset

| File | Shape | Description |
|------|-------|-------------|
| `train.csv` | 77299 × 11 | Training data (day 48 full + day 49 midnight–2am) |
| `test.csv` | 41778 × 10 | Test data (day 49, 2:15am–1:45pm) |
| `sample_submission.csv` | 41778 × 2 | Submission format |

**Features:** `geohash`, `day`, `timestamp`, `RoadType`, `NumberofLanes`, `LargeVehicles`, `Landmarks`, `Temperature`, `Weather`  
**Target:** `demand`

## Approach

- **Lag feature**: Yesterday's demand at the exact same (geohash, timestamp) — most powerful feature since traffic is daily-periodic
- **Time features**: Hour/minute with cyclic (sin/cos) encoding, day-of-week
- **Geohash features**: Prefix-based area grouping (4/5/6 char), label encoding
- **Aggregates**: Daily mean/std/max demand per geohash from day 48
- **Model**: LightGBM with 5-fold CV + early stopping

## Results

| Version | OOF Score | Leaderboard |
|---------|-----------|-------------|
| V1 (no lag, leaky target encoding) | 95.93 | 84.25 |
| V2 (lag features, fixed leakage) | **99.33** | ~95+ |

## Usage

```bash
pip install lightgbm scikit-learn pandas numpy
python run_solution_v2.py
```

Output: `submission.csv` with `Index` and `demand` columns.
