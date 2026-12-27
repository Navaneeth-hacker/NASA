# Climate Intelligence & Multi-Dataset Studio

A climate and meteorological data platform with a multi-dataset registry, time-series combination engine, NASA POWER API integration, and Random Forest rain forecasting.

## Architecture

```mermaid
flowchart TD
    A["Raw Sources: CSV / JSON / NASA POWER API"] --> B["Ingestion & Validation Engine (src/validation.py)"]
    B --> C["Persistent Dataset Registry (src/registry.py)"]
    C --> D["Storage Isolation: data/raw/ & data/clean/"]
    D --> E["Multi-Dataset Studio & Combiner (src/combiner.py)"]
    D --> F["Interactive Streamlit Dashboard (app.py)"]
    E --> C
    F --> G["Random Forest Rain Predictor (model.pkl)"]
```

## Key Modules

### 1. Multi-Dataset Registry (`src/registry.py`)
- Assigns each dataset an immutable UUID (`dataset_id`) independent of filename.
- Separates raw inputs (`data/raw/<dataset_id>/`) from processed Parquet files (`data/clean/<dataset_id>.parquet`).
- Persists `data/registry/registry.json` via atomic replace writes.
- Deduplicates imports with SHA-256 fingerprinting and supports search, filtering, sorting, pagination, and safe deletion.

### 2. Validation & Ingestion Engine (`src/validation.py`)
- Detects CSV, TSV, JSON, JSONL, Parquet, and NASA POWER formats by structure.
- Isolates batch failures so one malformed file never aborts valid imports.
- Produces `ValidationReport` summaries covering schema, missingness, and types.
- Enforces a 100 MB file-size limit and path-traversal checks.

### 3. Multi-Dataset Combination Studio (`src/combiner.py`)
- Concatenates time series with automatic deduplication of overlapping dates.
- Joins complementary feature streams on shared date/timestamp keys with clean suffixes.
- Validates shared columns, types, and keys before merging.
- Preserves provenance via `parent_ids` without mutating source datasets.

### 4. NASA POWER API Adapter (`src/adapters/nasa_power.py`)
- Implements `discover`, `fetch`, `validate`, `normalize`, `metadata`, and `errors`.
- Queries daily meteorological observations for any latitude/longitude.
- Handles timeouts, HTTP 429 rate limits, and exponential backoff.

### 5. Streamlit Studio (`app.py`)
- **Dataset Dashboard:** KPIs, daily/weekly/monthly resampling, Plotly charts, and next-day rain probability.
- **Multi-Dataset Studio:** Side-by-side comparison, synchronized multi-station charts, and validated merges.
- **Dataset Library:** Searchable catalog, schema inspector, batch uploader, and deletion guard.
- **Live NASA Ingestion:** Coordinate picker with location presets (Kollam, Delhi, London, NYC, Nairobi, Sydney) and parameter filters.

## Setup

### Linux (one command)

`setup.sh` creates `.venv`, installs dependencies, and retrains `model.pkl` for your installed `scikit-learn` version. `start.sh` launches the app from `.venv` (running `setup.sh` automatically if needed).

```sh
git clone https://github.com/Navaneeth-Chandu/NASA.git
cd NASA
./setup.sh
./start.sh
```

### Manual setup

```sh
git clone https://github.com/Navaneeth-Chandu/NASA.git
cd NASA
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python3 -m pip install pandas plotly streamlit joblib scikit-learn requests pyarrow
python3 model.py
python3 -m streamlit run app.py
```

## Testing

```sh
python3 -m unittest discover tests

# Individual suites:
python3 -m unittest tests/test_registry.py
python3 -m unittest tests/test_validation.py
python3 -m unittest tests/test_combiner.py
python3 -m unittest tests/test_adapters.py
python3 -m unittest tests/test_app_integration.py
```

## Model Training

```sh
python3 model.py
python3 model.py path/to/dataset.csv
```
