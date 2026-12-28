# Laptop Price Prediction (LaptopML)

An end-to-end machine learning project and web application for predicting laptop prices from hardware specifications, combining exploratory analysis in a Jupyter notebook, a FastAPI inference service, and a React + TypeScript frontend.

## Project Structure

```text
laptop-price-prediction/
├── laptop_price.csv               # Raw laptop specifications and prices (1,303 rows)
├── Laptop_Price_Prediction.ipynb  # EDA, baseline modeling, CV, and hyperparameter tuning
├── backend/
│   ├── main.py                    # FastAPI app (LaptopML API) on port 8001
│   ├── train_models.py            # Reproducible training & evaluation pipeline
│   ├── requirements.txt           # Python dependencies
│   ├── metrics.json               # Saved CV, tuning, and test evaluation metrics
│   ├── encoders.pkl               # Preprocessing pipeline and baseline/linear/tree models
│   ├── rf_model.pkl               # Tuned Random Forest model
│   └── gb_model.pkl               # Tuned Gradient Boosting model (best model)
└── frontend/
    ├── package.json               # React 19 + TypeScript + Vite app
    └── src/                       # Price predictor UI and model research views
```

## Modeling & Results

- **Dataset:** `laptop_price.csv` (`1,303` raw rows → `1,275` deduplicated samples), split 80/20 into `1,021` training and `254` held-out test samples using `GroupShuffleSplit` (`seed = 42`).
- **Features:**
  - Categorical: `company`, `type_name`, `os`, `cpu_brand`, `gpu_brand`, `cpu_family`, `gpu_family`
  - Numerical & binary: `ram_gb`, `storage_gb`, `screen_inches`, `weight_kg`, `has_ssd`, `touchscreen`, `ips_panel`, `ppi`
- **5-Fold Cross-Validation (Tuned Models):**

| Model | CV MAE | CV R² |
| --- | ---: | ---: |
| Median baseline | 521.34 | -0.0458 |
| Decision tree | 243.39 | 0.7120 |
| Ridge regression | 211.02 | 0.7549 |
| Random Forest | 185.91 | 0.8134 |
| **Gradient Boosting** *(selected)* | **184.23** | **0.8237** |

- **Held-out Test Set (`gradient_boosting`):** MAE `210.55`, RMSE `394.06`, R² `0.7406`.

## Getting Started

### 1. Backend (FastAPI)

From the repository root:

```bash
cd backend
pip install -r requirements.txt
```

*(Optional)* Retrain models and regenerate `metrics.json` and `.pkl` artifacts (requires Python 3.12):

```bash
python train_models.py
```

Start the API server (`http://127.0.0.1:8001`):

```bash
python main.py
```

### 2. Frontend (React + Vite)

In a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

To build the production bundle (automatically served by FastAPI at `/app` when `frontend/dist/index.html` exists):

```bash
npm run build
```

Set `VITE_API_URL` if the backend runs on a URL other than `http://127.0.0.1:8001`.

## API Endpoints

- `GET /` — API metadata and running status
- `GET /health` — Model loading health check
- `GET /metrics` — Full cross-validation, tuning, and test metrics
- `GET /options` — Supported categorical and numeric input options
- `POST /predict` — Predict price using the selected best model (`gradient_boosting`)
- `POST /compare` — Compare predictions across all baseline and tuned models
