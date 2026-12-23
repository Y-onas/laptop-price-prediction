"""LaptopML API. Load the artifacts produced by train_models.py."""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import joblib
import pandas as pd
from pydantic import BaseModel, Field

if __package__:
    from .train_models import pixel_density
else:
    from train_models import pixel_density

HERE = Path(__file__).resolve().parent
app = FastAPI(title="LaptopML API", version="2.1.0")
frontend = HERE.parent / "frontend" / "dist"
if (frontend / "index.html").is_file():
    app.mount("/app", StaticFiles(directory=frontend, html=True), name="frontend")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
metrics = json.loads((HERE / "metrics.json").read_text(encoding="utf-8"))
options = metrics["options"]
winner = metrics["best_model"]
shared = joblib.load(HERE / "encoders.pkl")
models = {**shared["models"], "random_forest": joblib.load(HERE / "rf_model.pkl"),
          "gradient_boosting": joblib.load(HERE / "gb_model.pkl")}


class PredictionRequest(BaseModel):
    company: str
    type_name: str
    ram_gb: int = Field(gt=0, le=64)
    storage_gb: float = Field(gt=0, le=2560)
    screen_inches: float = Field(ge=10.1, le=18.4)
    weight_kg: float = Field(ge=0.69, le=4.7)
    os: str
    cpu_brand: str
    gpu_brand: str
    cpu_family: str | None = None
    gpu_family: str | None = None
    resolution: str = "1920x1080"
    has_ssd: bool = True
    touchscreen: bool = False
    ips_panel: bool = False


def prepare_features(request: PredictionRequest):
    row = request.model_dump()
    for field in ("company", "type_name", "os", "cpu_brand", "gpu_brand", "resolution"):
        if row[field] not in options[field]:
            raise HTTPException(422, f"Choose a supported value for {field}.")
    for part in ("cpu", "gpu"):
        family, brand = row[part + "_family"], row[part + "_brand"]
        if family is None:
            # Brand-only requests from the original app use an all-zero family encoding.
            row[part + "_family"] = ""
        elif family not in options[part + "_family"] or not family.startswith(brand + " "):
            raise HTTPException(422, f"Select a matching {part.upper()} family.")
    row["ppi"] = pixel_density(row["resolution"], request.screen_inches)
    for flag in ("has_ssd", "touchscreen", "ips_panel"):
        row[flag] = int(row[flag])
    return shared["prepare"].transform(pd.DataFrame([row]))


@app.get("/")
def root():
    return {"message": app.title, "version": app.version, "status": "running"}


@app.get("/health")
def health():
    loaded = models.keys() == shared["before"].keys() == metrics["models"].keys()
    return {"status": "healthy" if loaded else "incomplete", "models_loaded": loaded}


@app.get("/metrics")
def get_metrics():
    return metrics


@app.get("/options")
def get_options():
    return {"companies": options["company"], "type_names": options["type_name"],
            "operating_systems": options["os"], "cpu_brands": options["cpu_brand"],
            "gpu_brands": options["gpu_brand"], "cpu_families": options["cpu_family"],
            "gpu_families": options["gpu_family"], "resolutions": options["resolution"],
            "ram_options": options["ram_gb"], "storage_options": options["storage_gb"]}


def price(model, features):
    return round(float(model.predict(features)[0]), 2)


@app.post("/predict")
def predict(request: PredictionRequest):
    return {"predicted_price": price(models[winner], prepare_features(request)),
            "model_used": metrics["models"][winner]["name"],
            "test_r2": metrics["test"]["r2"], "test_mae": metrics["test"]["mae"]}


@app.post("/compare")
def compare_predictions(request: PredictionRequest):
    features = prepare_features(request)
    return {"best_model": winner,
            "before_predictions": {key: price(shared["before"][key], features) for key in metrics["models"]},
            "predictions": {key: price(models[key], features) for key in metrics["models"]}}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)
