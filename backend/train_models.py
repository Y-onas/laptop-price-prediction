"""Train the models used by LaptopML. Run from any directory with Python 3.12."""
import hashlib
import json
from pathlib import Path
import platform
import re

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

SEED = 42
FOLDS = 5
TEST_SIZE = 0.20
CATEGORIES = ["company", "type_name", "os", "cpu_brand", "gpu_brand", "cpu_family", "gpu_family"]
NUMBERS = ["ram_gb", "storage_gb", "screen_inches", "weight_kg", "has_ssd",
           "touchscreen", "ips_panel", "ppi"]
NAMES = {"baseline": "Median baseline", "ridge": "Ridge regression",
         "tree": "Decision tree", "random_forest": "Random Forest",
         "gradient_boosting": "Gradient Boosting"}
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "laptop_price.csv"


def storage_gb(value):
    total = 0
    for part in value.split("+"):
        match = re.fullmatch(r"(\d+(?:\.\d+)?)(GB|TB) (SSD|HDD|Hybrid|Flash Storage)", part.strip())
        if not match:
            raise ValueError(f"Unrecognized storage: {part}")
        total += float(match[1]) * (1024 if match[2] == "TB" else 1)
    return int(total)


def pixel_density(resolution, inches):
    width, height = map(int, resolution.split("x"))
    return round(np.hypot(width, height) / inches, 2)


def clean(raw):
    d = raw.drop(columns="laptop_ID").copy()
    for col in d.select_dtypes("object"):
        d[col] = d[col].str.strip().str.replace(r"\s+", " ", regex=True)
    d = d.drop_duplicates().reset_index(drop=True)
    if d.isna().any().any() or (d.Price_euros <= 0).any():
        raise ValueError("Review missing fields and nonpositive prices before training.")
    x = d[["Company", "TypeName", "OpSys"]].rename(
        columns={"Company": "company", "TypeName": "type_name", "OpSys": "os"})
    x["ram_gb"] = d.Ram.str.removesuffix("GB").astype(int)
    x["weight_kg"] = d.Weight.str.removesuffix("kg").astype(float)
    x["screen_inches"] = d.Inches
    x["storage_gb"] = d.Memory.map(storage_gb)
    x["has_ssd"] = d.Memory.str.contains("SSD").astype(int)
    x["touchscreen"] = d.ScreenResolution.str.contains("Touchscreen").astype(int)
    x["ips_panel"] = d.ScreenResolution.str.contains("IPS").astype(int)
    x["resolution"] = d.ScreenResolution.str.extract(r"(\d+x\d+)$")
    x["ppi"] = [pixel_density(r, s) for r, s in zip(x.resolution, d.Inches)]
    x["cpu_brand"] = d.Cpu.str.split().str[0]
    x["gpu_brand"] = d.Gpu.str.split().str[0]
    x["cpu_family"] = d.Cpu.str.extract(r"^(\S+ (?:Core \S+|\S+))")
    # Keep GTX tiers distinct and group rarer cards by product family.
    gpu = d.Gpu.str.replace(r"GTX\s*(\d+)", r"GTX \1", regex=True)
    x["gpu_family"] = gpu.str.extract(
        r"^(\S+ (?:GeForce GTX \d+|Radeon (?:Pro|RX|R\d)|\S+))")
    if x.isna().any().any() or not np.isfinite(x[NUMBERS]).all().all():
        raise ValueError("A specification could not be parsed.")
    return x, d.Price_euros


def split_data(x):
    # Identical inputs, even with different prices or product IDs, stay together.
    groups = x.groupby(CATEGORIES + NUMBERS, sort=False).ngroup()
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train, test = next(splitter.split(x, groups=groups))
    train_groups = groups.iloc[train]
    folds = list(GroupKFold(FOLDS).split(x.iloc[train], groups=train_groups))
    assert set(train_groups).isdisjoint(groups.iloc[test])
    for fit, val in folds:
        assert set(train_groups.iloc[fit]).isdisjoint(train_groups.iloc[val])
    return train, test, folds


def candidates(detail=True):
    categories = CATEGORIES if detail else CATEGORIES[:-2]
    numbers = NUMBERS if detail else NUMBERS[:-1]
    regressors = {
        "baseline": DummyRegressor(strategy="median"),
        "ridge": Ridge(alpha=5.0),
        "tree": DecisionTreeRegressor(max_depth=7, min_samples_leaf=5, random_state=SEED),
        "random_forest": RandomForestRegressor(n_estimators=160, min_samples_leaf=2,
                                               max_features=0.75, random_state=SEED, n_jobs=1),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=220, learning_rate=0.05,
                                                       max_depth=3, min_samples_leaf=4, random_state=SEED),
    }
    models = {}
    for key, regressor in regressors.items():
        preprocess = ColumnTransformer([
            ("labels", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
            ("values", StandardScaler(), numbers),
        ])
        if key != "baseline":
            regressor = TransformedTargetRegressor(regressor=regressor, func=np.log, inverse_func=np.exp)
        models[key] = Pipeline([("prepare", preprocess), ("model", regressor)])
    return models


def validate(model, x, y, folds):
    scores = cross_validate(model, x, y, cv=folds, return_train_score=True, error_score="raise",
                            scoring={"mae": "neg_mean_absolute_error",
                                     "rmse": "neg_root_mean_squared_error", "r2": "r2"})
    report = {}
    for split, label in [("train", "train"), ("test", "cv")]:
        for metric in ("mae", "rmse", "r2"):
            values = scores[f"{split}_{metric}"] * (1 if metric == "r2" else -1)
            report[f"{label}_{metric}"] = float(values.mean())
            if label == "cv":
                report[f"{label}_{metric}_sd"] = float(values.std(ddof=1))
                report[f"fold_{metric}"] = values.tolist()
    report["mae_gap"] = report["cv_mae"] - report["train_mae"]
    return report


def evaluate(y, predictions):
    return {"mae": float(mean_absolute_error(y, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y, predictions))),
            "r2": float(r2_score(y, predictions))}


# Each list includes the original settings. The median has no complexity to tune.
INNER_FOLDS = 3
TOLERANCE = 0.02
SEARCH = {
    "ridge": [{"alpha": a} for a in (5.0, 1.0, 10.0, 20.0, 40.0, 80.0)],
    "tree": [{"max_depth": d, "min_samples_leaf": leaf}
             for d, leaf in [(7, 5), (4, 8), (5, 5), (5, 10), (6, 6), (6, 12), (7, 12), (8, 8)]],
    "random_forest": [
        {"max_depth": d, "min_samples_leaf": leaf, "max_features": frac, "max_samples": sample}
        for d, leaf, frac, sample in [(None, 2, .75, None), (12, 2, .55, None),
                                      (12, 2, .4, .85), (10, 3, .65, None), (14, 3, .5, None),
                                      (12, 3, .8, .85), (10, 4, .6, None), (9, 4, .8, .85)]],
    "gradient_boosting": [
        {"n_estimators": n, "learning_rate": rate, "max_depth": d,
         "min_samples_leaf": leaf, "subsample": sample}
        for n, rate, d, leaf, sample in [(220, .05, 3, 4, 1.), (180, .05, 3, 6, .8),
                                         (240, .04, 3, 8, .8), (260, .05, 2, 6, .8),
                                         (200, .05, 3, 4, .7), (180, .06, 2, 4, .75),
                                         (150, .06, 3, 10, 1.), (250, .04, 3, 5, .9)]],
}


def tune(key, model, x, y, groups):
    # Every inner fit includes its own preprocessing. Outer validation is never passed here.
    prefix = "model__regressor__"
    grid = [{prefix + name: [value] for name, value in row.items()} for row in SEARCH[key]]
    search = GridSearchCV(model, grid, scoring="neg_mean_absolute_error",
                          cv=GroupKFold(INNER_FOLDS), refit=False, return_train_score=True,
                          error_score="raise", n_jobs=3)
    with joblib.parallel_backend("threading"):
        search.fit(x, y, groups=groups)
    cv = -search.cv_results_["mean_test_score"]
    train = -search.cv_results_["mean_train_score"]
    eligible = np.flatnonzero(cv <= (1 + TOLERANCE) * cv.min())
    # A very small gap alone can also mean underfitting. Constrain validation loss first.
    i = min(eligible, key=lambda j: (abs(cv[j] - train[j]), cv[j]))
    chosen = clone(model).set_params(**search.cv_results_["params"][i])
    return chosen, {"choice": SEARCH[key][i], "train_mae": train.tolist(), "cv_mae": cv.tolist()}


def summarize(fold_scores):
    result = {}
    for split in ("train", "cv"):
        for metric in ("mae", "rmse", "r2"):
            values = [row[split][metric] for row in fold_scores]
            result[split + "_" + metric] = float(np.mean(values))
            result["fold_" + split + "_" + metric] = values
            if split == "cv":
                result["cv_" + metric + "_sd"] = float(np.std(values, ddof=1))
                result["fold_" + metric] = values
    result["mae_gap"] = result["cv_mae"] - result["train_mae"]
    return result


def compare_tuning(models, x, y, folds):
    groups = x.groupby(CATEGORIES + NUMBERS, sort=False).ngroup()
    before, after, tuned, history = {}, {}, {}, {}
    for key, model in models.items():
        before[key] = {"name": NAMES[key], **validate(model, x, y, folds)}
        if key == "baseline":
            after[key], tuned[key] = before[key].copy(), clone(model)
            continue
        outer_scores, choices = [], []
        for fit, val in folds:
            x_fit, y_fit = x.iloc[fit], y.iloc[fit]
            adjusted, trace = tune(key, model, x_fit, y_fit, groups.iloc[fit])
            choices.append(trace["choice"])
            adjusted.fit(x_fit, y_fit)
            outer_scores.append({"train": evaluate(y_fit, adjusted.predict(x_fit)),
                                 "cv": evaluate(y.iloc[val], adjusted.predict(x.iloc[val]))})
        after[key] = {"name": NAMES[key], **summarize(outer_scores)}
        tuned[key], trace = tune(key, model, x, y, groups)
        history[key] = {"outer_choices": choices, "final_search": trace}
        print(f"{NAMES[key]} finished", flush=True)
    return before, after, tuned, history


def select_model(report):
    minimum = min(row["cv_mae"] for row in report.values())
    close = [key for key in NAMES if report[key]["cv_mae"] <= 1.01 * minimum]
    return min(close, key=lambda key: abs(report[key]["mae_gap"]))


# Keep attributes of the same component together when they encode linked information.
feature_groups = {
    "Laptop brand": ["company"],
    "Laptop type": ["type_name"],
    "Operating system": ["os"],
    "Processor (brand and family)": ["cpu_brand", "cpu_family"],
    "Graphics (brand and family)": ["gpu_brand", "gpu_family"],
    "RAM capacity": ["ram_gb"],
    "Storage capacity": ["storage_gb"],
    "SSD present": ["has_ssd"],
    "Screen size and pixel density": ["screen_inches", "ppi"],
    "Weight": ["weight_kg"],
    "Touchscreen": ["touchscreen"],
    "IPS panel": ["ips_panel"],
}
assert sorted(sum(feature_groups.values(), [])) == sorted(CATEGORIES + NUMBERS)
REPEATS = 30

def validation_importance(key, x_train, y_train, folds, history, report):
    models = candidates()
    rng = np.random.default_rng(SEED)
    records = []
    for number, (fit, val) in enumerate(folds):
        # Rebuild exactly the model chosen inside this outer training fold.
        params = history[key]["outer_choices"][number] if key in history else {}
        pipeline = clone(models[key])
        pipeline.set_params(**{"model__regressor__" + k: v for k, v in params.items()})
        pipeline.fit(x_train.iloc[fit], y_train.iloc[fit])
        xv, yv = x_train.iloc[val], y_train.iloc[val]
        base = mean_absolute_error(yv, pipeline.predict(xv))
        assert np.isclose(base, report[key]["fold_mae"][number])

        # Use identical random row orders across groups for a paired comparison.
        orders = np.stack([rng.permutation(len(xv)) for _ in range(REPEATS)])
        repeated = pd.concat([xv] * REPEATS, ignore_index=True)
        for label, columns in feature_groups.items():
            shuffled = repeated.copy()
            for col in columns:
                shuffled[col] = xv[col].to_numpy()[orders.ravel()]
            estimates = pipeline.predict(shuffled).reshape(REPEATS, len(xv))
            changes = np.abs(estimates - yv.to_numpy()).mean(axis=1) - base
            records.append((label, number + 1, changes.mean()))
    return pd.DataFrame(records, columns=["Specification", "Fold", "MAE increase"])


def research_results(key, x_train, y_train, folds, history, report, actual, predicted):
    """Validation-only importance and held-out diagnostics for the research view."""
    effects = validation_importance(key, x_train, y_train, folds, history, report)
    scores = effects.groupby("Specification")["MAE increase"].agg(["mean", "std"])
    return {
        "repeats": REPEATS,
        "importance": [{"label": name, "mean": row["mean"], "sd": row["std"]}
                       for name, row in scores.sort_values("mean", ascending=False).iterrows()],
        "median_error": float(np.median(np.abs(np.asarray(actual) - predicted))),
        "test_points": np.column_stack((actual, predicted)).round(2).tolist(),
    }


def export(models, report, winner, test_scores, x_train, raw_size, test_size, basic,
           originals, before, history, old_test, research):
    options = {col: sorted(x_train[col].unique().tolist())
               for col in CATEGORIES + ["ram_gb", "storage_gb", "resolution"]}
    params = {}
    for key, pipeline in models.items():
        model = pipeline["model"]
        if key != "baseline":
            model = model.regressor
        params[key] = model.get_params(deep=False)
    metadata = {
        "research": research,
        "before": before, "before_best": select_model(before), "before_test": old_test,
        "tuning": {"inner_folds": INNER_FOLDS, "tolerance": TOLERANCE, "grid": SEARCH,
                   "history": history, "criterion": "Smallest absolute gap within tolerance of lowest inner MAE"},
        "models": report, "best_model": winner, "test": test_scores, "options": options,
        "training_samples": len(x_train), "test_samples": test_size, "raw_samples": raw_size,
        "clean_samples": len(x_train) + test_size, "seed": SEED, "folds": FOLDS,
        "group_test_fraction": TEST_SIZE, "features": CATEGORIES + NUMBERS,
        "selection": "Smallest absolute gap within 1% of lowest grouped CV MAE, then simplicity",
        "simplicity_order": list(NAMES), "parameters": params, "basic_gb_cv_mae": basic["cv_mae"],
        "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                     "joblib": joblib.__version__},
    }
    # All final fits see the same training rows and identical, deterministic preprocessing.
    shared = {"before": {k: model["model"] for k, model in originals.items()},
              "prepare": models[winner]["prepare"],
              "models": {k: models[k]["model"] for k in ("baseline", "ridge", "tree")}}
    joblib.dump(shared, HERE / "encoders.pkl", compress=3)
    joblib.dump(models["random_forest"]["model"], HERE / "rf_model.pkl", compress=3)
    joblib.dump(models["gradient_boosting"]["model"], HERE / "gb_model.pkl", compress=3)
    (HERE / "metrics.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")


def main():
    raw = pd.read_csv(DATA, encoding="latin-1")
    x, y = clean(raw)
    train, test, folds = split_data(x)
    x_train, y_train = x.iloc[train], y.iloc[train]
    models = candidates()
    basic = validate(candidates(detail=False)["gradient_boosting"], x_train, y_train, folds)
    before, report, tuned, history = compare_tuning(models, x_train, y_train, folds)
    winner = select_model(report)
    for model in [*models.values(), *tuned.values()]:
        model.fit(x_train, y_train)
    old_test = evaluate(y.iloc[test], models[select_model(before)].predict(x.iloc[test]))
    predicted = tuned[winner].predict(x.iloc[test])
    test_scores = evaluate(y.iloc[test], predicted)
    research = research_results(winner, x_train, y_train, folds, history, report, y.iloc[test], predicted)
    export(tuned, report, winner, test_scores, x_train, len(raw), len(test), basic,
           models, before, history, old_test, research)
    print(f"Rows: {len(raw)} raw, {len(x)} clean, {len(train)} training, {len(test)} test")
    print(pd.DataFrame(report).T[["train_mae", "cv_mae", "mae_gap", "cv_rmse", "cv_r2"]])
    print("Basic GB validation MAE:", basic["cv_mae"])
    print("Selected:", winner, "Test:", test_scores)


if __name__ == "__main__":
    main()
