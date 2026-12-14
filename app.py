"""RoomSense. Run python app.py from the project root to start the Flask site."""
import ast
import csv
import io
import os
import secrets
import zipfile
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock

import joblib
import numpy as np
import pandas as pd
from flask import (Flask, abort, flash, g, redirect, render_template, request,
                   send_file, session, url_for)
from matplotlib.figure import Figure
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, auc, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from werkzeug.utils import secure_filename
from xgboost import XGBClassifier


# Saved notebook outputs -------------------------------------------------------
# zipfile.Path opens a file inside results.zip without unpacking it on disk.
ROOT = Path(__file__).resolve().parent
RESULTS = zipfile.Path(ROOT / "results.zip")
DATA = RESULTS / "occupancy_outputs"
MODELS = RESULTS / "model_outputs"
RAW = ROOT / "dataset.csv"
ASSETS = {file.name: file for file in (RESULTS / "assets").iterdir() if file.is_file()}


def read_table(path, **options):
    with path.open("rb") as stream:
        return pd.read_csv(stream, **options)


def load_artifact(path):
    # These are the original trusted notebook files. Uploads only accept CSV.
    return joblib.load(BytesIO(path.read_bytes()))


def saved_plot(path):
    return send_file(BytesIO(path.read_bytes()), mimetype="image/png", download_name=path.name)


INFO = load_artifact(MODELS / "model_info.pkl")
FEATURES = INFO["features"]
CLASSES = INFO["classes"]
BEST = INFO["best_model"]
TARGET = "Room_Occupancy_Count"
PIR = ["S6_PIR", "S7_PIR"]
NAMES = ["Random Forest", "XGBoost", "Decision Tree", "SVM", "Naive Bayes"]
SEED = 42
MAX_ROWS = 25000


def slug(name):
    return name.lower().replace(" ", "_")


@lru_cache
def project_data():
    return read_table(DATA / "cleaned_data.csv")


@lru_cache
def saved_model(name):
    # Only bundled files are trusted. Never accept a model file in an upload.
    if name not in NAMES:
        raise ValueError("Choose a model from the list.")
    return load_artifact(MODELS / f"{slug(name)}.pkl")


def saved_scores():
    table = read_table(MODELS / "final_results.csv").sort_values("Best F1", ascending=False)
    rows = table.to_dict("records")
    for row in rows:
        row["Best Parameters"] = ast.literal_eval(row["Best Parameters"])
    return rows


def scaled_preview():
    """The notebook fits this transformer for the preprocessing preview only."""
    prep = load_artifact(DATA / "preprocessor.joblib")
    raw = read_table(DATA / "X_train.csv", nrows=5)
    return pd.DataFrame(prep.transform(raw), columns=prep.get_feature_names_out())


@lru_cache
def test_rows():
    return read_table(DATA / "X_test.csv")[FEATURES]


@lru_cache
def test_histograms():
    """Show the range of each sensor in the saved test set. There is no time axis."""
    histograms = {}
    for field in FEATURES:
        bins = 2 if field in PIR else 32
        counts, edges = np.histogram(test_rows()[field], bins=bins)
        histograms[field] = {
            "bars": (counts / counts.max()).tolist(), "counts": counts.tolist(),
            "edges": edges.tolist(),
            "min": edges[0], "max": edges[-1],
        }
    return histograms


def class_examples():
    labels = read_table(DATA / "y_test.csv")[TARGET]
    return test_rows().groupby(labels).first().to_dict("index")


# Input validation and CSV uploads --------------------------------------------
def validate_sensors(frame, allow_missing=False):
    for col in FEATURES:
        values = frame[col].dropna()
        if values.empty or (not allow_missing and frame[col].isna().any()):
            raise ValueError(f"Enter a reading for {col}.")
        if not np.isfinite(values).all() or (values.abs() > 1e9).any():
            raise ValueError(f"{col} contains an infinite or excessively large reading.")
        if col in PIR and not values.isin([0, 1]).all():
            raise ValueError(f"{col} must be 0 or 1.")
        if ("Light" in col or "Sound" in col) and (values < 0).any():
            raise ValueError(f"{col} cannot be negative.")
        if col == "S5_CO2" and (values <= 0).any():
            raise ValueError("CO₂ concentration must be positive.")


def read_upload(file):
    """Read only the known numeric schema. Keep missing features for fold-wise imputation."""
    if not file or not file.filename.lower().endswith(".csv"):
        raise ValueError("Choose a CSV file.")
    try:
        raw = file.read().decode("utf-8-sig")
        reader = csv.reader(io.StringIO(raw), strict=True)
        columns = [c.strip() for c in next(reader, [])]
        wanted = FEATURES + [TARGET]
        if len(columns) != len(wanted) or set(columns) != set(wanted):
            raise ValueError("Expected the 16 sensor columns and Room_Occupancy_Count. "
                             "Use the example CSV to check the headers.")
        records = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(columns):
                raise ValueError(f"Check the number of fields on line {reader.line_num}.")
            records.append(row)
            if len(records) > MAX_ROWS:
                raise ValueError("Upload at most 25,000 rows.")
    except (csv.Error, UnicodeError) as exc:
        raise ValueError("Choose a valid UTF-8, comma-separated CSV.") from exc
    if not records:
        raise ValueError("The CSV has no readings.")
    frame = pd.DataFrame(records, columns=columns)[wanted]
    for col in wanted:
        values = frame[col].str.strip().replace(["", "NA", "NaN", "nan", "null"], np.nan)
        try:
            frame[col] = pd.to_numeric(values, errors="raise").astype(float)
        except ValueError as exc:
            raise ValueError(f"{col} must contain numeric readings.") from exc
    if not frame[TARGET].isin(CLASSES).all():
        raise ValueError("Each row needs an occupancy count of 0, 1, 2 or 3.")
    frame[TARGET] = frame[TARGET].astype(int)
    validate_sensors(frame, allow_missing=True)
    cleaned = frame.drop_duplicates().reset_index(drop=True)
    return cleaned, len(frame) - len(cleaned)


# Training and inference ------------------------------------------------------
def split_data(frame):
    train_x, test_x, train_y, test_y = train_test_split(
        frame[FEATURES], frame[TARGET], test_size=0.3,
        stratify=frame[TARGET], random_state=SEED)
    if (train_y.value_counts().reindex(CLASSES, fill_value=0) < 5).any() or set(test_y) != set(CLASSES):
        raise ValueError("Five-fold training needs at least five training rows per class "
                         "and all four classes in the test set. Upload more labeled readings.")
    return train_x, test_x, train_y, test_y


def training_problem(frame):
    if frame[TARGET].value_counts().reindex(CLASSES, fill_value=0).min() < 5:
        return "Training needs all four classes with at least five rows each after the 70/30 split."
    try:
        split_data(frame)
    except ValueError as exc:
        return str(exc)
    return None


def estimator(name, impute):
    models = {
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=1),
        "XGBoost": XGBClassifier(objective="multi:softprob", num_class=4,
                                 eval_metric="mlogloss", random_state=SEED, n_jobs=1),
        "SVM": SVC(random_state=SEED),
    }
    steps = []
    if impute:
        steps.append(("fill", ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), FEATURES[:-2]),
            ("motion", SimpleImputer(strategy="most_frequent", keep_empty_features=True), PIR),
        ])))
    if name in ("Naive Bayes", "SVM"):
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps + [("model", models[name])])


# Same parameter ranges and order as ML_Project.ipynb.
PARAMS = {
    "Naive Bayes": {"var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]},
    "Decision Tree": {"max_depth": [None, 5, 10, 15, 20], "min_samples_split": [2, 5, 10],
                      "min_samples_leaf": [1, 2, 4], "class_weight": [None, "balanced"]},
    "Random Forest": {"n_estimators": [100, 200, 300], "max_depth": [None, 10, 20],
                      "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4],
                      "max_features": ["sqrt", "log2"], "class_weight": [None, "balanced"]},
    "XGBoost": {"n_estimators": [100, 200, 300], "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.05, 0.1], "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0]},
    "SVM": {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"],
            "gamma": ["scale", "auto"], "class_weight": [None, "balanced"]},
}


def train(frame, name):
    """Called exclusively by the training form. No test data enters CV or tuning."""
    x, xt, y, yt = split_data(frame)
    model = estimator(name, frame[FEATURES].isna().any().any())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_validate(model, x, y, cv=cv, error_score="raise",
                            scoring={"accuracy": "accuracy", "f1": "f1_macro"})
    search = RandomizedSearchCV(
        model, {"model__" + k: v for k, v in PARAMS[name].items()},
        n_iter=4, scoring="f1_macro", cv=cv, random_state=SEED, refit=False, error_score="raise")
    search.fit(x, y)
    fitted = clone(model).set_params(**search.best_params_)
    if name == "SVM":
        fitted.set_params(model__probability=True)
    fitted.fit(x, y)
    predictions = fitted.predict(xt)
    probs = fitted.predict_proba(xt)
    if not np.isfinite(probs).all():
        raise ValueError("The model could not estimate probabilities. Check sensor variability.")
    row = {
        "Model": name, "Mean Accuracy": scores["test_accuracy"].mean(),
        "Std Accuracy": scores["test_accuracy"].std(), "Mean F1": scores["test_f1"].mean(),
        "Std F1": scores["test_f1"].std(), "Best F1": search.best_score_,
        "Best Parameters": search.best_params_, "Accuracy": accuracy_score(yt, predictions),
        "Precision": precision_score(yt, predictions, average="macro", zero_division=0),
        "Recall": recall_score(yt, predictions, average="macro", zero_division=0),
        "F1-score": f1_score(yt, predictions, average="macro", zero_division=0),
        "Macro AUC": roc_auc_score(yt, probs, multi_class="ovr", average="macro"),
    }
    curves = [roc_curve(yt == c, probs[:, i])[:2] for i, c in enumerate(fitted.classes_)]
    matrix = confusion_matrix(yt, predictions, labels=CLASSES)
    if hasattr(fitted["model"], "feature_importances_"):
        weights = fitted["model"].feature_importances_
    else:
        weights = permutation_importance(
            fitted, x, y, scoring="f1_macro", n_repeats=2,
            max_samples=min(len(x), 1000), random_state=SEED).importances_mean
    importance = pd.DataFrame({"Feature": FEATURES, "Importance": weights})
    return {"model": fitted, "scores": row, "matrix": matrix, "curves": curves,
            "importance": importance.sort_values("Importance", ascending=False)}


def predict(model, readings):
    try:
        values = [float(readings[f]) for f in FEATURES]
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("Enter a number for each of the 16 sensors.") from exc
    # The two saved pipelines include their own scalers. Trees also expect raw features.
    sample = pd.DataFrame([values], columns=FEATURES)
    validate_sensors(sample)
    label = int(model.predict(sample)[0])
    probabilities = {}
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(sample)[0]
        if np.isfinite(prob).all():
            probabilities = dict(zip(model.classes_.astype(int), prob))
    return label, probabilities


# Figures for new data and training runs --------------------------------------
PLOT_LOCK = Lock()
EDA = {
    "class_distribution": "Class distribution",
    "sensor_distributions": "Sensor distributions",
    "occupancy_boxplots": "Occupancy box plots",
    "correlation_heatmap": "Correlation heatmap",
    "light_co2_scatter": "Light vs. CO₂",
    "motion_by_occupancy": "Motion detection",
    "train_test_distribution": "Train / test split",
}


def png(figure):
    stream = BytesIO()
    figure.savefig(stream, format="png", dpi=120, bbox_inches="tight")
    figure.clear()
    stream.seek(0)
    return stream


def evaluation_plot(run, kind):
    name = run["scores"]["Model"]
    fig = Figure(figsize=(7, 5))
    ax = fig.subplots()
    if kind == "cm":
        ConfusionMatrixDisplay(run["matrix"], display_labels=CLASSES).plot(ax=ax, cmap="Blues")
        ax.set_title(name)
    elif kind == "roc":
        for label, (fpr, tpr) in zip(CLASSES, run["curves"]):
            ax.plot(fpr, tpr, label=f"Class {label} (AUC = {auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], "k--")
        ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title=f"ROC Curve - {name}")
        ax.legend()
    else:
        fig.set_size_inches(10, 6)
        values = run["importance"]
        ax.barh(values.Feature, values.Importance)
        ax.invert_yaxis()
        ax.set(xlabel="Importance", ylabel="Features", title=f"{name} Feature Importance")
    return png(fig)


def exploration_plot(frame, kind, split=None):
    fig = Figure(figsize=(8, 4), layout="constrained")
    if kind == "sensor_distributions":
        fig.set_size_inches(15, 11)
        axes = fig.subplots(4, 4).flatten()
        for ax, col in zip(axes, FEATURES[:-2]):
            ax.hist(frame[col].dropna(), bins=30, edgecolor="white")
            ax.set(title=col, ylabel="Count")
        for ax in axes[-2:]:
            ax.set_visible(False)
        fig.suptitle("Sensor distributions")
    elif kind == "occupancy_boxplots":
        fig.set_size_inches(16, 7)
        columns = [FEATURES[i] for i in (0, 1, 4, 6, 8, 10, 12, 13)]
        for ax, col in zip(fig.subplots(2, 4).flat, columns):
            ax.boxplot([frame.loc[frame[TARGET] == c, col].dropna() for c in CLASSES],
                       tick_labels=CLASSES)
            ax.set(xlabel="People", title=col)
    elif kind == "correlation_heatmap":
        fig.set_size_inches(13, 10)
        ax = fig.subplots()
        corr = frame.corr()
        img = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), labels=corr.columns, rotation=90)
        ax.set_yticks(range(len(corr)), labels=corr.columns)
        for i, j in np.ndindex(corr.shape):
            value = corr.iloc[i, j]
            ax.text(j, i, f"{value:.2f}" if np.isfinite(value) else "–",
                    ha="center", va="center", fontsize=7)
        fig.colorbar(img, ax=ax)
        ax.set_title("Correlation between sensor readings and occupancy")
    else:
        ax = fig.subplots()
        if kind == "light_co2_scatter":
            for label, group in frame.groupby(TARGET):
                ax.scatter(group.S1_Light, group.S5_CO2, label=str(label), alpha=0.45, s=25)
            ax.set(xlabel="S1 Light", ylabel="S5 CO2", title="Light and CO2 by room occupancy")
            ax.legend(title="People")
        elif kind == "motion_by_occupancy":
            motion = frame.groupby(TARGET)[PIR].mean() * 100
            for col, offset in zip(PIR, [-0.18, 0.18]):
                ax.bar(motion.index + offset, motion[col], width=0.36, label=col)
            ax.set(xticks=CLASSES, xlabel="Number of people", ylabel="Motion detected (%)",
                   title="Motion detection rate by occupancy")
            ax.legend()
        elif kind == "train_test_distribution":
            train, test = split
            a = train.value_counts().reindex(CLASSES)
            ax.bar(CLASSES, a, label="Train")
            ax.bar(CLASSES, test.value_counts().reindex(CLASSES), bottom=a, label="Test")
            ax.set(xticks=CLASSES, title="Train and test readings by occupancy",
                   xlabel="Number of people", ylabel="Readings")
            ax.legend()
        else:
            counts = frame[TARGET].value_counts().reindex(CLASSES, fill_value=0)
            ax.bar_label(ax.bar(CLASSES, counts))
            ax.set(xticks=CLASSES, xlabel="Number of people", ylabel="Number of readings",
                   title="Room occupancy distribution")
    return png(fig)


# Flask configuration and session state ---------------------------------------
app = Flask(__name__, template_folder=".", static_folder=None)
app.config.update(SECRET_KEY=os.getenv("SECRET_KEY") or secrets.token_hex(32),
                  MAX_CONTENT_LENGTH=5 * 1024 * 1024, SESSION_COOKIE_SAMESITE="Lax")
TRAIN_LOCK = Lock()
NAV = {
    "home": "Home", "dataset": "Dataset", "training": "Training",
    "evaluation": "Evaluation", "prediction": "Prediction",
    "importance": "Feature importance", "about": "About",
}
# The four multi-sensor nodes share a layout. S5 measures CO₂, S6 and S7 detect motion.
NODES = {
    f"S{i}": [(f"S{i}_Temp", "Temperature", "°C", "temp"),
              (f"S{i}_Light", "Light", "lux", "sun"),
              (f"S{i}_Sound", "Sound", "V", "sound")]
    for i in range(1, 5)
}
NODES["S5"] = [("S5_CO2", "Carbon dioxide", "ppm", "wind"),
               ("S5_CO2_Slope", "CO₂ slope", "", "pulse")]
for i in (6, 7):
    NODES[f"S{i}"] = [(f"S{i}_PIR", "Motion detected", "", "motion")]


@lru_cache(maxsize=8)
def workspace(key):
    """Keep the most recent browser workspaces in this single demo server process."""
    return {"project": {}, "upload": {}, "filename": None, "source": "project",
            "active": ("saved", BEST)}


@app.before_request
def prepare():
    if request.endpoint in ("static", "health"):
        return
    if "key" not in session:
        session["key"] = secrets.token_hex(24)
    if request.method == "POST" and not secrets.compare_digest(
            request.form.get("token", "").encode(), session["key"].encode()):
        abort(400, "This form has expired. Reload the page and try again.")
    g.space = workspace(session["key"])
    g.source = g.space["source"]
    g.data = project_data() if g.source == "project" else g.space["frame"]
    g.sources = {"saved": "Saved results", "project": "Project retraining"}
    if g.space["filename"]:
        g.sources["upload"] = "Upload · " + g.space["filename"]


@app.after_request
def no_session_cache(response):
    if request.endpoint != "static":
        response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.context_processor
def layout():
    if not hasattr(g, "space"):
        return {}
    return dict(nav=NAV, title=NAV.get(request.endpoint), nodes=NODES,
                names=NAMES, best=BEST, classes=CLASSES, target=TARGET,
                features=FEATURES, active=g.space["active"], sources=g.sources,
                current_file=g.space["filename"] if g.source == "upload" else "Project dataset",
                space=g.space, token=session["key"])


@app.template_filter("percent")
def percent(value, digits=2):
    return f"{value:.{digits}%}"


@app.template_filter("number")
def number(value):
    return f"{value:,}"


def counts(data):
    return data[TARGET].value_counts().reindex(CLASSES, fill_value=0).to_dict()


def get_model(source, name):
    if source == "saved" and name in NAMES:
        return saved_model(name)
    if source in ("project", "upload") and name in g.space[source]:
        return g.space[source][name]["model"]
    raise ValueError("This model is unavailable. Select a saved model or train a new one.")


# Pages and downloads ---------------------------------------------------------
@app.get("/static/<filename>")
def static(filename):
    """Serve the bundled illustration and fonts by name only."""
    if filename not in ASSETS:
        abort(404)
    asset = ASSETS[filename]
    return send_file(BytesIO(asset.read_bytes()), download_name=filename, max_age=3600)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def home():
    number, readings = current_sample()
    node = request.args.get("node", "S1")
    return render_template("index.html", rows=saved_scores(), counts=counts(project_data()),
                           total=len(project_data()), sample=number, readings=readings,
                           node=node if node in NODES else "S1", n_samples=len(test_rows()),
                           histograms=test_histograms())


def current_sample():
    # Row numbers shown to readers start at 1.
    number = request.args.get("sample", 1, type=int)
    if number < 1 or number > len(test_rows()):
        abort(400, "Select a valid project test row.")
    return number, test_rows().iloc[number - 1].to_dict()


@app.route("/dataset", methods=["GET", "POST"])
def dataset():
    if request.method == "POST":
        action = request.form.get("action")
        if action == "upload":
            try:
                file = request.files.get("file")
                frame, removed = read_upload(file)
            except ValueError as exc:
                flash(str(exc), "error")
            else:
                filename = secure_filename(file.filename)[:80] or "readings.csv"
                g.space.update(frame=frame, filename=filename, removed=removed,
                               upload={}, source="upload")
                if g.space["active"][0] == "upload":
                    g.space["active"] = ("saved", BEST)
                flash(f"Loaded {filename}. Saved results are unchanged.", "success")
        elif action == "project" or (action == "existing" and g.space["filename"]):
            g.space["source"] = "project" if action == "project" else "upload"
        elif action == "clear":
            g.space.pop("frame", None)
            g.space.update(upload={}, source="project", filename=None)
            if g.space["active"][0] == "upload":
                g.space["active"] = ("saved", BEST)
        return redirect(url_for("dataset"))
    frame = g.data
    project = g.source == "project"
    problem = training_problem(frame)
    plots = EDA.copy()
    if problem:
        plots.pop("train_test_distribution")
    raw_count = len(read_table(RAW, usecols=[TARGET])) if project else len(frame) + g.space["removed"]
    stats = frame.describe().T.round(4).fillna("—")
    return render_template("index.html", project=project, total=len(frame), counts=counts(frame),
                           before=raw_count, missing=frame.isna().sum().sum(), stats=stats,
                           preview=frame.head(10).round(5).fillna("—"), plots=plots,
                           scaled=scaled_preview().round(4) if project else None, problem=problem)


@app.errorhandler(413)
def too_large(error):
    flash("The upload exceeds the 5 MB request limit.", "error")
    return redirect(url_for("dataset"))


@app.get("/example.csv")
def example():
    frame = project_data().groupby(TARGET).head(12)
    return send_file(BytesIO(frame.to_csv(index=False).encode()), mimetype="text/csv",
                     as_attachment=True, download_name="roomsense-example.csv")


@app.route("/training", methods=["GET", "POST"])
def training():
    problem = training_problem(g.data)
    name = request.form.get("model", g.space["active"][1])
    if name not in NAMES:
        abort(400)
    if request.method == "POST":
        action = request.form.get("action")
        if action == "load":
            saved_model(name)
            g.space["active"] = ("saved", name)
            flash(f"Loaded {name} for prediction. No training was run.", "success")
        elif action == "train":
            if request.form.get("source") != g.source or request.form.get("file") != (g.space["filename"] or ""):
                flash("The dataset changed. Check the current selection and try again.", "error")
            elif problem:
                flash(problem, "error")
            elif not TRAIN_LOCK.acquire(blocking=False):
                flash("A training job is running. Try again when it finishes.", "error")
            else:
                try:
                    runs = g.space[g.source]
                    runs[name] = train(g.data, name)
                    if runs is g.space[g.source]:
                        g.space["active"] = (g.source, name)
                        flash(f"{name} trained and ready for prediction.", "success")
                        return redirect(url_for("evaluation", source=g.source, model=name))
                    flash("The upload was replaced during training. Run again on the new file.", "error")
                except (ValueError, ArithmeticError) as exc:
                    flash(f"Training stopped. {exc}", "error")
                finally:
                    TRAIN_LOCK.release()
        else:
            abort(400)
        return redirect(url_for("training"))
    return render_template("index.html", selected=name, problem=problem, total=len(g.data),
                           split=split_data(g.data)[2:] if not problem else None)


def result_source():
    source = request.args.get("source", "saved")
    if source not in g.sources:
        abort(404)
    return source


@app.get("/evaluation")
def evaluation():
    source = result_source()
    if source == "saved":
        rows = saved_scores()
        split = read_table(DATA / "split_class_distribution.csv")
        sizes = (split.Train.sum(), split.Test.sum())
    else:
        rows = [r["scores"] for r in g.space[source].values()]
        rows.sort(key=lambda row: row["Best F1"], reverse=True)
        sizes = None
        if rows:
            total = len(project_data() if source == "project" else g.space["frame"])
            n_test = g.space[source][rows[0]["Model"]]["matrix"].sum()
            sizes = (total - n_test, n_test)
    selected = request.args.get("model")
    row = next((r for r in rows if r["Model"] == selected), rows[0] if rows else None)
    return render_template("index.html", source=source, rows=rows, row=row, sizes=sizes)


@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    examples = class_examples()
    sample, values = current_sample()
    source, name = g.space["active"]
    label = None
    probabilities = {}
    error = None
    outside = []
    if request.method == "POST":
        values = {key: request.form.get(key, "") for key in FEATURES}
        try:
            source, name = request.form.get("model", "").split("|", 1)
            model = get_model(source, name)
            label, probabilities = predict(model, values)
            g.space["active"] = (source, name)
            frame = g.space["frame"] if source == "upload" else project_data()
            outside = [f for f in FEATURES if not frame[f].min() <= float(values[f]) <= frame[f].max()]
        except ValueError as exc:
            error = str(exc)
    return render_template("index.html", source=source, model=name, values=values, error=error,
                           sample=sample, base_values=test_rows().iloc[sample-1].to_dict(),
                           examples=examples, label=label, probabilities=probabilities,
                           outside=outside)


@app.get("/importance")
def importance():
    source = result_source()
    available = [BEST, "XGBoost"] if source == "saved" else sorted(
        g.space[source], key=lambda name: g.space[source][name]["scores"]["Best F1"], reverse=True)
    name = request.args.get("model")
    if name not in available:
        name = available[0] if available else None
    weights = None
    if source == "saved":
        weights = read_table(MODELS / f"{slug(name)}_importance.csv")
    elif name:
        weights = g.space[source][name]["importance"]
    return render_template("index.html", source=source, available=available, model=name,
                           weights=weights, permutation=name in ("Naive Bayes", "SVM"))


@app.get("/plot/<kind>")
def plot(kind):
    source = result_source()
    name = request.args.get("model")
    if kind in EDA:
        if source == "saved":
            return saved_plot(DATA / f"{kind}.png")
        if source != "upload":
            abort(404)
        frame = g.space["frame"]
        split = None
        if kind == "train_test_distribution":
            if training_problem(frame):
                abort(404)
            split = split_data(frame)[2:]
        with PLOT_LOCK:
            stream = exploration_plot(frame, kind, split)
    elif kind in ("cm", "roc", "importance") and name in NAMES:
        if source == "saved":
            if kind == "importance":
                if name not in (BEST, "XGBoost"):
                    abort(404)
                return saved_plot(MODELS / f"{slug(name)}_importance.png")
            return saved_plot(MODELS / f"{kind}_{name.replace(' ', '_')}.png")
        if name not in g.space[source]:
            abort(404)
        with PLOT_LOCK:
            stream = evaluation_plot(g.space[source][name], kind)
    else:
        abort(404)
    return send_file(stream, mimetype="image/png", download_name=f"{kind}.png")


@app.get("/download-model")
def download_model():
    source = result_source()
    name = request.args.get("model")
    if source == "saved" or name not in g.space[source]:
        abort(404)
    stream = BytesIO()
    joblib.dump(get_model(source, name), stream)
    stream.seek(0)
    return send_file(stream, as_attachment=True, download_name=f"{source}_{slug(name)}.joblib")


@app.get("/about")
def about():
    return render_template("index.html", raw_name=RAW.name, total=len(project_data()))


if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 5000)))
