"""Clasificación de incendios forestales con el dataset Algerian Forest Fires (UCI 547).

El script:
  1. baja el dataset original a data/raw/ si no está,
  2. lo limpia (el CSV crudo viene roto, ver README),
  3. entrena un baseline tonto, una regresión logística y un random forest
     con la misma partición y la misma semilla,
  4. guarda métricas, matriz de confusión e importancia de variables en reports/.

Uso:  python src/train.py
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = BASE_DIR / "data" / "raw" / "Algerian_forest_fires_dataset_UPDATE.csv"
REPORTS_DIR = BASE_DIR / "reports"
URL = "https://archive.ics.uci.edu/static/public/547/algerian+forest+fires+dataset.zip"
ZIP_MEMBER = "Algerian_forest_fires_dataset_UPDATE.csv"

COLUMNS = [
    "region",
    "day",
    "month",
    "year",
    "temperature",
    "rh",
    "ws",
    "rain",
    "ffmc",
    "dmc",
    "dc",
    "isi",
    "bui",
    "fwi",
    "classes",
]
NUMERIC = ["temperature", "rh", "ws", "rain", "ffmc", "dmc", "dc", "isi", "bui", "fwi"]
FEATURES = NUMERIC  # day/month/year quedan afuera: son identificadores de fecha
TARGET = "fire"
SCORING = {
    "accuracy": "accuracy",
    "f1_fuego": "f1",
    "recall_fuego": "recall",
    "roc_auc": "roc_auc",
}


def download_raw(dest: Path = RAW_PATH) -> None:
    """Baja el zip de UCI y extrae el CSV si todavía no está en data/raw/."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as response:
        blob = response.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        dest.write_bytes(zf.read(ZIP_MEMBER))


def clean(raw_text: str) -> pd.DataFrame:
    """Convierte el CSV crudo en una tabla usable.

    El archivo original trae, además de los datos:
      * dos filas de título de región ("Bejaia Region Dataset",
        "Sidi-Bel Abbes Region Dataset"),
      * líneas en blanco,
      * el encabezado repetido antes de la segunda región,
      * la fila del 14/07/2012 con "14.6 9" en lugar de "14.6,9"
        (el separador se perdió y quedaron dos valores pegados),
      * espacios sobrantes en los nombres de columna y en los valores
        (por ejemplo "not fire    ").
    """
    rows = []
    region = None
    for number, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        lowered = stripped.lower()
        if lowered.startswith("bejaia"):
            region = "Bejaia"
            continue
        if lowered.startswith("sidi"):
            region = "Sidi-Bel Abbes"
            continue
        if lowered.startswith("day,"):
            continue  # encabezado (aparece dos veces)
        fixed = stripped.replace("14.6 9", "14.6,9")
        parts = [part.strip() for part in fixed.split(",")]
        if len(parts) != len(COLUMNS) - 1:
            raise ValueError(f"Línea {number} con {len(parts)} campos: {stripped!r}")
        rows.append([region, *parts])

    df = pd.DataFrame(rows, columns=COLUMNS)
    df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric)  # falla fuerte si queda algo raro
    df["classes"] = df["classes"].str.strip().str.lower()
    df[TARGET] = df["classes"].map({"fire": 1, "not fire": 0})
    if df[TARGET].isna().any():
        raise ValueError(f"Clases inesperadas: {df['classes'].unique()}")
    return df


def check(df: pd.DataFrame) -> None:
    """Chequeos de integridad: si el dataset cambia, quiero enterarme."""
    assert len(df) == 244, f"filas: {len(df)}"
    counts = df[TARGET].value_counts()
    assert counts.get(1) == 138 and counts.get(0) == 106, counts.to_dict()
    assert not df.isna().any().any(), "quedaron nulos"
    assert set(df["region"]) == {"Bejaia", "Sidi-Bel Abbes"}


def build_models() -> dict[str, object]:
    return {
        "Baseline (clase mayoritaria)": DummyClassifier(strategy="most_frequent"),
        "Regresión logística": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]
        ),
        "Random forest": RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE),
    }


def holdout_metrics(model, x_train, x_test, y_train, y_test) -> dict[str, float]:
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_fuego": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
        "recall_fuego": recall_score(y_test, y_pred, pos_label=1),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


def fmt(value: float) -> str:
    return f"{value:.3f}"


def main() -> None:
    download_raw()
    df = clean(RAW_PATH.read_text(encoding="utf-8"))
    check(df)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(REPORTS_DIR / "dataset_limpio.csv", index=False)

    x = df[FEATURES]
    y = df[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()

    cv_rows = []
    holdout_rows = []
    fitted = {}
    for name, model in models.items():
        scores = cross_validate(model, x_train, y_train, cv=cv, scoring=SCORING, n_jobs=1)
        cv_rows.append(
            {
                "modelo": name,
                **{
                    key: f"{scores['test_' + key].mean():.3f} ± {scores['test_' + key].std():.3f}"
                    for key in SCORING
                },
            }
        )
        fitted[name] = model
        holdout_rows.append({"modelo": name, **holdout_metrics(model, x_train, x_test, y_train, y_test)})

    cv_df = pd.DataFrame(cv_rows)
    holdout_df = pd.DataFrame(holdout_rows)

    # Matriz de confusión de los tres modelos sobre el holdout
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (name, model) in zip(axes, fitted.items()):
        ConfusionMatrixDisplay(
            confusion_matrix(y_test, model.predict(x_test)),
            display_labels=["no fuego", "fuego"],
        ).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name, fontsize=10)
    fig.suptitle("Matriz de confusión sobre el holdout (20%)", fontsize=11)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Importancia de variables del random forest
    forest = fitted["Random forest"]
    importances = (
        pd.Series(forest.feature_importances_, index=FEATURES).sort_values(ascending=True)
    )
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    importances.plot.barh(ax=ax, color="#2f6f4f")
    ax.set_xlabel("importancia (impureza media)")
    ax.set_title("Random forest: importancia de variables")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # Consola + reports/resultados.txt
    header = [
        "Dataset: Algerian Forest Fires (UCI 547)",
        f"Registros: {len(df)} (fuego {int((y == 1).sum())}, no fuego {int((y == 0).sum())})",
        f"Particiones: holdout 80/20 estratificado, semilla {RANDOM_STATE}; "
        "validación cruzada de 5 folds estratificados sobre el 80% de entrenamiento",
        f"Holdout: {len(x_train)} de entrenamiento / {len(x_test)} de test",
        "",
        "Validación cruzada (media ± desvío entre folds, sobre el 80% de entrenamiento)",
        cv_df.to_string(index=False),
        "",
        "Holdout (20% nunca visto en CV ni en el ajuste)",
        holdout_df.round(3).to_string(index=False),
        "",
        "Importancia de variables (random forest)",
        importances.sort_values(ascending=False).round(3).to_string(),
        "",
    ]
    text = "\n".join(header)
    (REPORTS_DIR / "resultados.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
