"""Grouped cross-validation, calibration, and artifact export for prompt analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from src.features.prepare_prompt_dataset import prepare_prompt_dataset

ROOT = Path(__file__).resolve().parents[2]
HEAD_TARGETS = {
    "domain": "domain",
    "reasoning_need": "reasoning_need",
    "expected_output_length_bucket": "expected_output_length_bucket",
}
N_SPLITS = 5
BOOTSTRAP_REPLICATES = 500
MIN_AUTO_ACCURACY_BY_HEAD = {
    "domain": 0.80,
    "reasoning_need": 0.80,
    "expected_output_length_bucket": 0.70,
}
MIN_AUTO_SAMPLES = 25
RANDOM_STATE = 42


def _make_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=3000,
            lowercase=True,
            sublinear_tf=True,
        )),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ])


def _aligned_probabilities(model: Pipeline, texts: pd.Series, classes: np.ndarray) -> np.ndarray:
    raw = model.predict_proba(texts)
    aligned = np.full((len(texts), len(classes)), 1e-12, dtype=float)
    class_to_index = {label: idx for idx, label in enumerate(classes)}
    for source_idx, label in enumerate(model.classes_):
        if label in class_to_index:
            aligned[:, class_to_index[label]] = raw[:, source_idx]
    return aligned / aligned.sum(axis=1, keepdims=True)


def _cross_validated_probabilities(
    texts: pd.Series,
    labels: np.ndarray,
    groups: np.ndarray,
    classes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if len(np.unique(groups)) < N_SPLITS:
        raise ValueError(f"Need at least {N_SPLITS} independent prompt groups.")

    oof = np.zeros((len(labels), len(classes)), dtype=float)
    majority_predictions = np.empty(len(labels), dtype=object)
    splitter = GroupKFold(n_splits=N_SPLITS)

    for train_idx, test_idx in splitter.split(texts, labels, groups):
        if len(np.unique(labels[train_idx])) < 2:
            raise ValueError("A grouped training fold contains fewer than two target classes.")
        model = _make_model()
        model.fit(texts.iloc[train_idx], labels[train_idx])
        oof[test_idx] = _aligned_probabilities(model, texts.iloc[test_idx], classes)
        majority_predictions[test_idx] = pd.Series(labels[train_idx]).value_counts().idxmax()

    return oof, majority_predictions


def _temperature_scale(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    probs = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0)
    logits = np.log(probs) / max(float(temperature), 1e-6)
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=1, keepdims=True)


def _fit_temperature(probabilities: np.ndarray, labels: np.ndarray, classes: np.ndarray) -> float:
    class_to_index = {label: idx for idx, label in enumerate(classes)}
    target_idx = np.asarray([class_to_index[label] for label in labels], dtype=int)

    def nll(log_temperature: float) -> float:
        calibrated = _temperature_scale(probabilities, float(np.exp(log_temperature)))
        return float(-np.log(np.clip(calibrated[np.arange(len(labels)), target_idx], 1e-12, 1.0)).mean())

    result = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
    if not result.success:
        raise RuntimeError(f"Temperature calibration failed: {result.message}")
    return float(np.exp(result.x))


def _wilson_lower(successes: int, total: int, z: float = 1.96) -> float:
    if total == 0:
        return 0.0
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = proportion + z * z / (2.0 * total)
    margin = z * np.sqrt((proportion * (1.0 - proportion) + z * z / (4.0 * total)) / total)
    return float((center - margin) / denominator)


def _confidence_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
    classes: np.ndarray,
    minimum_accuracy: float,
) -> tuple[float, float, float]:
    confidences = probabilities.max(axis=1)
    predictions = classes[probabilities.argmax(axis=1)]
    best_threshold = 1.01
    best_coverage = 0.0
    best_accuracy = 0.0

    for threshold in np.sort(np.unique(confidences)):
        accepted = confidences >= threshold
        count = int(accepted.sum())
        if count < MIN_AUTO_SAMPLES:
            continue
        correct = int(np.sum(predictions[accepted] == labels[accepted]))
        if _wilson_lower(correct, count) >= minimum_accuracy:
            best_threshold = float(threshold)
            best_coverage = float(count / len(labels))
            best_accuracy = float(correct / count)
            break
    return best_threshold, best_coverage, best_accuracy


def _group_bootstrap_delta(
    labels: np.ndarray,
    predictions: np.ndarray,
    baseline_predictions: np.ndarray,
    groups: np.ndarray,
    classes: np.ndarray,
) -> tuple[float, float]:
    unique_groups = np.unique(groups)
    rows_by_group = {group: np.flatnonzero(groups == group) for group in unique_groups}
    rng = np.random.default_rng(RANDOM_STATE)
    deltas: list[float] = []

    for _ in range(BOOTSTRAP_REPLICATES):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([rows_by_group[group] for group in sampled_groups])
        model_score = f1_score(
            labels[indices], predictions[indices], labels=classes, average="macro", zero_division=0
        )
        baseline_score = f1_score(
            labels[indices],
            baseline_predictions[indices],
            labels=classes,
            average="macro",
            zero_division=0,
        )
        deltas.append(float(model_score - baseline_score))

    lower, upper = np.quantile(deltas, [0.025, 0.975])
    return float(lower), float(upper)


def _calibration_metrics(probabilities: np.ndarray, labels: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    class_to_index = {label: idx for idx, label in enumerate(classes)}
    target_idx = np.asarray([class_to_index[label] for label in labels], dtype=int)
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = (predictions == target_idx).astype(float)
    one_hot = np.eye(len(classes))[target_idx]
    brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    ece = 0.0
    edges = np.linspace(0.0, 1.0, 11)
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (confidences >= lower) & (confidences < upper if upper < 1.0 else confidences <= upper)
        if mask.any():
            ece += float(mask.mean() * abs(correct[mask].mean() - confidences[mask].mean()))
    return {
        "brier_score": brier,
        "expected_calibration_error_10_bins": float(ece),
        "negative_log_likelihood": float(
            -np.log(np.clip(probabilities[np.arange(len(labels)), target_idx], 1e-12, 1.0)).mean()
        ),
    }


def train_prompt_analyzer(
    dataset_path: Path | None = None,
    artifact_path: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    if dataset_path is None:
        dataset = prepare_prompt_dataset()
    else:
        dataset = pd.read_csv(dataset_path)

    required = {"prompt", "prompt_group", *HEAD_TARGETS.values()}
    if missing := required.difference(dataset.columns):
        raise ValueError(f"Prepared prompt data is missing columns: {sorted(missing)}")
    dataset = dataset.dropna(subset=["prompt", "prompt_group"]).reset_index(drop=True)
    texts = dataset["prompt"].astype(str)
    groups = dataset["prompt_group"].astype(str).to_numpy()
    if len(np.unique(groups)) < N_SPLITS:
        raise ValueError("Prompt data has too few independent groups for grouped CV.")

    heads: dict[str, dict[str, Any]] = {}
    report_rows: list[dict[str, Any]] = []
    for head_name, target_column in HEAD_TARGETS.items():
        labels = dataset[target_column].astype(str).to_numpy()
        classes = np.unique(labels)
        oof_raw, baseline = _cross_validated_probabilities(texts, labels, groups, classes)
        oof_pred = classes[oof_raw.argmax(axis=1)]
        model_macro_f1 = float(f1_score(labels, oof_pred, labels=classes, average="macro", zero_division=0))
        baseline_macro_f1 = float(f1_score(labels, baseline, labels=classes, average="macro", zero_division=0))
        model_accuracy = float(accuracy_score(labels, oof_pred))
        baseline_accuracy = float(accuracy_score(labels, baseline))
        ci_low, ci_high = _group_bootstrap_delta(labels, oof_pred, baseline, groups, classes)
        enabled = bool(ci_low > 0.0)

        temperature = _fit_temperature(oof_raw, labels, classes)
        oof_calibrated = _temperature_scale(oof_raw, temperature)
        minimum_accuracy = MIN_AUTO_ACCURACY_BY_HEAD[head_name]
        threshold, selective_coverage, selective_accuracy = _confidence_threshold(
            oof_calibrated, labels, classes, minimum_accuracy
        )
        metrics = _calibration_metrics(oof_calibrated, labels, classes)
        final_model = _make_model()
        final_model.fit(texts, labels)

        heads[head_name] = {
            "enabled": enabled,
            "model": final_model if enabled else None,
            "classes": [str(label) for label in classes],
            "temperature": temperature,
            "confidence_threshold": threshold,
            "minimum_selective_accuracy": minimum_accuracy,
            "metrics": {
                "grouped_oof_macro_f1": model_macro_f1,
                "majority_macro_f1": baseline_macro_f1,
                "group_bootstrap_macro_f1_delta_95ci": [ci_low, ci_high],
                "grouped_oof_accuracy": model_accuracy,
                "majority_accuracy": baseline_accuracy,
                "selective_coverage": selective_coverage,
                "selective_accuracy": selective_accuracy,
                **metrics,
            },
        }
        report_rows.append({
            "head": head_name,
            "n": int(len(labels)),
            "groups": int(len(np.unique(groups))),
            "classes": json.dumps({str(k): int(v) for k, v in pd.Series(labels).value_counts().items()}),
            "grouped_oof_macro_f1": model_macro_f1,
            "majority_macro_f1": baseline_macro_f1,
            "macro_f1_delta_ci_low": ci_low,
            "macro_f1_delta_ci_high": ci_high,
            "grouped_oof_accuracy": model_accuracy,
            "majority_accuracy": baseline_accuracy,
            "temperature": temperature,
            "confidence_threshold": threshold,
            "minimum_selective_accuracy": minimum_accuracy,
            "selective_coverage": selective_coverage,
            "selective_accuracy": selective_accuracy,
            **metrics,
            "enabled": enabled,
        })

    bundle = {
        "format_version": 1,
        "group_column": "prompt_group",
        "group_definition": "casefolded primary_domain; topic-held-out GroupKFold",
        "training_rows": int(len(dataset)),
        "heads": heads,
    }
    output = artifact_path or ROOT / "artifacts" / "prompt_analyzer.joblib"
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output)

    reports = reports_dir or ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report_rows).to_csv(reports / "prompt_analyzer_cv.csv", index=False)
    metadata = {key: value for key, value in bundle.items() if key != "heads"}
    metadata["heads"] = {
        name: {key: value for key, value in head.items() if key != "model"}
        for name, head in heads.items()
    }
    (reports / "prompt_analyzer_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    for name, head in heads.items():
        metrics = head["metrics"]
        print(
            f"{name}: enabled={head['enabled']} "
            f"macro-F1={metrics['grouped_oof_macro_f1']:.3f} "
            f"majority={metrics['majority_macro_f1']:.3f} "
            f"95% delta CI={metrics['group_bootstrap_macro_f1_delta_95ci']}"
        )
    print(f"Saved prompt analyzer to {output}")
    return bundle


if __name__ == "__main__":
    train_prompt_analyzer()
