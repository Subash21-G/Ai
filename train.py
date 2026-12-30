"""Train G's intent classifier, measure it, and save the results to models/.

    venv\\Scripts\\python.exe train.py

Writes:
    models/intent_model.joblib    the complete trained pipeline
    models/metrics.json           the measured scores
    models/confusion_matrix.png   which intents get mixed up on validation data
"""

import json
import sys
from datetime import datetime

import joblib
import matplotlib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.pipeline import Pipeline

from brain import CONFIDENCE_THRESHOLD, MODEL_FILE
from preprocess import build_vectorizer, clean, load_data, normalise, split

# "Agg" draws straight to a file, so no window needs to open.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)

METRICS_FILE = MODEL_FILE.parent / "metrics.json"
MATRIX_FILE = MODEL_FILE.parent / "confusion_matrix.png"

# Questions G has no intent for. They are never used for training; they only
# show how well the confidence threshold rejects things G cannot answer.
UNSUPPORTED = [
    "what is the capital of france",
    "book a flight to delhi",
    "who won the cricket match",
    "play some music",
    "send an email to my boss",
    "how do I cook rice",
    "what is the price of gold",
    "asdfgh qwerty zxcv",
]


def build_pipeline():
    """A pipeline runs its steps in order: text -> numbers -> intent."""
    return Pipeline([
        # Step 1: the word and letter TfidfVectorizers from preprocess.py.
        ("tfidf", build_vectorizer()),
        # Step 2: learns which features point to which intent.
        ("classifier", LogisticRegression(
            alpha=0.1,                # lower alpha = fits the examples more closely
            class_weight="balanced",  # intents with fewer examples still count fairly
            max_iter=1000,            # enough steps for the training to finish
        )),
    ])


def measure_thresholds(model, X_val, y_val):
    """Show what each confidence threshold would accept and reject."""
    probabilities = model.predict_proba(X_val)
    confidence = probabilities.max(axis=1)
    correct = model.classes_[probabilities.argmax(axis=1)] == y_val.to_numpy()

    unsupported = [normalise(text) for text in UNSUPPORTED]
    unsupported_confidence = model.predict_proba(unsupported).max(axis=1)

    rows = []
    print("\nthreshold  answered  correct-when-answered  unsupported-rejected")
    for threshold in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]:
        answered = confidence >= threshold
        right = float(correct[answered].mean()) if answered.any() else None
        rejected = int((unsupported_confidence < threshold).sum())
        rows.append({
            "threshold": threshold,
            "answered": float(answered.mean()),
            "correct_when_answered": right,
            "unsupported_rejected": rejected,
            "unsupported_total": len(UNSUPPORTED),
        })
        shown = "-" if right is None else f"{right:.0%}"
        mark = "  <- current" if threshold == CONFIDENCE_THRESHOLD else ""
        print(f"{threshold:^9.2f}  {answered.mean():^8.0%}  {shown:^21}  "
              f"{rejected} of {len(UNSUPPORTED)}{mark}")
    return rows


def save_confusion_matrix(y_true, y_pred, labels, path=MATRIX_FILE,
                          title="G intent classifier: validation data"):
    """Rows are the true intent, columns are what the model answered."""
    figure, axis = plt.subplots(figsize=(12, 11))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=labels, ax=axis,
        cmap="Blues", xticks_rotation=90, colorbar=False,
    )
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def main():
    # After the first retrain the model is versioned; do not overwrite it by accident.
    if (MODEL_FILE.parent / "registry.json").exists() and "--force" not in sys.argv:
        raise SystemExit("Models are versioned now. Use retrain.py (or train.py --force).")
    # Reuse the same loading, cleaning and 80/20 split as preprocess.py.
    data = clean(load_data())
    X_train, X_val, y_train, y_val = split(data)

    model = build_pipeline()
    # fit() learns from the training rows only.
    model.fit(X_train, y_train)

    # predict() on rows the model has never seen shows how well it learned.
    predictions = model.predict(X_val)
    train_accuracy = float(model.score(X_train, y_train))
    report = classification_report(y_val, predictions, output_dict=True, zero_division=0)
    print(f"\nTraining rows: {len(X_train)}   Validation rows: {len(X_val)}")
    print(f"Training accuracy  : {train_accuracy:.4f}")
    print(f"Validation accuracy: {report['accuracy']:.4f}\n")
    print(classification_report(y_val, predictions, digits=3, zero_division=0))

    print("Validation mistakes (true -> predicted):")
    for text, true, predicted in zip(X_val, y_val, predictions):
        if true != predicted:
            print(f"  {text!r}: {true} -> {predicted}")

    thresholds = measure_thresholds(model, X_val, y_val)

    MODEL_FILE.parent.mkdir(exist_ok=True)
    save_confusion_matrix(y_val, predictions, model.classes_)
    joblib.dump(model, MODEL_FILE)

    # Load the file back and check it gives exactly the same probabilities.
    reloaded = joblib.load(MODEL_FILE)
    if not np.allclose(reloaded.predict_proba(X_val), model.predict_proba(X_val)):
        raise RuntimeError("The saved model does not match the trained model.")

    metrics = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "scikit_learn_version": sklearn.__version__,
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        "intents": len(model.classes_),
        "training_accuracy": train_accuracy,
        "validation_accuracy": report["accuracy"],
        "validation_macro_avg": report["macro avg"],
        "validation_weighted_avg": report["weighted avg"],
        "validation_per_intent": {name: report[name] for name in model.classes_},
        "confidence_thresholds": thresholds,
    }
    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nSaved and reload-checked: {MODEL_FILE}")
    print(f"Saved: {METRICS_FILE}")
    print(f"Saved: {MATRIX_FILE}")


if __name__ == "__main__":
    main()
