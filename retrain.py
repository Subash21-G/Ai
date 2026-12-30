"""Retrain G from APPROVED feedback, test the new model, version it, or roll back.

    venv\\Scripts\\python.exe retrain.py                 retrain now
    venv\\Scripts\\python.exe retrain.py --versions      list model versions
    venv\\Scripts\\python.exe retrain.py --rollback v001

The active model is replaced only if every check passes.
"""

import argparse             # command-line options
import contextlib           # hides the repeated cleaning messages
import io                   # a throwaway place for those messages
import hashlib              # fingerprints files to notice changes
import json                 # stores the version list
import os                   # os.replace swaps files safely; environment variables
import shutil               # copies files for backups
import subprocess           # runs the existing test programs
import sys                  # path of the running Python
import tempfile             # a scratch folder for the candidate model
import threading            # a lock, so two retrains cannot run at once
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import joblib                                        # saves and loads models
import pandas as pd                                  # edits the dataset
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from brain import MODEL_FILE, UNKNOWN, Brain
from feedback import FeedbackStore, check_example
from memory import DB_FILE, Memory
from preprocess import DATA_DIR, DATA_FILE, clean, load_data, normalise
from train import UNSUPPORTED, build_pipeline, save_confusion_matrix

PROJECT = Path(__file__).parent
MIN_NEW_INTENT_ROWS = 5          # a brand-new intent needs this many examples
MAX_LOST_REJECTIONS = 1          # how many more unsupported questions may slip through
REGRESSION_TESTS = ["test_memory.py", "test_tools.py", "test_agent.py"]
# Basic sentences every new model must still understand.
CRITICAL = {"hello": "greeting", "bye": "goodbye", "what time is it": "get_time",
            "what is the date today": "get_date", "who created you": "creator",
            "what is python": "knowledge_python", "what is 5 plus 3": "calculate",
            "remember my name is Sam": "memory_save"}
METRICS = ("accuracy", "precision", "recall", "f1")
# Held while model files are being changed (inside one running program).
_LOCK = threading.Lock()
BUSY = "A retrain or rollback is already running. Wait for it to finish."


@dataclass
class Workspace:
    """Where the files live. Tests use a temporary one, so your files stay safe."""
    model_file: Path = MODEL_FILE
    data_file: Path = DATA_FILE
    test_file: Path = DATA_DIR / "test_data.csv"

    @property
    def versions(self):
        return Path(self.model_file).parent / "versions"

    @property
    def registry(self):
        return Path(self.model_file).parent / "registry.json"


def fingerprint(path):
    """A code that changes if the file changes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def read_registry(space):
    """The list of versions and which one is active."""
    if space.registry.exists():
        return json.loads(space.registry.read_text(encoding="utf-8"))
    return {"active": None, "versions": {}}


def write_registry(space, registry):
    space.registry.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def add_version(space, registry, model_file, data_file, note, extra=None):
    """Copy a model and its dataset into models/versions/vNNN (this is the backup)."""
    number = 1 + max((int(name[1:]) for name in registry["versions"]), default=0)
    name = f"v{number:03d}"
    folder = space.versions / name
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_file, folder / "intent_model.joblib")
    shutil.copy2(data_file, folder / "training_data.csv")
    registry["versions"][name] = {
        "created": datetime.now().isoformat(timespec="seconds"), "note": note,
        "model": fingerprint(model_file), "data": fingerprint(data_file), **(extra or {})}
    return name


def save_current(space):
    """Make sure the files in use now are stored as a version before changing them."""
    registry = read_registry(space)
    # With a file missing there is nothing to save; rollback must still be able to run.
    if not (Path(space.model_file).exists() and Path(space.data_file).exists()):
        return registry
    active = registry["versions"].get(registry["active"])
    now = {"model": fingerprint(space.model_file), "data": fingerprint(space.data_file)}
    if not active or any(active[key] != now[key] for key in now):
        note = "original model" if not registry["versions"] else "manual change, saved first"
        registry["active"] = add_version(space, registry, space.model_file,
                                         space.data_file, note)
        write_registry(space, registry)
    return registry


def activate(source, target):
    """Replace a file in one step, so it is never left half-written."""
    temporary = Path(str(target) + ".tmp")
    shutil.copy2(source, temporary)
    os.replace(temporary, target)


def evaluate(model_file, data_file, test):
    """Score a model on the independent test set and on the safety sentences."""
    brain = Brain(model_file=model_file, data_file=data_file)
    truth = test["intent"]
    guesses = brain.model.predict(test["text"].map(normalise))        # model alone
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, guesses, average="macro", zero_division=0)
    answers = test["text"].map(lambda text: brain.predict(text)[0])   # with threshold
    return {
        "accuracy": float(accuracy_score(truth, guesses)), "precision": float(precision),
        "recall": float(recall), "f1": float(f1),
        "right": int((answers == truth).sum()),
        "wrong": int(((answers != truth) & (answers != UNKNOWN)).sum()),
        "refused": int((answers == UNKNOWN).sum()),
        "unsupported_rejected": sum(brain.predict(t)[0] == UNKNOWN for t in UNSUPPORTED),
        "critical_failed": [t for t, intent in CRITICAL.items() if brain.predict(t)[0] != intent],
    }, guesses


def run_regression_tests(model_file, data_file, log, progress=None):
    """Run the existing test programs against the NEW files. Return the failures."""
    environment = {**os.environ, "G_MODEL_FILE": str(model_file), "G_DATA_FILE": str(data_file)}
    failed = []
    for position, script in enumerate(REGRESSION_TESTS):
        if progress:
            progress(0.60 + 0.25 * position / len(REGRESSION_TESTS), f"Running {script}")
        done = subprocess.run([sys.executable, str(PROJECT / script)], cwd=PROJECT,
                              env=environment, capture_output=True, text=True, timeout=600)
        passed = done.returncode == 0
        summary = [line for line in done.stdout.splitlines() if line.startswith("RESULT")]
        log(f"  {script:16} {'passed' if passed else 'FAILED'}  {summary[-1] if summary else ''}")
        if not passed:
            failed.append(script)
            for line in done.stdout.splitlines():
                if line.startswith("[FAIL]"):
                    log("    " + line[:150])
    return failed


def new_rows(store, train, test, log):
    """Approved feedback that is still valid, as (feedback item, response)."""
    accepted, seen = [], []
    for item in store.items("approved"):
        # Check again: the data may have changed since the approval.
        ok, answer = check_example(item["question"], item["correct_intent"],
                                   item["correct_response"], train, test, seen)
        if ok:
            accepted.append((item, answer))
            seen.append((item["question"], item["correct_intent"]))
        else:
            log(f"  skipping #{item['id']}: {answer}")

    known = set(train["intent"])
    counts = pd.Series([item["correct_intent"] for item, _ in accepted], dtype=str).value_counts()
    for intent, count in counts.items():
        if intent not in known and count < MIN_NEW_INTENT_ROWS:
            log(f"  holding back new intent '{intent}': {count} of {MIN_NEW_INTENT_ROWS} examples")
            accepted = [a for a in accepted if a[0]["correct_intent"] != intent]
    # All rows of one new intent must share one response.
    for intent in {a[0]["correct_intent"] for a in accepted} - known:
        if len({response for item, response in accepted if item["correct_intent"] == intent}) > 1:
            log(f"  holding back new intent '{intent}': its examples have different responses")
            accepted = [a for a in accepted if a[0]["correct_intent"] != intent]
    return accepted


def train_on(data, model_file):
    """Fit the same TF-IDF + Logistic Regression pipeline on all rows and save it."""
    with contextlib.redirect_stdout(io.StringIO()):
        prepared = clean(data)
    model = build_pipeline()
    model.fit(prepared["clean_text"], prepared["intent"])
    joblib.dump(model, model_file)


def reasons_to_reject(old, baseline, new, failed_tests):
    """Every rule the new model broke. An empty list means it may be used."""
    reasons = []
    for metric in ("accuracy", "f1"):
        for label, other in (("the active model", old), ("the same data without feedback", baseline)):
            if new[metric] < other[metric] - 1e-9:
                reasons.append(f"{metric} {new[metric]:.3f} is below {label} ({other[metric]:.3f})")
    if new["unsupported_rejected"] < old["unsupported_rejected"] - MAX_LOST_REJECTIONS:
        reasons.append("it answers more unsupported questions than before")
    if new["critical_failed"]:
        reasons.append(f"it fails basic sentences: {new['critical_failed']}")
    if failed_tests:
        reasons.append(f"regression tests failed: {', '.join(failed_tests)}")
    return reasons


def retrain(store, space=None, log=print, run_tests=True, progress=None):
    """The whole procedure. Return (was the model replaced, message).

    `progress(fraction, text)`, if given, is told how far the work has got.
    """
    if not _LOCK.acquire(blocking=False):
        return False, BUSY
    try:
        return _retrain(store, space, log, run_tests, progress or (lambda fraction, text: None))
    finally:
        _LOCK.release()


def _retrain(store, space, log, run_tests, progress):
    space = space or Workspace()
    progress(0.05, "Checking approved feedback")
    train, test = load_data(space.data_file), load_data(space.test_file)
    log("Checking approved feedback...")
    accepted = new_rows(store, train, test, log)
    if not accepted:
        return False, "Nothing to retrain: there is no usable approved feedback."
    test_before = fingerprint(space.test_file)

    progress(0.15, "Saving a backup of the current model")
    registry = save_current(space)                        # backup of model and data
    old_name = registry["active"]
    log(f"Backup ready: version {old_name}")

    added = pd.DataFrame([{"text": item["question"], "intent": item["correct_intent"],
                           "response": response} for item, response in accepted])
    combined = pd.concat([train, added], ignore_index=True)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        data_new, model_new = folder / "training_data.csv", folder / "candidate.joblib"
        combined.to_csv(data_new, index=False, encoding="utf-8")
        log(f"Training on {len(combined)} rows ({len(train)} existing + {len(added)} new)...")
        progress(0.25, f"Training on {len(combined)} rows")
        train_on(combined, model_new)
        progress(0.35, "Training a comparison model without the feedback")
        train_on(train, folder / "baseline.joblib")       # same data, no feedback

        progress(0.45, "Testing on the independent test set")
        old, old_guesses = evaluate(space.model_file, space.data_file, test)
        baseline, _ = evaluate(folder / "baseline.joblib", space.data_file, test)
        new, new_guesses = evaluate(model_new, data_new, test)

        log(f"\nIndependent test set ({len(test)} rows)")
        log(f"{'':22}{'active':>9}{'no feedback':>13}{'new':>9}")
        for metric in METRICS:
            log(f"{metric:22}{old[metric]:>9.3f}{baseline[metric]:>13.3f}{new[metric]:>9.3f}")
        for metric in ("right", "wrong", "refused", "unsupported_rejected"):
            log(f"{metric:22}{old[metric]:>9}{baseline[metric]:>13}{new[metric]:>9}")

        failed = []
        if run_tests:
            log("\nRegression tests with the new model:")
            failed = run_regression_tests(model_new, data_new, log, progress)
        reasons = reasons_to_reject(old, baseline, new, failed)

        # Keep the confusion matrices whether or not the model is accepted.
        progress(0.88, "Drawing the confusion matrices")
        labels = sorted(set(combined["intent"]) | set(test["intent"]))
        matrix_folder = Path(space.model_file).parent
        for name, guesses in (("old", old_guesses), ("new", new_guesses)):
            save_confusion_matrix(test["intent"], guesses, labels,
                                  matrix_folder / f"confusion_{name}.png",
                                  f"G: {name} model on the test set")
        if fingerprint(space.test_file) != test_before:
            reasons.append("the test file changed during retraining")

        progress(0.95, "Deciding whether to use the new model")
        if reasons:
            message = (f"New model REJECTED. {old_name} stays active and training_data.csv "
                       "is unchanged.\n  - " + "\n  - ".join(reasons))
            log("\n" + message)
            return False, message

        registry = read_registry(space)
        name = add_version(space, registry, model_new, data_new, f"+{len(added)} feedback rows",
                           {"metrics": {m: new[m] for m in METRICS},
                            "trained": datetime.now().isoformat(timespec="seconds"),
                            "feedback_ids": [item["id"] for item, _ in accepted]})
        activate(data_new, space.data_file)
        activate(model_new, space.model_file)
        registry["active"] = name
        write_registry(space, registry)

    for item, _ in accepted:
        store.set_status(item["id"], "used", name)
    message = (f"New model {name} is active (test accuracy {old['accuracy']:.3f} -> "
               f"{new['accuracy']:.3f}). To undo: model rollback {old_name}")
    log("\n" + message)
    return True, message


def rollback(store, space=None, target=None):
    """Put an earlier model and its dataset back."""
    if not _LOCK.acquire(blocking=False):
        return False, BUSY
    try:
        return _rollback(store, space, target)
    finally:
        _LOCK.release()


def _rollback(store, space, target):
    space = space or Workspace()
    if not space.registry.exists():
        return False, "There are no saved versions yet."
    registry = save_current(space)                       # never lose what is in use now
    active = registry["active"]
    if target is None:                                   # default: the one before the active
        earlier = sorted(v for v in registry["versions"] if v < active)
        if not earlier:
            return False, "There is no earlier version."
        target = earlier[-1]
    if target not in registry["versions"]:
        return False, f"There is no version {target}."
    folder = space.versions / target
    saved = registry["versions"][target]
    if (fingerprint(folder / "intent_model.joblib") != saved["model"]
            or fingerprint(folder / "training_data.csv") != saved["data"]):
        return False, f"Version {target} has been altered on disk, so it was not restored."
    activate(folder / "training_data.csv", space.data_file)
    activate(folder / "intent_model.joblib", space.model_file)
    registry["active"] = target
    write_registry(space, registry)
    # Feedback that is no longer in the data becomes 'approved' again.
    present = set(load_data(space.data_file)["text"])
    for item in store.items("used"):
        if item["question"] not in present:
            store.set_status(item["id"], "approved")
    return True, f"Rolled back to {target}. Reject any bad feedback before you retrain again."


def active_model(space=None):
    """Which version is in use and when it was trained."""
    space = space or Workspace()
    registry = read_registry(space)
    # train.py writes the training time of the first model into metrics.json.
    metrics_file = Path(space.model_file).parent / "metrics.json"
    first_trained = None
    if metrics_file.exists():
        first_trained = json.loads(metrics_file.read_text(encoding="utf-8")).get("trained_at")

    entry = registry["versions"].get(registry["active"])
    if not Path(space.model_file).exists():
        return {"version": "missing", "trained": None, "changed": False}
    if not entry:
        return {"version": "original", "trained": first_trained, "changed": False}
    trained = entry.get("trained")
    if not trained:
        trained = first_trained if entry["note"] == "original model" else entry["created"]
    return {"version": registry["active"], "trained": trained,
            "changed": fingerprint(space.model_file) != entry["model"]}


def detailed_evaluation(space=None):
    """Measure the ACTIVE model on the independent test set, with the details."""
    space = space or Workspace()
    train, test = load_data(space.data_file), load_data(space.test_file)
    totals, guesses = evaluate(space.model_file, space.data_file, test)
    truth = list(test["intent"])
    guesses = [str(guess) for guess in guesses]
    labels = sorted(set(truth) | set(guesses))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, guesses, labels=labels, average=None, zero_division=0)
    # Test sentences that look the same as a training sentence after cleaning.
    seen = set(train["text"].map(normalise))
    return {
        **totals,
        "test_rows": len(test),
        "unsupported_total": len(UNSUPPORTED),
        "labels": labels,
        "per_intent": [{"intent": label, "precision": float(p), "recall": float(r),
                        "f1": float(f), "test rows": int(n)}
                       for label, p, r, f, n in zip(labels, precision, recall, f1, support)],
        "matrix": confusion_matrix(truth, guesses, labels=labels).tolist(),
        "mistakes": [{"sentence": text, "true intent": true, "model said": guess}
                     for text, true, guess in zip(test["text"], truth, guesses) if true != guess],
        "overlap": [text for text in test["text"] if normalise(text) in seen],
    }


def describe_versions(space=None):
    """A readable list of versions."""
    registry = read_registry(space or Workspace())
    if not registry["versions"]:
        return "No versions yet. The first 'retrain' saves the current model as v001."
    lines = []
    for name, info in sorted(registry["versions"].items()):
        score = info.get("metrics", {}).get("accuracy")
        mark = "*" if name == registry["active"] else " "
        lines.append(f"{mark} {name}  {info['created']}  {info['note']}"
                     + (f"  test accuracy {score:.3f}" if score else ""))
    return "\n".join(lines) + "\n(* = active)"


def main():
    parser = argparse.ArgumentParser(description="Retrain G from approved feedback.")
    parser.add_argument("--versions", action="store_true", help="list model versions")
    parser.add_argument("--rollback", nargs="?", const="", help="restore an earlier version")
    parser.add_argument("--db", default=DB_FILE, help="database holding the feedback")
    args = parser.parse_args()
    if args.versions:
        print(describe_versions())
        return 0
    store = FeedbackStore(Memory(args.db))
    if args.rollback is not None:
        ok, message = rollback(store, target=args.rollback or None)
        print(message)
        return 0 if ok else 1
    ok, message = retrain(store)
    if not ok:
        print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
