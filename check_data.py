"""Check the training and test datasets with pandas. Does not train anything.

    venv\\Scripts\\python.exe check_data.py

Exit code 0 means no problems were found; 1 means at least one check failed.
"""

import sys
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
COLUMNS = ["text", "intent", "response"]


def normalise(text):
    """Ignore case, spacing and sentence punctuation, but keep maths symbols."""
    text = text.str.lower().str.replace(r"[?!,:'\"]|\.(?!\d)", "", regex=True)
    return text.str.replace(r"\s+", " ", regex=True).str.strip()


def report(name, bad_rows):
    print(f"[{'FAIL' if len(bad_rows) else ' OK '}] {name}: {len(bad_rows)}")
    if len(bad_rows):
        print(bad_rows.to_string(index=False))
    return len(bad_rows) == 0


def check(name, frame):
    print(f"\n=== {name}: {len(frame)} rows ===")
    if list(frame.columns) != COLUMNS:
        print(f"[FAIL] columns are {list(frame.columns)}, expected {COLUMNS}")
        return False

    blank = frame.isna() | frame.apply(lambda c: c.fillna("").str.strip().eq(""))
    keyed = frame.assign(key=normalise(frame["text"].fillna("")))
    per_text = keyed.groupby("key")["intent"].transform("nunique")
    per_intent = frame.groupby("intent")["response"].transform("nunique")

    results = [
        report("rows with missing values", frame[blank.any(axis=1)]),
        report("exact duplicate rows", frame[frame.duplicated()]),
        report("repeated text", keyed[keyed.duplicated("key", keep=False)]),
        report("same text with conflicting intents", keyed[per_text > 1]),
        report("intents with more than one response", frame[per_intent > 1]),
    ]
    return all(results)


def check_independence(train, test):
    print("\n=== training vs test ===")
    seen = set(normalise(train["text"]))
    merged = pd.concat([train, test])
    per_intent = merged.groupby("intent")["response"].nunique()
    results = [
        report("test text also in training", test[normalise(test["text"]).isin(seen)]),
        report("test intents missing from training",
               test[~test["intent"].isin(train["intent"])]),
        report("intents whose response differs between files",
               per_intent[per_intent > 1].reset_index()),
    ]
    return all(results)


def main():
    train = pd.read_csv(DATA / "training_data.csv", dtype=str)
    test = pd.read_csv(DATA / "test_data.csv", dtype=str)

    results = [check("training_data.csv", train), check("test_data.csv", test)]
    if all(results):
        results.append(check_independence(train, test))

    print("\n=== examples per intent ===")
    counts = pd.DataFrame({
        "train": train["intent"].value_counts(),
        "test": test["intent"].value_counts(),
    })
    print(counts.to_string())

    print("\nRESULT:", "PASSED" if all(results) else "FAILED")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
