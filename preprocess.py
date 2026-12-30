"""Prepare G's training data for learning. This file does NOT train a model.

    venv\\Scripts\\python.exe preprocess.py

train.py and brain.py can import from this file, so that text is always cleaned
in exactly the same way during training and during chat.
"""

# 'os' reads the G_DATA_FILE setting used during retraining.
import os
# 're' finds and replaces text patterns; we use it to clean sentences.
import re
# 'unicodedata' turns look-alike characters (such as full-width letters) into normal ones.
import unicodedata
# 'Path' builds file paths that work on any operating system.
from pathlib import Path

# pandas reads the CSV file into a table and lets us check it.
import pandas as pd
# TfidfVectorizer turns sentences into numbers.
from sklearn.feature_extraction.text import TfidfVectorizer
# train_test_split divides the rows into a training part and a validation part.
from sklearn.model_selection import train_test_split
# FeatureUnion joins two sets of numbers (word-based and letter-based) side by side.
from sklearn.pipeline import FeatureUnion

# Find the CSV relative to this file, so the script works from any folder.
DATA_DIR = Path(__file__).parent / "data"
# retrain.py sets G_DATA_FILE so that tests can try a new dataset before it is accepted.
DATA_FILE = Path(os.environ.get("G_DATA_FILE") or DATA_DIR / "training_data.csv")
# The three columns the CSV must have; named once so we do not repeat them.
COLUMNS = ["text", "intent", "response"]
# A fixed random seed makes the split identical on every run, so results can be compared.
SEED = 42


# ---------------------------------------------------------------- 1. Load
def load_data(path=DATA_FILE):
    # Read every column as text; UTF-8 keeps any non-English characters intact.
    data = pd.read_csv(path, dtype=str, encoding="utf-8")
    # Set subtraction lists any required column that the file does not have.
    absent = set(COLUMNS) - set(data.columns)
    # An empty set counts as False, so this runs only when something is absent.
    if absent:
        # Stop with a clear message instead of failing later in a confusing way.
        raise ValueError(f"CSV is missing columns: {sorted(absent)}")
    # Hand the table back to the caller.
    return data


# ---------------------------------------------------------------- 3. Normalise
def normalise(text):
    """Make different ways of typing the same thing look the same."""
    # NFKC converts stylised or full-width characters to their ordinary form.
    text = unicodedata.normalize("NFKC", text)
    # Lowercase, so "Hello", "HELLO" and "hello" are one word.
    text = text.lower()
    # Delete straight and curly apostrophes, so "what's" and "whats" match.
    text = re.sub(r"['\u2019]", "", text)
    # Replace sentence punctuation with a space; a dot before a digit (3.5) is kept.
    text = re.sub(r'[?!,;:"\u201c\u201d]|\.(?!\d)', " ", text)
    # Put spaces around maths symbols, so "45*3" and "45 * 3" give the same words.
    text = re.sub(r"([+\-*/%^()=\u00d7\u00f7])", r" \1 ", text)
    # Replace every number with "num": the intent is "calculate" whichever numbers are used.
    text = re.sub(r"\d*\.?\d+", " num ", text)
    # split() cuts at any run of spaces, tabs or newlines; join() puts single spaces back.
    return " ".join(text.split())


# ---------------------------------------------------------------- 2. Check and clean
def clean(data):
    # Work on a copy, so the caller's original table is not changed.
    data = data.copy()
    # Remove spaces at the start and end of every cell.
    data[COLUMNS] = data[COLUMNS].apply(lambda column: column.str.strip())
    # Mark rows where any cell is empty: either not present (NaN) or a blank string.
    missing = (data[COLUMNS].isna() | data[COLUMNS].eq("")).any(axis=1)
    # Report how many such rows there are.
    print(f"Rows with missing values        : {missing.sum()}")
    # '~' means "not": keep only the complete rows.
    data = data[~missing].copy()

    # Mark rows that repeat an earlier row in all three columns.
    exact = data.duplicated(subset=COLUMNS)
    # Report the number of exact copies.
    print(f"Exact duplicate rows            : {exact.sum()}")
    # Keep the first of each and drop the copies, so no sentence counts twice.
    data = data[~exact].copy()

    # Add the cleaned sentence as a new column by running normalise() on each row.
    data["clean_text"] = data["text"].map(normalise)
    # A row such as "???" becomes empty after cleaning and teaches nothing.
    data = data[data["clean_text"].ne("")]

    # For each cleaned sentence, count how many different intents it has been given.
    intents_per_text = data.groupby("clean_text")["intent"].transform("nunique")
    # More than one intent for the same sentence is a contradiction.
    conflicts = data[intents_per_text > 1]
    # Report the number of contradicting rows.
    print(f"Rows with conflicting labels    : {len(conflicts)}")
    # Only a person can decide which label is right, so do not guess.
    if len(conflicts):
        # Stop and show the rows that need fixing.
        raise ValueError("Fix these rows:\n" + conflicts[COLUMNS].to_string())

    # Sentences that are identical after cleaning look identical to the model.
    repeated = data.duplicated(subset="clean_text")
    # Report how many there are.
    print(f"Duplicates after normalising    : {repeated.sum()}")
    # Drop them, so one copy cannot be in training and another in validation.
    data = data[~repeated]
    # reset_index renumbers the rows 0, 1, 2... after the removals.
    return data.reset_index(drop=True)


# ---------------------------------------------------------------- 4 and 5. X, y and split
def split(data):
    # X is the input the model reads: the cleaned sentences.
    X = data["clean_text"]
    # y is the answer it must learn to predict: the intent labels.
    y = data["intent"]
    # Return four parts: training and validation sentences, then their labels.
    return train_test_split(
        # The inputs and labels are shuffled together, so each pair stays matched.
        X, y,
        # 0.2 puts 20% of rows in validation and leaves 80% for training.
        test_size=0.2,
        # Stratify keeps the share of each intent about the same in both parts.
        stratify=y,
        # The seed fixes the shuffle.
        random_state=SEED,
    )


# ---------------------------------------------------------------- 6. TF-IDF
def build_vectorizer():
    """Return a new, unfitted vectorizer for English and Tanglish."""
    # The first vectorizer looks at whole words.
    words = TfidfVectorizer(
        # Build features from words.
        analyzer="word",
        # A word is any run of non-space characters, so "+", "*" and "i" are kept.
        token_pattern=r"\S+",
        # Use single words and pairs of neighbouring words ("your name").
        ngram_range=(1, 2),
        # normalise() has already lowercased the text.
        lowercase=False,
        # Use 1 + log(count), so a repeated word does not dominate.
        sublinear_tf=True,
    )
    # The second vectorizer looks at short runs of letters inside each word.
    letters = TfidfVectorizer(
        # "char_wb" takes letter groups without crossing from one word into the next.
        analyzer="char_wb",
        # Groups of 2 to 4 letters let "epdi" and "eppadi" share some features.
        ngram_range=(2, 4),
        # normalise() has already lowercased the text.
        lowercase=False,
        # Same damping of repeated items as above.
        sublinear_tf=True,
    )
    # Join both results; feature names get the prefix "word__" or "char__".
    return FeatureUnion([("word", words), ("char", letters)])


# ---------------------------------------------------------------- 7. Fit on training only
def prepare():
    # Load the file, then check and clean it.
    data = clean(load_data())
    # Divide into the four parts BEFORE any vocabulary is learned.
    X_train, X_val, y_train, y_val = split(data)
    # Create an empty vectorizer.
    vectorizer = build_vectorizer()
    # fit_transform LEARNS the vocabulary and word rarity from training data, then converts it.
    train_matrix = vectorizer.fit_transform(X_train)
    # transform only converts; validation data teaches the vectorizer nothing (no leakage).
    val_matrix = vectorizer.transform(X_val)
    # Return everything train.py will need.
    return X_train, X_val, y_train, y_val, vectorizer, train_matrix, val_matrix


# ---------------------------------------------------------------- 8. Display
# Print one sentence as numbers; 'top' limits how many features of each kind are listed.
def show_features(vectorizer, text, top=6):
    # Clean the sentence the same way the training data was cleaned.
    cleaned = normalise(text)
    # The vectorizer expects a list, so wrap the one sentence; the result is one row.
    row = vectorizer.transform([cleaned])
    # Get the name of every column, in column order.
    names = vectorizer.get_feature_names_out()
    # The row stores only non-zero cells: pair each value with its name, largest first.
    cells = sorted(zip(row.data, names[row.indices]), reverse=True)
    # Show the sentence before and after cleaning.
    print(f"\nText     : {text!r}\nCleaned  : {cleaned!r}")
    # Show how few of all the columns are used.
    print(f"Non-zero : {row.nnz} of {row.shape[1]} features")
    # Show word features and letter features separately.
    for prefix in ("word__", "char__"):
        # Keep the cells of this kind and cut off the prefix; repr shows any spaces.
        found = [(name[len(prefix):], value) for value, name in cells if name.startswith(prefix)]
        # Print the largest few as name=value.
        shown = ", ".join(f"{name!r}={value:.3f}" for name, value in found[:top])
        # Say "none" when the sentence shares nothing of this kind with the training data.
        print(f"  {prefix[:4]} features ({len(found)}): {shown or 'none'}")


# The demonstration: prepare the data, then print what the model would receive.
def main():
    # Run all the steps and collect the results.
    X_train, X_val, y_train, y_val, vectorizer, train_matrix, val_matrix = prepare()
    # Show the sizes of the two parts.
    print(f"\nTraining rows: {len(X_train)}   Validation rows: {len(X_val)}")
    # A matrix shape is (number of sentences, number of features).
    print(f"Training matrix: {train_matrix.shape}   Validation matrix: {val_matrix.shape}")
    # Count each intent in both parts, to confirm the split is stratified.
    counts = pd.DataFrame({"train": y_train.value_counts(), "validation": y_val.value_counts()})
    # Print the table of counts.
    print(counts.to_string())

    # Collect every word seen in the training sentences.
    train_words = set(" ".join(X_train).split())
    # Find words that occur in validation sentences only.
    unseen = sorted(set(" ".join(X_val).split()) - train_words)
    # The first item in the union is the word vectorizer; get its learned vocabulary.
    vocabulary = vectorizer.transformer_list[0][1].vocabulary_
    # Any validation-only word found in the vocabulary would mean data leaked.
    leaked = [word for word in unseen if word in vocabulary]
    # Report the result of the leakage check.
    print(f"\nWords only in validation: {len(unseen)}, e.g. {unseen[:6]}")
    # This should be zero.
    print(f"Of those, found in the vocabulary (leakage): {len(leaked)}")

    # One training sentence, one with maths, and two Tanglish sentences.
    for sample in ["What is your name?", "45*3", "enna time aachu?", "un peru enna?"]:
        # Show each one as numbers.
        show_features(vectorizer, sample)


# Run main() only when this file is executed directly, not when train.py imports it.
if __name__ == "__main__":
    # Start the program.
    main()
