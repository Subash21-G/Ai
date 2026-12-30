"""G's brain: load the trained model, work out the intent and pick a response.

This file only LOADS the model. It never trains or changes it.

    venv\\Scripts\\python.exe test_brain.py      (the full testing interface)
"""

import argparse                 # reads options such as --threshold from the command line
import difflib                  # built into Python; finds words that are spelt alike
import os                       # reads the G_MODEL_FILE setting used during retraining
from pathlib import Path        # builds file paths that work on any computer

import joblib                   # loads the saved model file

from preprocess import DATA_FILE, load_data, normalise   # same loading/cleaning as training

# Where train.py saves the model and where the brain loads it from.
MODEL_FILE = Path(os.environ.get("G_MODEL_FILE")
                  or Path(__file__).parent / "models" / "intent_model.joblib")

# Below this confidence G says it does not know. Raise it to make G more cautious.
CONFIDENCE_THRESHOLD = 0.30

# How alike two words must be (0 to 1) before a misspelling is corrected.
SPELLING_CUTOFF = 0.8

# Shorter words are never corrected, because too many short words look alike.
SPELLING_MIN_LENGTH = 4

# Put your name here. It replaces {creator_name} in the creator response.
CREATOR_NAME = "my developer"

# The intent returned for a rejected message.
UNKNOWN = "unknown"


class Brain:
    """Holds the loaded model so that it is read from disk only once."""

    def __init__(self, threshold=CONFIDENCE_THRESHOLD, model_file=MODEL_FILE, memory=None,
                 tools=None, data_file=DATA_FILE, loader=None):
        """Check the settings, load the model and collect what predict() needs."""
        # How the model file is read. The web app passes a cached reader.
        self.loader = loader or joblib.load
        # A Memory object from memory.py, used to answer "memory_recall".
        self.memory = memory
        # A ToolBox object from tools.py, used for intents such as "tool:get_time".
        self.tools = tools
        # A probability is always between 0 and 1, so the threshold must be too.
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        # Give a helpful message if training has not been run.
        if not Path(model_file).exists():
            raise FileNotFoundError(f"No trained model at {model_file}. Run train.py first.")
        self.threshold = threshold
        self.model_file, self.data_file = Path(model_file), Path(data_file)
        self.load()

    def load(self):
        """Read the model and responses; called again after retraining."""
        # Loading a joblib file can run code, so only load a model you trained yourself.
        self.model = self.loader(self.model_file)

        # The first part of the "tfidf" step is the word vectorizer.
        word_vectorizer = self.model.named_steps["tfidf"].transformer_list[0][1]
        # The single words the model knows (entries with a space are word pairs).
        self.words = sorted(w for w in word_vectorizer.vocabulary_ if " " not in w)

        # The CSV says which response belongs to each intent.
        data = load_data(self.data_file).dropna(subset=["intent", "response"])
        # zip pairs each intent with its response; dict makes a lookup table.
        self.responses = dict(zip(data["intent"], data["response"]))

    def correct_spelling(self, cleaned):
        """Swap each unfamiliar word for a very similar word the model knows."""
        result = []
        for word in cleaned.split():
            # Only touch words that are long enough and not already known.
            if len(word) >= SPELLING_MIN_LENGTH and word not in self.words:
                # Returns a list holding the closest known word, or an empty list.
                match = difflib.get_close_matches(word, self.words, n=1,
                                                  cutoff=SPELLING_CUTOFF)
                if match:
                    word = match[0]
            result.append(word)
        # Put the words back together into one sentence.
        return " ".join(result)

    def score(self, cleaned):
        """Ask the model about cleaned text; return intents from most to least likely."""
        # One probability for every intent; [0] picks the row for our one message.
        probabilities = self.model.predict_proba([cleaned])[0]
        # classes_ holds the intent names in the same order as the probabilities.
        pairs = zip(self.model.classes_, probabilities)
        # Sort by probability, largest first, and use ordinary Python text and numbers.
        return sorted(((str(i), float(p)) for i, p in pairs),
                      key=lambda pair: pair[1], reverse=True)

    def rank(self, text):
        """Return the text the model read, and its ranked guesses for that text."""
        # Clean the message exactly as the training data was cleaned.
        cleaned = normalise(text)
        # Nothing to predict: the message is empty, or is only numbers ("num" words).
        if set(cleaned.split()) <= {"num"}:
            return cleaned, []
        ranked = self.score(cleaned)
        # ranked[0][1] is the best probability. If it is high enough, keep the user's words.
        if ranked[0][1] >= self.threshold:
            return cleaned, ranked
        # Only when G would refuse, try again with the spelling corrected.
        corrected = self.correct_spelling(cleaned)
        if corrected != cleaned:
            second = self.score(corrected)
            # Use the correction only if it makes G confident enough to answer.
            if second[0][1] >= self.threshold:
                return corrected, second
        return cleaned, ranked

    def predict(self, text):
        """Return (intent, confidence). The intent is 'unknown' if G is not sure."""
        _, ranked = self.rank(text)
        if not ranked:
            return UNKNOWN, 0.0
        # The first entry is the most likely intent.
        intent, confidence = ranked[0]
        # Refuse to guess when the best probability is too low.
        if confidence < self.threshold:
            return UNKNOWN, confidence
        return intent, confidence

    def reply(self, intent, text=""):
        """Return the sentence G should show. `text` is the message, needed by tools."""
        if intent == UNKNOWN:
            return "Sorry, I don't understand that yet. Please ask in a different way."
        # The model can tell that memory is wanted, but not WHAT to save, so ask.
        # Saving happens only in memory.py, from an explicit request.
        if intent == "memory_save":
            return "What should I remember? Say it like: remember my name is Sam"
        if intent == "memory_recall" and self.memory:
            return self.memory.summary()
        response = self.responses[intent]
        # "tool:..." means an action is needed, so hand the message to the tool.
        if response.startswith("tool:"):
            if self.tools:
                return self.tools.run_intent(response[5:], text)
            return f"[This needs the '{response[5:]}' tool. Run main.py to use it.]"
        # Fill in the creator's name.
        return response.replace("{creator_name}", CREATOR_NAME)


def main():
    """A very small loop that prints only the intent and confidence."""
    parser = argparse.ArgumentParser(description="Test G's intent prediction.")
    parser.add_argument("--threshold", type=float, default=CONFIDENCE_THRESHOLD,
                        help="minimum confidence, from 0 to 1")
    args = parser.parse_args()

    try:
        brain = Brain(threshold=args.threshold)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(error)

    while True:
        try:
            text = input("You: ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip().lower() == "quit":
            break
        intent, confidence = brain.predict(text)
        print(f"  intent={intent}  confidence={confidence:.2f}")


if __name__ == "__main__":
    main()
