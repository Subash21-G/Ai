"""Test the chatbot without typing. Loads the model; never trains it.

    venv\\Scripts\\python.exe test_chat.py
"""

import pandas as pd

from brain import MODEL_FILE, UNKNOWN, Brain
from main import Chatbot
from preprocess import DATA_DIR
from test_brain import fingerprint

# (question, the intent we hope for)
QUESTIONS = [
    ("hello", "greeting"),
    ("who are you?", "identity_name"),
    ("are you a real person?", "identity_nature"),
    ("what can you do?", "identity_capabilities"),
    ("who was it that built you", "creator"),
    ("how are you today", "wellbeing_ask"),
    ("I am feeling anxious", "user_feeling_bad"),
    ("I feel really down", "user_feeling_bad"),
    ("I'm feeling awesome", "user_feeling_good"),
    ("my day was awful", "user_feeling_bad"),
    ("can you explain what python is", "knowledge_python"),
    ("waht is pyhton", "knowledge_python"),
    ("tell me about the internet", "knowledge_internet"),
    ("what time is it", "get_time"),
    ("can you work out 67 * 4", "calculate"),
    ("please remember that I love mango", "memory_save"),
    ("ok goodbye then", "goodbye"),
    ("what is java", UNKNOWN),
    ("who won the cricket match", UNKNOWN),
    ("what is the capital of france", UNKNOWN),
    ("12345", UNKNOWN),
    ("vanakkam", "greeting"),
    ("un peru enna?", "identity_name"),
    ("eppadi irukka?", "wellbeing_ask"),
    ("unna yaaru create pannanga?", "creator"),
    ("enna time aachu?", "get_time"),
    ("python na enna?", "knowledge_python"),
    ("poitu varen", "goodbye"),
    ("nee epdi da irukka", "wellbeing_ask"),
    ("saaptiya?", UNKNOWN),
    ("enaku bore adikudhu", "user_feeling_bad"),
]


def main():
    """Ask every question, then check the chatbot on the independent test file."""
    before = fingerprint(MODEL_FILE)
    bot = Chatbot(Brain())

    passed = 0
    for number, (question, expected) in enumerate(QUESTIONS, start=1):
        intent, _, _ = bot.understand(question)
        reply, details = bot.respond(question)
        passed += intent == expected
        mark = "ok" if intent == expected else f"XX expected {expected}"
        print(f"{number:2}. You: {question}\n    G  : {reply}\n    {details}  {mark}")
    print(f"\nQuestions: {passed} of {len(QUESTIONS)} correct")

    # The same 95 rows used for brain.py, to make sure the new rules do no harm.
    test = pd.read_csv(DATA_DIR / "test_data.csv", dtype=str)
    got = pd.Series([bot.understand(text)[0] for text in test["text"]])
    right = (got == test["intent"]).sum()
    refused = (got == UNKNOWN).sum()
    print(f"Test file: {right} right, {len(test) - right - refused} wrong, "
          f"{refused} refused (accuracy {right / len(test):.3f})")
    print(f"Model file unchanged: {fingerprint(MODEL_FILE) == before}")


if __name__ == "__main__":
    main()
