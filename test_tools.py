"""Test every tool with a temporary database and temporary files.

    venv\\Scripts\\python.exe test_tools.py
"""

import ast                  # to check the source for eval/exec
import re
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from brain import Brain
from main import Chatbot
from memory import Memory
from preprocess import DATA_DIR, DATA_FILE
from tools import calculate, show_number, to_expression

results = []                # True or False for every check


def check(label, passed, extra=""):
    """Record one result and print it."""
    results.append(bool(passed))
    print(f"[{'PASS' if passed else 'FAIL'}] {label}" + ("" if passed else f"  -> {extra!r}"))


def say(bot, text, wanted):
    """Send a sentence through the whole chatbot; `wanted` is a regular expression."""
    reply, details = bot.respond(text)
    print(f"\n  You: {text}\n  G  : {reply}   {details}")
    check(f"{text!r}", re.search(wanted, reply), reply)


def main():
    """Run every group of checks and count the results."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        files = root / "files"
        files.mkdir()
        (files / "sales.csv").write_text(
            "item,quantity,price\nPen,10,5\nNotebook,4,40\nBag,2,600\nBottle,5,120\n")
        (files / "notes.txt").write_text("Meeting at 10.\nBring the report.\n")
        (files / "empty.csv").write_text("")
        (files / "header.csv").write_text("a,b\n")
        (root / "secret.txt").write_text("outside the approved folder")

        memory = Memory(root / "test.db")
        bot = Chatbot(Brain(memory=memory), memory, folder=files)

        print("=== Calculator ===")
        say(bot, "25 * 4", r"= 100$")
        say(bot, "what is 100 divided by 8?", r"= 12\.5$")
        say(bot, "what is 15% of 200", r"= 30$")
        say(bot, "square root of 144", r"= 12$")
        say(bot, "2 to the power of 10", r"= 1024$")
        say(bot, "200 la 15 percent evlo", r"= 30$")
        say(bot, "5 um 3 um kootu", r"= 8$")
        say(bot, "10 divided by 0", "divide by zero")
        say(bot, "calculate", "What should I calculate")
        say(bot, "calculate 5 +", "couldn't read")
        say(bot, "9 ^ 9 ^ 9", "too large")
        say(bot, "square root of -9", "negative")

        print("\n=== Date ===")
        today = f"{datetime.now():%A, %d %B %Y}"
        tomorrow = f"{datetime.now() + timedelta(days=1):%A, %d %B %Y}"
        say(bot, "what is the date today", today)
        say(bot, "which day is it", today)
        say(bot, "inniku enna date", today)
        say(bot, "what is the date tomorrow", tomorrow)

        print("\n=== Time ===")
        clock = r"local time is \d\d:\d\d [AP]M"
        say(bot, "what time is it", clock)
        say(bot, "time please", clock)
        say(bot, "mani enna", clock)
        say(bot, "what time is it in london", "only know the local time")

        print("\n=== Notes ===")
        say(bot, "create a note buy milk", "Saved as note 1: buy milk")
        say(bot, "call the bank nu note pannu", "Saved as note 2: call the bank")
        say(bot, "show my notes", "note 2: call the bank")
        say(bot, "read note 1", "note 1: buy milk")
        say(bot, "delete note 1", "Note 1 deleted")
        say(bot, "read note 1", "There is no note 1")
        say(bot, "create a note", "What should the note say")
        say(bot, "delete note", "Which note number")

        print("\n=== File reader ===")
        say(bot, "list files", "notes.txt")
        say(bot, "read notes.txt", "Bring the report")
        say(bot, "sales.csv kaatu", "Notebook")
        say(bot, "read file", "Which file")
        say(bot, "read missing.txt", "can't find")
        say(bot, "read ../secret.txt", "outside data/files")
        say(bot, r"read C:\Windows\win.ini", "data/files only|only read")
        say(bot, "read file main.py", "only read .txt and .csv")

        print("\n=== Data analysis ===")
        say(bot, "analyze sales.csv", "price: total 765, average 191.25, minimum 5, maximum 600")
        say(bot, "total price in sales.csv", r"price: total 765$")
        say(bot, "sales.csv average quantity sollu", r"quantity: average 5\.25$")
        say(bot, "sales.csv la evlo rows irukku", r"^sales\.csv: 4 rows$")
        say(bot, "highest price in sales.csv", r"price: maximum 600$")
        say(bot, "total profit in sales.csv", "can't find a column 'profit'")
        say(bot, "total item in sales.csv", "not numeric")
        say(bot, "analyze", "Which CSV file")
        say(bot, "analyze empty.csv", "could not read")
        say(bot, "analyze header.csv", "no data rows")
        say(bot, "analyze nothing.csv", "can't find")

        print("\n=== Memory ===")
        say(bot, "remember my name is Sam", "your name: Sam")
        say(bot, "what is my name", "Your name: Sam")
        say(bot, "update my name to Kumar", "Updated your name: Kumar")
        say(bot, "en peru enna", "Your name: Kumar")
        say(bot, "forget my name", "forgotten your name")

        print("\n=== Help and unsupported requests ===")
        say(bot, "tools", "calculator")
        say(bot, "what tools do you have", "data/files")
        say(bot, "enna tools irukku", "analyze")
        say(bot, "delete file notes.txt", "can't run programs or change files")
        say(bot, "run del *.*", "can't run programs")
        say(bot, "shutdown the computer", "can't run programs")
        check("notes.txt still exists", (files / "notes.txt").exists())
        check("unknown tool name", "don't have a tool" in bot.tools.run("email"))
        check("missing parameter asks", "What should I calculate" in bot.tools.run("calculator", {}))
        for chatter in ("hello", "what is python", "who created you", "12345", "I am fine"):
            found = bot.tools.handle(chatter)
            check(f"{chatter!r} is not mistaken for a tool", found is None, found)

    print("\n=== Every calculation sentence in both datasets ===")
    # head(300): the hand-written answers cover the original rows, not later feedback.
    data = pd.concat([pd.read_csv(DATA_FILE).head(300), pd.read_csv(DATA_DIR / "test_data.csv")])
    sentences = data[data["intent"] == "calculate"]["text"].tolist()
    # Correct answers, written by hand, in the order the sentences appear.
    answers = ("8 20 13 25 54 56 25 9 135 20 23 32 100 100 132 30 169 12 45 35 1024 425 "
               "7.75 1 55 48 196 9 25 78 12 54 100").split()
    check("one hand-written answer per sentence", len(sentences) == len(answers),
          (len(sentences), len(answers)))
    wrong = []
    for sentence, answer in zip(sentences, answers):
        expression = to_expression(sentence)
        got = show_number(calculate(expression)) if expression else None
        if got != answer:
            wrong.append((sentence, got, answer))
    check(f"{len(sentences) - len(wrong)} of {len(sentences)} dataset sums correct",
          not wrong, wrong)

    print("\n=== Safety ===")
    for name in ("tools.py", "main.py", "memory.py", "brain.py"):
        tree = ast.parse(Path(__file__).with_name(name).read_text(encoding="utf-8"))
        called = {n.func.id for n in ast.walk(tree)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        check(f"{name} never calls eval or exec", not called & {"eval", "exec"}, called)

    print(f"\nRESULT: {sum(results)} of {len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
