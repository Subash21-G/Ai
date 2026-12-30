"""Test planning and execution with a temporary database and temporary files.

    venv\\Scripts\\python.exe test_agent.py
"""

import re
import sqlite3
import sys
import tempfile
from pathlib import Path

from agent import Agent
from brain import MODEL_FILE, Brain
from main import Chatbot
from memory import Memory
from planner import split_request
from test_brain import fingerprint

results = []


def check(label, passed, extra=""):
    """Record one result and print it."""
    results.append(bool(passed))
    print(f"[{'PASS' if passed else 'FAIL'}] {label}" + ("" if passed else f"  -> {extra!r}"))


def say(agent, text, wanted):
    """Send a message to the agent; `wanted` is a regular expression for the reply."""
    print(f"\n  You: {text}")
    reply, _ = agent.handle(text)          # the agent prints its log lines here
    print("  G  : " + reply.replace("\n", "\n       "))
    check(repr(text), re.search(wanted, reply, re.DOTALL), reply)


def new_agent(root, name):
    """A fresh agent with its own database."""
    memory = Memory(root / f"{name}.db")
    return Agent(Chatbot(Brain(memory=memory), memory, folder=root / "files")), memory


def main():
    """Run each group of scenarios and count the results."""
    before = fingerprint(MODEL_FILE)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        (root / "files").mkdir()
        (root / "files" / "sales.csv").write_text("item,sales\nPen,50\nBag,1200\n")
        (root / "files" / "bad.csv").write_text("item,sales\n")
        agent, memory = new_agent(root, "main")

        print("=== Splitting a request into tasks ===")
        for text, count in [("add 25 and 75", 1), ("create a note buy milk and read a book", 1),
                            ("calculate 5 plus 5 and save it", 2),
                            ("read sales.csv and calculate total sales", 2),
                            ("retrieve my saved name and display it", 2),
                            ("remember I like tea and coffee", 1),
                            ("show my notes; what time is it", 2)]:
            parts = split_request(text)
            check(f"{text!r} -> {count} task(s)", len(parts) == count, parts)

        print("\n=== Single tasks ===")
        say(agent, "hello", r"^Hello! I am G")
        say(agent, "what time is it", r"local time is \d\d:\d\d")
        say(agent, "25 * 4", r"= 100$")

        print("\n=== Multi-step tasks ===")
        say(agent, "Calculate 500 plus 200 and save the result.",
            r"= 700.*Saved as note 1: 500 \+ 200 = 700.*Completed 2 of 2")
        say(agent, "Read sales.csv and calculate total sales.",
            r"Bag.*sales: total 1250.*Completed 2 of 2")
        say(agent, "Calculate 10 percent of 5000 and create a note.",
            r"= 500.*Saved as note 2: .*= 500.*Completed 2 of 2")
        say(agent, "remember my name is Sam", "your name: Sam")
        say(agent, "Retrieve my saved name and display it.",
            r"1\. Your name: Sam\n2\. Your name: Sam\nCompleted 2 of 2")
        say(agent, "calculate 8 plus 2 then multiply it by 5 and save it",
            r"= 10\n.*= 50\n.*Saved as note 3.*Completed 3 of 3")
        say(agent, "500 um 200 um kootu appuram save pannu", r"Saved as note 4.*700")
        say(agent, "calculate total sales in sales.csv and save it as my target",
            r"total 1250.*your target: 1250")

        print("\n=== Follow-up requests (temporary context) ===")
        say(agent, "calculate 40 plus 2", r"= 42$")
        say(agent, "add 8 to it", r"= 50$")
        say(agent, "save it", r"Saved as note 5: \(42\)\+\(8\) = 50")
        say(agent, "read sales.csv", "Pen")
        say(agent, "what is the average", r"average 625")
        say(agent, "athula 5 kootu", r"= 630$")
        agent.reset()
        say(agent, "save it", "no result yet")
        say(agent, "add 5 to it", "no single number")

        print("\n=== Missing information ===")
        say(agent, "delete note", "Which note number")
        say(agent, "4", "permanently delete note 4")
        say(agent, "no", "Nothing was deleted")
        say(agent, "create a note", "What should the note say")
        say(agent, "call the electrician", "Saved as note 6: call the electrician")
        say(agent, "analyze", "Which CSV file")
        say(agent, "sales.csv", "total 1250")
        say(agent, "calculate", "What should I calculate")
        say(agent, "12 * 12", r"= 144$")

        print("\n=== Regression checks (bugs found by probing) ===")
        check("'..., remember it' is one task",
              len(split_request("my name is Priya, remember it")) == 1)
        for other in ("what time is it", "hello", "what is my name"):
            agent.handle("create a note")
            agent.handle(other)
            check(f"{other!r} is not saved as the note text",
                  other not in [text for _, text in memory.list_notes()])
        say(agent, "calculate 40 plus 2", r"= 42$")
        say(agent, "remember my city is Salem", "your city: Salem")
        say(agent, "save it", r"Saved as note \d+: 40 \+ 2 = 42")
        say(agent, "what is python", "Python is")
        say(agent, "save it", r"Saved as note \d+: Python is")

        print("\n=== Confirmation before deleting ===")
        say(agent, "delete note 1", r"permanently delete note 1 .*Type yes")
        check("note 1 still exists while waiting", memory.get_note(1) is not None)
        say(agent, "no", "Nothing was deleted")
        check("note 1 still exists after no", memory.get_note(1) is not None)
        say(agent, "delete note 1", "Type yes")
        say(agent, "yes", "Note 1 deleted")
        check("note 1 is gone after yes", memory.get_note(1) is None)
        say(agent, "forget my name", r"delete your name \(Sam\)")
        say(agent, "what time is it", r"Cancelled the deletion\. The local time")
        check("name kept after a different message", memory.get_info("name") == "Sam")
        say(agent, "en peru maranthudu", "permanently delete your name")
        say(agent, "aama", "forgotten your name")
        say(agent, "forget everything", "ALL saved facts")
        say(agent, "no", "Nothing was deleted")
        check("data kept", len(memory.list_notes()) > 0)
        say(agent, "forget everything", "ALL saved facts")
        say(agent, "yes", "deleted everything")
        check("all deleted after yes", memory.list_notes() == [] and memory.list_info() == {})
        say(agent, "delete note 9", "There is no note 9")

        memory.add_history("hi", "hello")
        say(agent, "history delete", "delete all saved conversation history")
        check("history kept while waiting", len(memory.list_history()) > 0)
        say(agent, "yes", "history deleted")
        check("history gone after yes", memory.list_history() == [])

        print("\n=== Unsupported requests ===")
        say(agent, "book a flight to delhi", "can't do")
        say(agent, "delete file sales.csv", "can't do 'delete file sales.csv'")
        check("sales.csv still exists", (root / "files" / "sales.csv").exists())
        say(agent, "calculate 2 plus 2 and book a flight",
            r"= 4\n2\. NOT DONE: I can't do 'book a flight'.*Completed 1 of 2")
        say(agent, "calculate 2 plus 2 and tell me a joke",
            r"NOT DONE: I can't do 'tell me a joke'.*Completed 1 of 2")
        say(agent, "calculate 2 plus 2 and send an email to my boss",
            r"NOT DONE.*Completed 1 of 2")
        say(agent, "calculate 2 plus 2 and tell me about python",
            r"Python is a popular.*Completed 2 of 2")
        say(agent, "1 plus 1; 2 plus 2; 3 plus 3; 4 plus 4; 5 plus 5; 6 plus 6",
            "at most 5.*not started any")

        print("\n=== Tool failures are not reported as success ===")
        say(agent, "calculate 10 divided by 0 and save the result",
            r"NOT DONE: You can't divide by zero.*NOT DONE: Skipped.*Completed 0 of 2")
        check("no note was created", memory.list_notes() == [])
        say(agent, "read missing.csv and calculate total sales",
            r"NOT DONE: I can't find.*NOT DONE: Skipped.*Completed 0 of 2")
        say(agent, "analyze bad.csv and save it", r"no data rows.*Completed 0 of 2")
        say(agent, "calculate total profit in sales.csv", "can't find a column 'profit'")
        say(agent, "read ../main.db", "outside data/files|only read")

        def broken(*args, **kwargs):
            raise sqlite3.OperationalError("disk is full")

        real_add = memory.add_note
        memory.add_note = broken
        say(agent, "calculate 3 plus 3 and save it",
            r"= 6\n2\. NOT DONE: Sorry, I could not use my memory.*Completed 1 of 2")
        # A database that says "saved" but stored nothing must be caught by the check.
        memory.add_note = lambda content: 999
        say(agent, "calculate 4 plus 4 and save it",
            r"NOT DONE: I could not confirm.*Completed 1 of 2")
        memory.add_note = real_add

        def crash(*args, **kwargs):
            raise RuntimeError("bug")

        real_execute = agent.tools.execute
        agent.tools.execute = crash
        say(agent, "25 * 4", r"failed unexpectedly \(RuntimeError\)")
        agent.tools.execute = real_execute

    check("the trained model file is unchanged", fingerprint(MODEL_FILE) == before)
    print(f"\nRESULT: {sum(results)} of {len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
