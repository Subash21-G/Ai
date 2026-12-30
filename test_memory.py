"""Test G's permanent memory using a temporary database, never your real one.

    venv\\Scripts\\python.exe test_memory.py
"""

import subprocess      # starts main.py as a separate program, to test restarting
import sys             # gives the path of the running Python
import tempfile        # makes a folder that is deleted afterwards
from pathlib import Path

from memory import Memory, handle_command

results = []           # True or False for every check


def check(label, got, wanted):
    """Pass if the text `wanted` appears in `got`, or if the two values are equal."""
    passed = wanted in got if isinstance(wanted, str) and isinstance(got, str) else got == wanted
    results.append(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {label}")
    if not passed:
        print(f"       wanted: {wanted!r}\n       got   : {got!r}")


def say(memory, text, wanted):
    """Send one sentence to the memory system, show the answer and check it."""
    reply = handle_command(memory, text)
    print(f"\n  You: {text}\n  G  : {reply}")
    check(f"reply for {text!r}", "None" if reply is None else reply, wanted)


def test_functions(folder):
    """The database functions: save, retrieve, update, delete, list."""
    print("\n=== Database functions ===")
    memory = Memory(folder / "functions.db")
    memory.save_info("name", "Sam")
    check("save and retrieve a fact", memory.get_info("name"), "Sam")
    memory.save_info("name", "Kumar")
    check("saving again replaces it", memory.list_info(), {"name": "Kumar"})
    check("update a fact", (memory.update_info("name", "Ravi"), memory.get_info("name")),
          (True, "Ravi"))
    check("update a missing fact", memory.update_info("city", "Salem"), False)
    check("delete a fact", (memory.delete_info("name"), memory.get_info("name")), (True, None))

    first = memory.add_note("buy milk")
    second = memory.add_note("call home")
    check("list notes", memory.list_notes(), [(first, "buy milk"), (second, "call home")])
    memory.update_note(first, "buy tea")
    check("update and retrieve a note", memory.get_note(first), "buy tea")
    check("delete a note", (memory.delete_note(first), memory.get_note(first)), (True, None))

    memory.add_history("hello", "Hi")
    check("save history", [row[1:] for row in memory.list_history()], [("hello", "Hi")])
    memory.delete_history()
    check("delete history", memory.list_history(), [])

    attack = "x'); DROP TABLE user_info; --"
    memory.save_info("name", attack)
    check("SQL inside a value is stored as plain text", memory.get_info("name"), attack)
    memory.clear_all()
    check("clear everything", (memory.list_info(), memory.list_notes()), ({}, []))


def test_commands(folder):
    """English and Tanglish sentences."""
    print("\n=== English commands ===")
    memory = Memory(folder / "commands.db")
    say(memory, "my name is Sam", "I have not saved that")
    check("nothing was saved without a request", memory.list_info(), {})
    say(memory, "remember", "What should I remember?")
    say(memory, "remember my birthday", "What is your birthday?")
    say(memory, "What is my name?", "I don't have your name saved")
    say(memory, "Remember my name is Sam", "your name: Sam")
    say(memory, "what is my name", "Your name: Sam")
    say(memory, "remember that I work at Acme Labs", "your company: Acme Labs")
    say(memory, "where do I work?", "Your company: Acme Labs")
    say(memory, "please remember that I like coffee", "your likes: coffee")
    say(memory, "remember I love dosa", "your likes: coffee, dosa")
    say(memory, "save this: my favorite colour is blue", "your favourite colour: blue")
    say(memory, "my city is Salem, remember it", "your city: Salem")
    say(memory, "update my name to Kumar", "Updated your name: Kumar")
    say(memory, "who am I?", "Your name: Kumar")
    say(memory, "update my name", "What should the new value be?")
    say(memory, "save a note: buy milk tomorrow", "Saved as note 1")
    say(memory, "don't forget that I have a meeting on Friday", "Saved as note 2")
    say(memory, "show my notes", "note 2: I have a meeting on Friday")
    say(memory, "update note 1 to buy tea", "Note 1 updated")
    say(memory, "delete note 2", "Note 2 deleted")
    say(memory, "delete note 9", "There is no note 9")
    say(memory, "forget my city", "forgotten your city")
    say(memory, "forget", "What should I delete?")
    say(memory, "what do you know about me", "note 1: buy tea")

    print("\n=== Regression checks (bugs found by probing) ===")
    for text in ("can you remember what I told you?", "can you remember things?",
                 "remember me?"):
        before = (memory.list_info(), memory.list_notes())
        handle_command(memory, text)
        check(f"{text!r} saves nothing", (memory.list_info(), memory.list_notes()), before)
    for text in ("en peru marakkadha", "en peru delete pannadha", "en peru maathadha",
                 "please don't delete my name"):
        reply = handle_command(memory, text) or ""
        check(f"{text!r} keeps the name", memory.get_info("name"), "Kumar")
        check(f"{text!r} does not suggest saving it", "say: remember" in reply, False)
    say(memory, "forget my notes", "Which note?")
    say(memory, "remember my dog is called Bruno", "your dog: Bruno")
    say(memory, "what is my dog called?", "Your dog: Bruno")
    say(memory, "forget my dog", "forgotten your dog")

    print("\n=== Tanglish commands ===")
    say(memory, "en peru Priya", "I have not saved that")
    say(memory, "en peru Priya nu nyabagam vechuko", "your name: Priya")
    say(memory, "en peru enna?", "Your name: Priya")
    say(memory, "en company Zen Soft nu save pannu", "your company: Zen Soft")
    say(memory, "en company enna", "Your company: Zen Soft")
    say(memory, "enaku biryani pidikkum nu nyabagam vechuko", "biryani")
    say(memory, "enaku enna pidikkum", "biryani")
    say(memory, "en peru Meena nu maathu", "Updated your name: Meena")
    say(memory, "en company delete pannu", "forgotten your company")
    say(memory, "en city Salem nu nyabagam vechuko", "Saved as note")
    say(memory, "en peru maranthudu", "forgotten your name")
    say(memory, "en peru Meena nu nyabagam vechuko", "your name: Meena")
    say(memory, "en notes kaatu", "buy tea")

    print("\n=== Not memory requests, and delete everything ===")
    for text in ("hello", "what is your name", "what time is it", "I am fine", "who made you"):
        check(f"{text!r} is left to the model", handle_command(memory, text), None)
    say(memory, "forget everything", "forget everything confirm")
    check("still saved before confirming", memory.get_info("name"), "Meena")
    say(memory, "forget everything confirm", "deleted everything")
    check("empty after confirming", (memory.list_info(), memory.list_notes()), ({}, []))

    broken = folder / "broken.db"
    broken.write_text("this is not a database " * 100)
    memory.path = broken          # simulate the file being damaged while G is running
    say(memory, "what is my name", "could not use my memory")


def chat(database, lines):
    """Run main.py as a new program, type the lines into it and return what it printed."""
    done = subprocess.run(
        [sys.executable, "main.py", "--db", str(database)], cwd=Path(__file__).parent,
        input="\n".join(lines + ["exit"]) + "\n", capture_output=True, text=True, timeout=120)
    return done.stdout + done.stderr


def test_restart(folder):
    """Save in one run of G, then read in a completely new run."""
    print("\n=== Restart test: run 1 ===")
    database = folder / "restart.db"
    first = chat(database, ["remember my name is Sam", "save a note: water the plants",
                            "hello", "history on", "what can you do"])
    print(first)
    print("=== Restart test: run 2 (new process) ===")
    second = chat(database, ["what is my name", "show my notes", "history saved", "history"])
    print(second)
    check("name survives a restart", second, "Your name: Sam")
    check("note survives a restart", second, "water the plants")
    check("turn after 'history on' was saved", second, "You: what can you do")
    check("turn before 'history on' was not saved", "You: hello" in second, False)


def main():
    """Run all the groups and count the results."""
    # ignore_cleanup_errors: Windows may briefly keep a file locked.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        test_functions(folder)
        test_commands(folder)
        test_restart(folder)
    print(f"\nRESULT: {sum(results)} of {len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
