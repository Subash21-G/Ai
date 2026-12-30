"""G's tools (ARIVITHAI Technologies): local actions G can perform.

A tool is a normal Python function plus a description, kept in a "registry".
Flow:  sentence -> extract() finds the tool and its parameters -> run() checks
them -> the tool function returns the reply.

Safety: nothing typed by the user is ever executed. There is no eval(), no exec()
and no system command. Files can only be read from data/files/.
"""

import ast          # turns "2 + 3" into a tree we can inspect; it runs nothing
import io           # lets Pandas read uploaded bytes before they are saved
import math         # square root and the "is this a finite number?" check
import operator     # add, sub, mul... as functions, to pair with tree symbols
import os           # reads G_FILES_DIR; os.replace moves a finished upload into place
import re           # finds patterns in sentences (tool names and parameters)
import sqlite3      # only to recognise database errors
from dataclasses import dataclass          # short way to write the Tool record
from datetime import datetime, timedelta   # current date and time; +/- one day
from pathlib import Path                   # safe handling of file paths

import numpy as np  # fast total, average, minimum and maximum
import pandas as pd # reads CSV files into tables

from memory import NOT_DONE, handle_command, tidy    # the existing memory commands

# The ONLY folder G may read files from. (G_FILES_DIR lets tests use a copy.)
FILES_DIR = Path(os.environ.get("G_FILES_DIR") or Path(__file__).parent / "data" / "files")
ALLOWED_TYPES = {".txt", ".csv"}
MAX_FILE_BYTES = 2_000_000          # refuse files over about 2 MB
MAX_EXPRESSION = 100                # longest calculation accepted
MAX_POWER = 1000                    # stops huge powers such as 9^9^9

# File names Windows keeps for itself.
RESERVED_NAMES = {"con", "prn", "aux", "nul"} | {f"{p}{n}" for p in ("com", "lpt")
                                                 for n in range(1, 10)}

# Which model intent is served by which tool.
INTENT_TOOLS = {"get_time": "time", "get_date": "date", "calculate": "calculator"}


class ToolError(Exception):
    """A problem to tell the user about, such as a missing file."""


class NeedInput(ToolError):
    """Information is missing. `param` names what G has to ask for."""

    def __init__(self, question, param):
        super().__init__(question)
        self.param = param


@dataclass
class Result:
    """What happened when a tool ran."""
    ok: bool                  # True only if the job was really done
    text: str                 # what to tell the user
    value: object = None      # something a later step can use (a number, a note id...)
    needs: str = None         # name of a missing parameter, if G must ask


@dataclass
class Tool:
    """One entry of the tool registry."""
    description: str          # what the tool does
    required: list            # parameter names that must be present
    run: object               # the function that does the work
    ask: str                  # question to ask when a parameter is missing
    examples: list            # sentences the user can try


# ================================================================ calculator
# Tree symbol -> the Python function that performs it. Anything else is refused.
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
             ast.Div: operator.truediv, ast.Pow: operator.pow}


def evaluate(node):
    """Work out one part of the tree; it calls itself for the smaller parts."""
    # A plain number. float() keeps very large powers from using all the memory.
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    # A sign in front of a number, such as -5.
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = evaluate(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    # Two values joined by an allowed operator.
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = evaluate(node.left), evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_POWER:
            raise ToolError(f"That power is too large (the limit is {MAX_POWER}).")
        result = OPERATORS[type(node.op)](left, right)
        # For example (-8) ** 0.5 is not an ordinary number.
        if isinstance(result, complex):
            raise ToolError("That has no real-number answer.")
        return result
    # The only function allowed is sqrt(x).
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "sqrt" and len(node.args) == 1 and not node.keywords):
        value = evaluate(node.args[0])
        if value < 0:
            raise ToolError("I can't take the square root of a negative number.")
        return math.sqrt(value)
    raise ToolError("I only support numbers with + - * / ^, percent and square root.")


def calculate(expression):
    """Calculate a text such as "(15/100*200)" safely."""
    if len(expression) > MAX_EXPRESSION:
        raise ToolError("That calculation is too long.")
    # "007" is a syntax error in Python, so remove leading zeros (but keep 0.05).
    expression = re.sub(r"(?<![\d.])0+(?=\d)", "", expression.strip())
    try:
        # mode="eval" means "one expression"; parse() only builds the tree.
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ToolError("I couldn't read that calculation. Example: calculate 12 + 8")
    result = evaluate(tree.body)
    if not math.isfinite(result):
        raise ToolError("That number is too large.")
    return result


def show_number(value):
    """5.0 -> "5", 0.1+0.2 -> "0.3"."""
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.10g}"            # at most 10 significant digits


N = r"(-?(?:\d+(?:\.\d+)?|\.\d+))"    # a number, captured by the brackets
PERCENT = r"(?:%|percentage|percent|sathaveetham)"

# Words that mean an operation -> symbols. Applied from top to bottom.
PHRASES = [
    (rf"(?:square ?root|sqrt|root)(?: of)? {N}", r" sqrt(\1) "),
    (rf"{N} (?:oda |in )?(?:square ?root|root)", r" sqrt(\1) "),
    (rf"square of {N}", r" (\1**2) "),
    (rf"{N} squared", r" (\1**2) "),
    (rf"cube of {N}", r" (\1**3) "),
    (rf"{N} cubed", r" (\1**3) "),
    (rf"{N} ?{PERCENT} of {N}", r" (\1/100*\2) "),
    (rf"{N} (?:la|oda|il) {N} ?{PERCENT}", r" (\2/100*\1) "),      # "200 la 15%"
    (rf"half of {N}", r" (\1/2) "),
    (rf"(?:sum|total) of {N} and {N}", r" (\1+\2) "),
    (rf"add {N} (?:and|to) {N}", r" (\1+\2) "),
    (rf"subtract {N} from {N}", r" (\2-\1) "),
    (rf"take {N} away from {N}", r" (\2-\1) "),
    (rf"difference between {N} and {N}", r" abs(\1-\2) "),
    (rf"product of {N} and {N}", r" (\1*\2) "),
    (rf"multiply {N} (?:by|and|with) {N}", r" (\1*\2) "),
    (rf"divide {N} by {N}", r" (\1/\2) "),
    # Tanglish: "5 um 3 um kootu", "10 la 3 kazhi", "10 ah 2 aala divide pannu"
    (rf"{N} um {N} um (?:kootu\w*|add pannu)", r" (\1+\2) "),
    (rf"{N} la {N} (?:kazhi\w*|minus pannu)", r" (\1-\2) "),
    (rf"{N} (?:ah |a )?{N} (?:aala|ala) (?:divide|vagu)\w*(?: pannu)?", r" (\1/\2) "),
    (rf"{N} (?:ah |a )?{N} (?:aala|ala) (?:multiply|perukku)\w*(?: pannu)?", r" (\1*\2) "),
    (r"to the power(?: of)?|\bpower\b", " ** "),
    (r"\bplus\b", " + "),
    (r"\bminus\b", " - "),
    (r"\bmultiplied by\b|\btimes\b|\binto\b|(?<=\d) ?x ?(?=\d)", " * "),
    (r"\bdivided by\b|(?<=\d) by (?=\d)", " / "),
]
# Words that carry no meaning for the calculation.
FILLER = (r"\b(?:what is|what's|whats|calculate|compute|solve|evaluate|please|can you|"
          r"could you|how much is|how much|do the math|work out|find|give me|tell me|the|"
          r"value|answer|evlo|evvalavu|sollu|kanakku|pannu|enna|aagum)\b")


def to_expression(text):
    """Turn a sentence into a calculation, or return None if it is not one."""
    s = text.lower().replace("\u00d7", "*").replace("\u00f7", "/").replace("^", "**")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)        # 1,000 -> 1000
    s = re.sub(r"[?!,:=]|\.(?!\d)", " ", s)        # sentence punctuation
    s = re.sub(r"\s+", " ", s)
    for pattern, symbols in PHRASES:
        s = re.sub(pattern, symbols, s)
    s = re.sub(FILLER, " ", s).strip()
    # abs(a-b) is how "difference" is written; make it a positive subtraction.
    s = re.sub(rf"abs\({N}-{N}\)",
               lambda m: f"({max(m[1], m[2], key=float)}-{min(m[1], m[2], key=float)})", s)
    # If any other word is left over, we did not understand the sentence.
    if not re.fullmatch(r"(?:sqrt|[\d.+\-*/() ])+", s):
        return None
    # There must be something to do: a lone number is not a calculation.
    if not re.search(r"sqrt|[+*/]|[\d)]\s*-", s):
        return None
    return s


# ================================================================ uploaded files
def safe_name(name):
    """Turn an uploaded file's name into one G can safely use, or raise ToolError."""
    # Keep only the last part, so "..\\..\\x.csv" or "C:/x.csv" cannot leave the folder.
    base = str(name).replace("\\", "/").split("/")[-1]
    suffix = Path(base).suffix.lower()
    if suffix not in ALLOWED_TYPES:
        raise ToolError("Only .txt and .csv files are allowed.")
    # Spaces and symbols become "_", so the name can be typed in a chat message.
    stem = re.sub(r"[^\w\-.]+", "_", Path(base).stem).strip("._")[:60]
    if not stem:
        raise ToolError("Give the file a name that has letters or numbers.")
    if stem.split(".")[0].lower() in RESERVED_NAMES:
        stem = f"file_{stem}"
    return stem + suffix


def check_content(name, data):
    """Refuse uploads that are too large, empty, not text or not a readable CSV."""
    if not data:
        raise ToolError("That file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise ToolError("That file is too large (the limit is 2 MB).")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ToolError("That file is not UTF-8 text. Save it as UTF-8 and try again.")
    if "\x00" in text:
        raise ToolError("That is not a text file.")
    if name.endswith(".csv"):
        try:
            table = pd.read_csv(io.StringIO(text))
        except (pd.errors.ParserError, pd.errors.EmptyDataError):
            raise ToolError("That file is not a readable CSV.")
        if table.empty:
            raise ToolError("That CSV has no data rows.")


def column_statistics(values):
    """Total, average, minimum and maximum of one number column, ignoring empty cells."""
    numbers = values.dropna().to_numpy()
    if numbers.size == 0:
        return None
    functions = {"total": np.sum, "average": np.mean, "minimum": np.min, "maximum": np.max}
    return {name: float(function(numbers)) for name, function in functions.items()}


# ================================================================ data analysis words
# Operation name -> the words (English and Tanglish) that ask for it.
OPERATIONS = {
    "total": r"total|sum|motham|mottham",
    "average": r"average|avg|mean|sarasari",
    "minimum": r"minimum|min|lowest|smallest|kammi",
    "maximum": r"maximum|max|highest|largest|adhigam|athigam",
    "rows": r"row count|rows?",
}
ANALYSE_WORDS = r"analy[sz]e|analy[sz]is"
# Words ignored when looking for a column name in an analysis request.
IGNORED = set("the of in from for a an find show me what is calculate analyze analyse "
              "analysis column columns file data la evlo sollu pannu irukku enna please give "
              "tell and how many are there value ah oda il get count number ethana "
              "row rows".split())
FILE_NAME = r"[\w.\-\\/:]+\.(?:csv|txt)\b"


class ToolBox:
    """Holds the registry and runs tools."""

    def __init__(self, memory=None, folder=FILES_DIR):
        """Remember the memory and file folder, and register every tool."""
        self.memory = memory
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        # The registry: name -> Tool(description, required, function, question, examples).
        self.registry = {
            "calculator": Tool(
                "add, subtract, multiply, divide, percentage, square root, power",
                ["expression"], self.run_calculator,
                "What should I calculate? For example: calculate 12 + 8",
                ["25 * 4", "what is 15% of 200", "square root of 144"]),
            "date": Tool(
                "today's date and day", [], self.run_date, "",
                ["what is the date today", "which day is it", "inniku enna date"]),
            "time": Tool(
                "the current time on this computer", [], self.run_time, "",
                ["what time is it", "time please", "mani enna"]),
            "notes": Tool(
                "create, list, read and delete notes", ["action"], self.run_notes,
                "Say: create a note ..., show my notes, read note 1, or delete note 1",
                ["create a note buy milk", "read note 1", "delete note 1"]),
            "read_file": Tool(
                "read a TXT or CSV file in data/files", ["filename"], self.run_read,
                "Which file? Say 'list files' to see them.",
                ["list files", "read sample_notes.txt", "sample_sales.csv kaatu"]),
            "analyze": Tool(
                "total, average, minimum, maximum and row count of a CSV file",
                ["filename"], self.run_analyze, "Which CSV file? Say 'list files' to see them.",
                ["analyze sample_sales.csv", "total price in sample_sales.csv",
                 "sample_sales.csv la evlo rows irukku"]),
            "memory": Tool(
                "save, recall, update and forget information about you", ["request"],
                self.run_memory, "What should I remember or recall?",
                ["remember my name is Sam", "what is my name", "forget my name"]),
            "help": Tool("show all tools", [], self.run_help, "", ["tools", "help",
                         "what tools do you have"]),
        }

    # ------------------------------------------------------------ choosing and running
    def run(self, name, params=None):
        """Run one tool by name and return only the reply text."""
        return self.execute(name, params).text

    def execute(self, name, params=None):
        """Run one tool and return a Result that says whether it worked."""
        params = params or {}
        tool = self.registry.get(name)
        if tool is None:
            return Result(False, f"I don't have a tool called '{name}'.")
        # Missing or empty parameters: ask instead of guessing.
        for p in tool.required:
            if params.get(p) in (None, ""):
                return Result(False, tool.ask, needs=p)
        try:
            output = tool.run(params)
        except NeedInput as error:
            return Result(False, str(error), needs=error.param)
        except ToolError as error:
            return Result(False, str(error))
        except ZeroDivisionError:
            return Result(False, "You can't divide by zero.")
        except OverflowError:
            return Result(False, "That number is too large.")
        except sqlite3.Error as error:
            return Result(False, f"Sorry, I could not use my memory ({error}).")
        except (OSError, UnicodeDecodeError, pd.errors.ParserError,
                pd.errors.EmptyDataError) as error:
            return Result(False, f"Sorry, I could not read that file ({type(error).__name__}).")
        # A tool may return a Result, plain text, or None ("not my job").
        if isinstance(output, Result):
            return output
        return Result(output is not None, output)

    def extract(self, text):
        """Return (tool name, parameters) for a sentence, or None."""
        low = text.lower()
        # Requests G must never carry out.
        if re.fullmatch(r"(?:please )?(?:(?:run|execute|install|uninstall|format|shutdown|"
                        r"shut down|restart)\b.*|open (?:notepad|chrome|cmd|powershell)|"
                        r"(?:delete|remove|write|edit|rename|move|copy|create) "
                        r"(?:a |the )?(?:file\b.*|\S+\.\w{1,4}))", low):
            return "unsupported", {}
        if re.fullmatch(r"(?:(?:show|list)(?: me)?(?: all)?(?: the| your)? )?tools|tool help|"
                        r"what tools (?:do you have|are there)|enna tools irukku", low):
            return "help", {}

        # ---- notes
        if m := re.fullmatch(r"(?:please )?(?:create|add|save|make|new)(?: a| new| a new)? "
                             r"note\b\s*:?\s*(?:that )?(.*)", text, re.IGNORECASE):
            return "notes", {"action": "create", "text": m[1]}
        if m := re.fullmatch(r"(.+?) (?:nu )?note (?:pannu|podu)", text, re.IGNORECASE):
            return "notes", {"action": "create", "text": m[1]}
        if m := (re.fullmatch(r"(?:read|show|open|get)(?: me)?(?: my)? note(?: number)? ?#?(\d{1,9})?", low)
                 or re.fullmatch(r"note (\d{1,9}) (?:kaatu|padi|sollu)", low)):
            return "notes", {"action": "read", "number": m[1]}
        if m := (re.fullmatch(r"(?:please )?(?:delete|remove)(?: my)? note(?: number)? ?#?(\d{1,9})?", low)
                 or re.fullmatch(r"note (\d{1,9}) (?:delete pannu|azhi\w*)", low)):
            return "notes", {"action": "delete", "number": m[1]}
        if re.fullmatch(r"(?:show|list|read)(?: me)?(?: all)?(?: my)?(?: saved)? notes|"
                        r"en notes (?:kaatu|sollu)", low):
            return "notes", {"action": "list"}

        # ---- files
        if re.fullmatch(r"(?:list|show)(?: me)?(?: the| all)? files|what files can you read|"
                        r"files (?:kaatu|list pannu)", low):
            return "read_file", {"filename": "*"}
        found = re.search(FILE_NAME, text, re.IGNORECASE)
        read_word = re.search(r"\b(?:read|open|show|display|view|print|what is in|what's in|"
                              r"padi|kaatu|kaattu|paaru)\b", low)
        asks_maths = re.search(rf"\b(?:{'|'.join(OPERATIONS.values())}|{ANALYSE_WORDS})\b",
                               low.replace(found[0].lower(), " ") if found else low)
        # "remember ... sales.csv" is for memory, so leave such sentences alone.
        if found and not re.match(r"(?:please )?(?:remember|save|note)\b", low):
            if asks_maths:
                return "analyze", {"filename": found[0], "text": text}
            if read_word or low == found[0].lower():
                return "read_file", {"filename": found[0]}
        # "read file x.py" or "open ../secret": passed on so validation can refuse it.
        if m := re.fullmatch(r"(?:please )?(?:read|open|show|display)(?: me)?(?: a| the| my)? "
                             r"file\b\s*(.*)|(?:read|open) (\S*[./\\]\S*)", text, re.IGNORECASE):
            return "read_file", {"filename": m[1] or m[2]}
        if re.fullmatch(rf"(?:please )?(?:{ANALYSE_WORDS})(?: (?:the|my|a))?(?: (?:data|file|csv))?"
                        r"(?: pannu)?", low):
            return "analyze", {"filename": None}

        # ---- calculator
        if expression := to_expression(text):
            return "calculator", {"expression": expression}
        if re.fullmatch(r"(?:please )?(?:calculate|compute|kanakku pannu)(?: this| something)?", low):
            return "calculator", {"expression": None}
        # ---- Tanglish for "which day"
        if "kizhamai" in low:
            return "date", {"text": text}
        return None

    def handle(self, text):
        """Return (reply, tool name) if a tool or memory rule fits, else None."""
        request = tidy(text)
        if found := self.extract(request):
            name, params = found
            if name == "unsupported":
                return ("I can't run programs or change files. "
                        "Say 'tools' to see what I can do."), name
            return self.run(name, params), name
        # The memory commands from memory.py; None means "not a memory request".
        if self.memory and (reply := self.run("memory", {"request": request})) is not None:
            return reply, "memory"
        return None

    def run_intent(self, intent_name, text):
        """Used by brain.py when the MODEL decides a tool is needed."""
        name = INTENT_TOOLS.get(intent_name)
        if name is None:
            return "I can't do that yet."
        params = {"text": text}
        if name == "calculator":
            params["expression"] = to_expression(text)
        return self.run(name, params)

    # ------------------------------------------------------------ date and time
    def run_date(self, params):
        """Today's date and day, or yesterday's/tomorrow's if asked."""
        words = params.get("text", "").lower()
        day, label = datetime.now(), "Today is"
        if re.search(r"\b(?:tomorrow|naalaikku|naalaiku|nalaikku)\b", words):
            day, label = day + timedelta(days=1), "Tomorrow is"
        elif re.search(r"\b(?:yesterday|nethu|netru)\b", words):
            day, label = day - timedelta(days=1), "Yesterday was"
        # %A = weekday, %d = day number, %B = month name, %Y = year.
        return f"{label} {day:%A, %d %B %Y}."

    def run_time(self, params):
        """The computer's local time."""
        # "in london" asks for another place, which G has no information about.
        if re.search(r"\bin (?!the\b|a\b)[a-z]+", params.get("text", "").lower()):
            raise ToolError("I only know the local time of this computer.")
        return f"The local time is {datetime.now():%I:%M %p}."   # 12-hour clock with AM/PM

    # ------------------------------------------------------------ calculator
    def run_calculator(self, params):
        """Show the calculation and its answer."""
        expression = params["expression"]
        number = calculate(expression)
        readable = re.sub(r"\s+", " ", expression.replace("**", "^")).strip()
        return Result(True, f"{readable} = {show_number(number)}", number)

    # ------------------------------------------------------------ notes and memory
    def need_memory(self):
        """Stop with a message if the database could not be opened."""
        if not self.memory:
            raise ToolError("Permanent memory is not available.")

    def run_notes(self, params):
        """Create, list, read or delete notes in the SQLite database."""
        self.need_memory()
        action = params["action"]
        if action == "list":
            notes = self.memory.list_notes()
            return "\n".join(f"note {n}: {t}" for n, t in notes) or "You have no notes."
        if action == "create":
            content = (params.get("text") or "").strip()
            if not content:
                raise NeedInput("What should the note say? Say: create a note buy milk", "text")
            number = self.memory.add_note(content)
            return Result(True, f"Saved as note {number}: {content}", number)
        # "read" and "delete" both need a note number.
        if not params.get("number"):
            raise NeedInput(f"Which note number? Say: {action} note 1", "number")
        number = int(params["number"])
        if action == "read":
            content = self.memory.get_note(number)
            if content is None:
                raise ToolError(f"There is no note {number}.")
            return Result(True, f"note {number}: {content}", content)
        if action == "delete":
            if not self.memory.delete_note(number):
                raise ToolError(f"There is no note {number}.")
            return f"Note {number} deleted."
        raise ToolError("Unknown note action.")

    def run_memory(self, params):
        """Pass the sentence to memory.py (returns None if it is not a memory request)."""
        self.need_memory()
        reply = handle_command(self.memory, params["request"])
        if reply is None:
            return None
        # A recall such as "Your name: Sam" also gives the value "Sam" to later steps.
        found = re.fullmatch(r"Your [^:]+: (.*)", reply)
        return Result(not reply.startswith(NOT_DONE), reply, found[1] if found else None)

    # ------------------------------------------------------------ files
    def safe_path(self, filename):
        """Return the full path of an allowed file, or explain why it is refused."""
        # ":" blocks drive letters (C:) and Windows hidden file streams.
        if ":" in filename or Path(filename).is_absolute():
            raise ToolError("Give only a file name. I can read files in data/files only.")
        if Path(filename).suffix.lower() not in ALLOWED_TYPES:
            raise ToolError("I can only read .txt and .csv files.")
        folder = self.folder.resolve()
        # resolve() works out ".." and shortcuts to find where the path really leads.
        path = (folder / filename).resolve()
        if not path.is_relative_to(folder):
            raise ToolError("That is outside data/files, so I will not open it.")
        if not path.is_file():
            raise ToolError(f"I can't find '{filename}' in data/files. Say 'list files'.")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ToolError("That file is too large (the limit is 2 MB).")
        return path

    def list_files(self):
        """Names of the files G can read, in alphabetical order."""
        return sorted(p.name for p in self.folder.iterdir()
                      if p.is_file() and p.suffix.lower() in ALLOWED_TYPES)

    def save_upload(self, name, data, replace=False):
        """Check an uploaded file and save it in the files folder. Return its name."""
        name = safe_name(name)
        check_content(name, data)
        target = self.folder.resolve() / name
        if target.exists():
            if target.read_bytes() == data:          # the same file again: nothing to do
                return name
            if not replace:
                raise ToolError(f"A different file called {name} already exists.")
        # Write beside the target first, so a half-written file is never read.
        temporary = target.with_name(target.name + ".part")
        temporary.write_bytes(data)
        os.replace(temporary, target)
        return name

    def run_read(self, params):
        """List the files, or show the start of one."""
        if params["filename"] == "*":
            return "Files I can read: " + (", ".join(self.list_files()) or "none yet")
        path = self.safe_path(params["filename"].strip())
        if path.suffix.lower() == ".csv":
            table = pd.read_csv(path)
            shown = table.head(10).to_string(index=False)        # first 10 rows
            return f"{path.name} ({len(table)} rows):\n{shown}"
        # utf-8-sig also handles the hidden mark Windows Notepad may add.
        text = path.read_text(encoding="utf-8-sig")
        if not text.strip():
            return f"{path.name} is empty."
        return f"{path.name}:\n{text[:1500]}" + ("\n... (cut off)" if len(text) > 1500 else "")

    # ------------------------------------------------------------ data analysis
    def run_analyze(self, params):
        """Total, average, minimum, maximum and row count with Pandas and NumPy."""
        path = self.safe_path(params["filename"])
        if path.suffix.lower() != ".csv":
            raise ToolError("Analysis works on .csv files only.")
        table = pd.read_csv(path)
        if table.empty:
            raise ToolError(f"{path.name} has no data rows.")

        # What the user typed, without the file name.
        text = params.get("text", "").lower().replace(params["filename"].lower(), " ")
        wanted = [op for op, words in OPERATIONS.items() if re.search(rf"\b(?:{words})\b", text)]
        # Nothing specific (just "analyze") means everything.
        wanted = wanted or list(OPERATIONS)

        # Find column names mentioned in the sentence ("unit_price" matches "unit price").
        names = {str(c).lower().replace("_", " "): c for c in table.columns}
        chosen = []
        for readable, column in names.items():
            if re.search(rf"\b{re.escape(readable)}\b", text):
                chosen.append(column)
                text = re.sub(rf"\b{re.escape(readable)}\b", " ", text)
        # Any other word left over is probably a column that does not exist.
        operation_words = rf"\b(?:{'|'.join(OPERATIONS.values())}|{ANALYSE_WORDS})\b"
        left = [w for w in re.findall(r"[a-z_]+", re.sub(operation_words, " ", text))
                if w not in IGNORED]
        numeric = list(table.select_dtypes("number").columns)
        if left and not chosen:
            raise ToolError(f"I can't find a column '{' '.join(left)}'. "
                            f"Number columns: {', '.join(numeric) or 'none'}")

        lines = [f"{path.name}: {len(table)} rows"]
        if wanted == ["rows"]:
            return Result(True, lines[0], float(len(table)))
        numbers = []                  # every number calculated, for later steps
        for column in chosen or numeric:
            if column not in numeric:
                raise ToolError(f"Column '{column}' is not numeric.")
            statistics = column_statistics(table[column])
            if statistics is None:
                raise ToolError(f"Column '{column}' has no numbers.")
            found = {op: statistics[op] for op in wanted if op in statistics}
            numbers.extend(found.values())
            results = ", ".join(f"{op} {show_number(v)}" for op, v in found.items())
            lines.append(f"  {column}: {results}")
        if len(lines) == 1:
            raise ToolError("That file has no number columns to analyze.")
        # Only a single number can be passed on without guessing which one is meant.
        return Result(True, "\n".join(lines), numbers[0] if len(numbers) == 1 else None)

    # ------------------------------------------------------------ help
    def run_help(self, params=None):
        """List every tool from the registry with its examples."""
        lines = ["Tools (ARIVITHAI Technologies):"]
        for name, tool in self.registry.items():
            lines.append(f"  {name:10} {tool.description}")
            lines.append(f"  {'':10} e.g. {' | '.join(tool.examples)}")
        return "\n".join(lines)
