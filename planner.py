"""G's planner (ARIVITHAI Technologies): turns a request into a list of steps.

The planner only DECIDES. It runs no tool and changes nothing; agent.py does that.

    "calculate 500 plus 200 and save the result"
        step 1: calculator
        step 2: notes (create), using the result of step 1

Deciding is by clear rules first, then by the trained ML model.
"""

import re                                     # splits requests and matches phrases
from dataclasses import dataclass, field      # a short way to define the Step record

from brain import UNKNOWN                     # the "not sure" intent
from memory import Memory, handle_command     # to recognise memory requests
from tools import INTENT_TOOLS, N, to_expression

MAX_STEPS = 5
# With several tasks, a chat-style guess must be this sure to count as doing one.
MULTI_TASK_CONFIDENCE = 0.5
# Actions G has no tool for. Without this the model may answer with something unrelated.
NO_TOOL = (r"(?:please |can you )?(?:book|send|email|play|order|buy|download|search|call(?! me\b)|"
           r"turn (?:on|off))\b.*")

# Words that can start a new task after "and".
VERBS = (r"(?:save|store|create|make|add|note|remember|read|open|calculate|compute|find|"
         r"display|show|tell|delete|remove|forget|analy[sz]e|list|get|retrieve|fetch|print|"
         r"multiply|divide|subtract|update|what|book|send|play|email|run|order|"
         r"athai|atha|adhai|adha|athula|adhula)")
# These always separate two tasks.
STRONG_SPLIT = r"\s*(?:;|,? and then )\s*"
# These separate tasks too, but never inside the text of a note or something to remember.
WEAK_SPLIT = rf"\s*(?:,? then |,? appuram |,? apram |(?:,? and also |,? and |, (?!remember (?:it|this|that)$))(?={VERBS}\b))\s*"

REFERENCE = r"(?: it| that| this| the result| the answer)"   # "it" = the last result
# A note or memory whose words are free text, so "and" inside it must be kept.
FREE_TEXT = (r"(?:please )?(?:(?:create|add|make|save|new)(?: a| new| a new)? note\b\s*:?|"
             r"(?:remember|don't forget|dont forget|note down|keep in mind)\b(?: that)?)\s*"
             r"(?!(?:it|that|this|the result|the answer|and|then|of it|of that|of the|with|from)\b)\S.*")

SAVE_RESULT = (rf"(?:please )?(?:(?:save|store|remember|note)(?: down)?{REFERENCE}"
               r"(?: as a note| in (?:a |my )?notes?| to (?:my )?notes?)?|"
               rf"(?:create|make|add|save)(?: a| new| a new)? note (?:of|with|from|for){REFERENCE}|"
               r"(?:(?:athai|atha|adhai|adha) )?(?:note|save) pannu)")
BARE_NOTE = r"(?:please )?(?:create|make|add|save)(?: a| new| a new)? note"
SAVE_AS = rf"(?:please )?(?:save|store|remember){REFERENCE} as (?:my )?(?P<key>[a-z ]{{2,30}})"
SHOW_RESULT = rf"(?:display|show|print|tell)(?: me)?{REFERENCE}"
# Arithmetic on the last result: (pattern, formula with v = result and n = number).
MATHS = [
    (rf"add {N}(?: to{REFERENCE})?", "({v})+({n})"),
    (rf"subtract {N}(?: from{REFERENCE})?", "({v})-({n})"),
    (rf"multiply{REFERENCE}? (?:by|with) {N}", "({v})*({n})"),
    (rf"divide{REFERENCE}? by {N}", "({v})/({n})"),
    (rf"{N} ?(?:%|percent) of{REFERENCE}", "({n}/100*{v})"),
    (rf"(?:athula|adhula) {N} (?:kootu|add pannu)", "({v})+({n})"),
    (rf"(?:athula|adhula) {N} (?:kazhi|minus pannu)", "({v})-({n})"),
]
# "calculate total sales" with no file name means: the file we were just using.
ANALYSE_LAST = (r"(?:(?:calculate|find|show|tell me|what is|get)(?: me)? )?(?:the )?"
                r"(?:total|sum|average|mean|minimum|maximum|highest|lowest|row count)\b[a-z_ ]*"
                r"|analy[sz]e (?:it|that)")
RETRIEVE = (r"(?:please )?(?:(?:retrieve|get|fetch|display|show)(?: me)? my saved|"
            r"(?:retrieve|get|fetch) my) (?P<key>[a-z ]{2,30})")
DELETING = (r"(?:please )?(?:forget|delete|remove|erase)\b.*|"
            r".*\b(?:maran(?:th|dh)(?:udu|idu|uru|iru)|azhichidu|delete pann(?:u|unga|idu|iru))")


@dataclass
class Step:
    """One task inside a plan."""
    text: str                  # the words this step came from
    action: str                # registry tool name, or chat / show / history / unsupported
    params: dict = field(default_factory=dict)
    intent: str = ""           # the intent that was selected
    model: str = ""            # what the ML model thought, for the log
    uses: str = None           # what it needs from an earlier result
    destructive: bool = False  # deletes something, so it needs confirmation
    predicted: str = ""        # the model's intent, kept for feedback
    confidence: float = None   # the model's confidence (None for dataset examples)
    by_model: bool = False     # True if the model, not a rule, chose the action
    used: dict = field(default_factory=dict)     # parameters actually given to the tool


class DryMemory(Memory):
    """A Memory that touches no database, used to ask "is this a memory request?"."""

    def __init__(self):
        pass                             # deliberately open nothing

    def _run(self, sql, params=()):
        return [], 0, 0                  # every query "finds nothing" and changes nothing


def split_request(text):
    """Cut "do A and do B" into ["do A", "do B"]."""
    parts = []
    for piece in re.split(STRONG_SPLIT, text, flags=re.IGNORECASE):
        # Keep cutting until what is left is one task.
        while not re.fullmatch(FREE_TEXT, piece, re.IGNORECASE):
            found = re.search(WEAK_SPLIT, piece, re.IGNORECASE)
            if not found:
                break
            parts.append(piece[:found.start()])
            piece = piece[found.end():]
        parts.append(piece)
    return [p.strip(" .!?,") for p in parts if p.strip(" .!?,")]


class Planner:
    """Builds steps with the help of the chatbot (model) and the tool registry."""

    def __init__(self, chatbot):
        self.chatbot = chatbot
        self.tools = chatbot.tools

    def plan(self, request):
        """Return (steps, problem). A problem means nothing should be run."""
        parts = split_request(request)
        if not parts:
            return [], "Please type a message."
        if len(parts) > MAX_STEPS:
            return [], (f"That is {len(parts)} tasks. I can do at most {MAX_STEPS} at a time, "
                        "so I have not started any of them.")
        several = len(parts) > 1
        return [self.plan_step(part, position, several)
                for position, part in enumerate(parts)], None

    def plan_step(self, part, position, several=False):
        """Decide what one task needs. `position` is 0 for the first task."""
        intent, confidence, _ = self.chatbot.understand(part)
        guess = intent + (" (exact dataset example)" if confidence is None
                          else f" {confidence:.2f}")
        unsure = several and confidence is not None and confidence < MULTI_TASK_CONFIDENCE
        step = self.choose(part, position, intent, unsure)
        step.model = guess
        step.predicted, step.confidence = intent, confidence
        step.intent = step.intent or step.action
        step.destructive = self.is_destructive(step)
        return step

    def choose(self, part, position, intent, unsure=False):
        """Try the rules from most specific to least, then fall back to the model."""
        low = part.lower()

        def fits(pattern):
            return re.fullmatch(pattern, part, re.IGNORECASE)

        # 1. Requests that refer to an earlier result.
        if low in ("history delete", "delete history", "delete saved history"):
            return Step(part, "history")
        if fits(SAVE_RESULT) or (position > 0 and fits(BARE_NOTE)):
            return Step(part, "notes", {"action": "create"}, uses="text")
        if found := fits(SAVE_AS):
            return Step(part, "memory", {"key": found["key"].strip().lower()}, uses="value")
        if fits(SHOW_RESULT):
            return Step(part, "show", uses="show")
        for pattern, formula in MATHS:
            if found := fits(pattern):
                return Step(part, "calculator", {"formula": formula, "n": found[1]},
                            uses="number")
        # 2. "retrieve my saved name" -> the memory question "what is my name".
        if found := fits(RETRIEVE):
            return Step(part, "memory", {"request": f"what is my {found['key']}"})
        # 3. The existing tool rules (calculator, notes, files, analysis, help...).
        if found := self.tools.extract(part):
            name, params = found
            return Step(part, name, dict(params))
        if fits(ANALYSE_LAST):
            return Step(part, "analyze", {"text": part}, uses="file")
        if fits(r"(?:read|open|show)(?: it| that file| the file)(?: again)?"):
            return Step(part, "read_file", uses="file")
        # 4. Memory commands, tested against DryMemory so that nothing changes.
        if self.tools.memory and handle_command(DryMemory(), part) is not None:
            return Step(part, "memory", {"request": part})
        if fits(NO_TOOL):
            return Step(part, "unsupported", intent=UNKNOWN, by_model=True)
        # 5. The trained model. brain.py already applied the confidence threshold.
        if intent == UNKNOWN:
            return Step(part, "unsupported", intent=UNKNOWN, by_model=True)
        if intent in INTENT_TOOLS:
            params = {"text": part}
            if intent == "calculate":
                params["expression"] = to_expression(part)
            return Step(part, INTENT_TOOLS[intent], params, intent=intent, by_model=True)
        if unsure:
            return Step(part, "unsupported", intent=UNKNOWN, by_model=True)
        return Step(part, "chat", intent=intent, by_model=True)

    def is_destructive(self, step):
        """True if the step would delete saved information."""
        if step.action == "history":
            return True
        if step.action == "notes":
            return step.params.get("action") == "delete"
        if step.action == "memory" and "request" in step.params:
            return bool(re.fullmatch(DELETING, step.params["request"], re.IGNORECASE))
        return False
