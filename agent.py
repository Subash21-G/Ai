"""G's agent (ARIVITHAI Technologies): runs the plan, checks each result and replies.

    message -> (answer to a pending question?) -> plan -> confirm deletions
            -> run each step -> check the result -> final reply

It remembers the last result only while G is open, so "save it" works.
Logs are only displayed; they are never written to disk.
"""

import math                  # checks that a calculated number is finite
import re                    # reads yes/no answers and file names

from brain import UNKNOWN
from feedback import LOW_CONFIDENCE, FeedbackCommands
from memory import handle_command, key_name, tidy
from planner import MULTI_TASK_CONFIDENCE, DryMemory, Planner
from tools import FILE_NAME, Result, show_number, to_expression

YES = {"yes", "y", "aama", "ama", "confirm"}
NO = {"no", "n", "illa", "cancel", "vendam"}


class Agent:
    """Holds the temporary context and any question G is waiting to have answered."""

    def __init__(self, chatbot, show_logs=True, output=print):
        """Use the chatbot's brain, memory and tools. `output` receives log lines."""
        self.chatbot = chatbot
        self.tools = chatbot.tools
        self.memory = chatbot.memory
        self.planner = Planner(chatbot)
        self.show_logs = show_logs
        self.output = output
        self.feedback = FeedbackCommands(chatbot)
        self.reset()

    def reset(self):
        """Forget the follow-up context and any open question."""
        self.context = {"text": None, "value": None, "file": None}
        self.feedback.last = []
        self.trace = []               # what was done for the last message, step by step
        self.waiting_yes = None       # steps waiting for "yes" before deleting
        self.waiting_info = None      # (steps, parameter name) waiting for information

    def log(self, message):
        """Show one line of what the agent is doing."""
        if self.show_logs:
            self.output(f"  [agent] {message}")

    # ------------------------------------------------------------ one message
    def handle(self, text):
        """Return (final reply, "") for one message. Same shape as Chatbot.respond."""
        # Pick up a model that was retrained in another window.
        self.chatbot.refresh()
        # Feedback commands are about the previous answer, so they do not replace it.
        if self.feedback.matches(text):
            return self.feedback.handle(text), ""
        self.feedback.last = []
        self.trace = []
        message = tidy(text)
        if not message:
            reply = "Please type a message."
        else:
            reply = self.answer_to_question(message)
            if reply is None:
                reply = self.new_request(message)
            self.chatbot.remember_turn(text, reply)
        return reply, ""

    def answer_to_question(self, message):
        """If G asked something, use this message as the answer. None means it is not one."""
        word = message.lower()
        if self.waiting_yes:
            steps, self.waiting_yes = self.waiting_yes, None
            if word in YES:
                self.log("deletion confirmed by the user")
                return self.execute(steps)
            self.log("deletion cancelled; nothing was run")
            if word in NO:
                return "Cancelled. Nothing was deleted or changed."
            # Anything else cancels too, and is then treated as a new request.
            return "Cancelled the deletion. " + self.new_request(message)

        if self.waiting_info:
            (steps, param), self.waiting_info = self.waiting_info, None
            if word in NO:
                return "Okay, cancelled."
            value = self.read_answer(param, message)
            if value is not None:
                steps[0].params[param] = value
                steps[0].uses = None
                self.log(f"got the missing '{param}', continuing")
                return self.confirm_or_execute(steps)
        return None

    def read_answer(self, param, message):
        """Check that an answer fits what was asked."""
        if param == "number":
            found = re.fullmatch(r"(?:note )?(\d{1,9})", message, re.IGNORECASE)
            return found[1] if found else None
        if param == "filename":
            return message if re.fullmatch(FILE_NAME, message, re.IGNORECASE) else None
        if param == "expression":
            return to_expression(message)
        # Note text: never save something that is clearly another request.
        intent, confidence, _ = self.chatbot.understand(message)
        sure = intent != UNKNOWN and (confidence is None or confidence >= MULTI_TASK_CONFIDENCE)
        command = (self.tools.extract(message) is not None
                   or handle_command(DryMemory(), message) is not None)
        return None if sure or command else message

    def new_request(self, message):
        """Plan a fresh request, then run it."""
        steps, problem = self.planner.plan(message)
        if problem:
            self.log(problem)
            return problem
        self.log(f"plan has {len(steps)} step(s)")
        for number, step in enumerate(steps, start=1):
            needs = ", needs an earlier result" if step.uses else ""
            self.log(f"  {number}. {step.action} <- {step.text!r}{needs}")
        return self.confirm_or_execute(steps)

    def confirm_or_execute(self, steps):
        """Ask before deleting anything; otherwise run the plan now."""
        targets = [t for t in (self.deletion_target(s) for s in steps if s.destructive) if t]
        if targets:
            self.waiting_yes = steps
            self.trace = [self.describe(step, "waiting", "Waiting for your confirmation.")
                          for step in steps]
            self.log("waiting for confirmation; nothing has been run yet")
            return (f"This will permanently delete {', '.join(targets)}. "
                    "Type yes to go ahead, or no to cancel.")
        return self.execute(steps)

    def deletion_target(self, step):
        """Describe what would be deleted, or None if there is nothing to delete."""
        if step.action == "history":
            return "all saved conversation history"
        if step.action == "notes":
            number = step.params.get("number")
            content = self.memory.get_note(int(number)) if number and self.memory else None
            return f"note {number} ({content})" if content else None
        request = step.params["request"].lower()
        if re.search(r"\b(?:everything|all)\b", request):
            return "ALL saved facts, notes, history and feedback"
        found = (re.search(r"\bnote(?: number)? ?#?(\d{1,9})", request)
                 or re.search(r"\bmy ([a-z ]+)$", request) or re.match(r"en (\w+)", request))
        if not found or not self.memory:
            return f"what you asked for ({request})"
        if found[1].isdigit():
            content = self.memory.get_note(int(found[1]))
            return f"note {found[1]} ({content})" if content else None
        key = key_name(found[1])
        value = self.memory.get_info(key)
        return f"your {key} ({value})" if value else None

    # ------------------------------------------------------------ running the plan
    def execute(self, steps):
        """Run steps in order, stop to ask if needed, and write the final reply."""
        done = []                 # (step, Result) for each step dealt with
        previous = None           # Result of the step just before
        for number, step in enumerate(steps, start=1):
            if step.uses and previous is not None and not previous.ok:
                result = Result(False, f"Skipped '{step.text}' because the step before it failed.")
                self.log(f"step {number}: SKIPPED")
            else:
                self.log(f"step {number}: intent={step.intent} (model said {step.model}) "
                         f"tool={step.action}")
                result = self.run_step(step, previous)
                status = "OK" if result.ok else "NEEDS INFO" if result.needs else "FAILED"
                self.log(f"step {number}: {status} -> {str(result.text).splitlines()[0]}")
                self.update_context(step, result)
            done.append((step, result))
            status = "done" if result.ok else "needs" if result.needs else "failed"
            self.trace.append(self.describe(step, status, str(result.text)))
            if result.needs:      # ask, and keep this and later steps for the answer
                self.waiting_info = (steps[number - 1:], result.needs)
                break
            previous = result
        self.record(done)
        return self.final_reply(done, len(steps))

    def describe(self, step, status, output):
        """One step as plain values: what was asked, decided, run and returned."""
        filename = step.used.get("filename") or step.params.get("filename")
        return {"text": step.text, "action": step.action, "intent": step.predicted,
                "confidence": step.confidence, "by_model": step.by_model,
                "file": filename if filename != "*" else None,
                "status": status, "output": output}

    def record(self, done):
        """Remember what was answered (for feedback) and queue unsure questions."""
        self.feedback.last = [{"question": step.text, "intent": step.predicted,
                               "confidence": step.confidence, "response": result.text}
                              for step, result in done]
        if not (self.feedback.review and self.feedback.store):
            return
        for step, result in done:
            unsure = step.predicted == UNKNOWN or (step.confidence is not None
                                                  and step.confidence < LOW_CONFIDENCE)
            # Only when the MODEL chose; explicit commands are not unsure questions.
            if step.by_model and unsure:
                number = self.feedback.store.queue_for_review(
                    step.text, step.predicted, step.confidence, result.text)
                if number:
                    self.log(f"saved for your review as feedback #{number}")

    def run_step(self, step, previous):
        """Fill in values from earlier results, run the tool and check the outcome."""
        source = dict(self.context)
        params = dict(step.params)
        try:
            if step.uses == "show":
                if not source["text"]:
                    return Result(False, "I have no result to show yet.")
                return Result(True, source["text"], source["value"])
            if step.uses == "text":
                if not source["text"]:
                    return Result(False, "Save what? I have no result yet.")
                params["text"] = source["text"][:500]
            elif step.uses == "number":
                if not isinstance(source["value"], float):
                    return Result(False, "I have no single number to work with yet.")
                params["expression"] = params.pop("formula").format(
                    v=show_number(source["value"]), n=params.pop("n"))
            elif step.uses == "value":
                if source["value"] is None:
                    return Result(False, "I have no single value to save yet.")
                value = source["value"]
                value = show_number(value) if isinstance(value, float) else value
                params = {"request": f"remember my {params['key']} is {value}"}
            elif step.uses == "file" and source["file"]:
                params["filename"] = source["file"]
            step.used = params

            if step.action == "chat":
                # Asking "what should I remember?" means nothing was done yet.
                return Result(step.intent != "memory_save",
                              self.chatbot.brain.reply(step.intent, step.text))
            if step.action == "unsupported":
                return Result(False, f"I can't do '{step.text}'. Say 'tools' to see what I can do.")
            if step.action == "history":
                self.memory.delete_history()
                return Result(not self.memory.list_history(), "Saved conversation history deleted.")
            # "forget everything" was confirmed here, so pass memory.py its own confirmation.
            if step.destructive and re.search(r"everything|all", params.get("request", "")):
                params["request"] = "forget everything confirm"
            result = self.tools.execute(step.action, params)
            return self.check(step, params, result)
        except Exception as error:
            # Any unexpected problem is reported as a failure, never as success.
            return Result(False, f"'{step.text}' failed unexpectedly ({type(error).__name__}).")

    def check(self, step, params, result):
        """Observe the result: confirm that what was reported really happened."""
        if not result.ok:
            return result
        if not result.text:
            return Result(False, f"'{step.text}' produced no result.")
        verified = True
        if step.action == "calculator":
            verified = isinstance(result.value, float) and math.isfinite(result.value)
        elif step.action == "notes" and params.get("action") == "create":
            # Read the note back from the database.
            verified = self.memory.get_note(result.value) == params["text"].strip()
        elif step.action == "notes" and params.get("action") == "delete":
            verified = self.memory.get_note(int(params["number"])) is None
        if verified:
            return result
        return Result(False, f"I could not confirm that '{step.text}' worked.")

    def update_context(self, step, result):
        """Remember the latest result, so that "it" means something."""
        told = (step.action in ("calculator", "analyze", "read_file", "time", "date")
                or (step.action == "chat" and step.intent.startswith("knowledge_"))
                or (step.action == "memory" and result.value is not None))
        if not told:
            return        # greetings, notes and "I will remember..." keep the earlier result
        if not result.ok:
            # Do not let "save it" pick up an older result after a failure.
            self.context.update(text=None, value=None)
            return
        self.context.update(text=result.text, value=result.value)
        filename = step.params.get("filename") or (self.context["file"] if step.uses == "file" else None)
        if filename and filename != "*":
            self.context["file"] = filename

    def final_reply(self, done, planned):
        """One step: its own text. Several: a numbered report with an honest count."""
        if planned == 1:
            return done[0][1].text
        lines = [f"{n}. {'' if r.ok else 'NOT DONE: '}{r.text}"
                 for n, (_, r) in enumerate(done, start=1)]
        completed = sum(r.ok for _, r in done)
        if len(done) < planned:
            lines.append(f"The remaining {planned - len(done)} step(s) are waiting for your answer.")
        lines.append(f"Completed {completed} of {planned} steps.")
        return "\n".join(lines)
