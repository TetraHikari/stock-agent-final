"""Structured state for one agent run.

The midterm loop's only state was the growing `messages` list. Here the harness keeps a typed record of
what has been learned (facts), what was called and how it went (calls), what is still missing (pending),
and what it cost (tokens). Three things read it:
  * the loop's stop conditions (budget, loop detection, convergence),
  * context.py, which renders `working_memory()` into the system prompt every step, so compacted tool
    results are not lost,
  * the answer validator, which checks the final answer's numbers against `numbers`.
"""
import json
import re
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    step: int
    name: str
    args: dict                  # arguments as finally executed (after repairs)
    raw_args: str               # what the model actually sent
    status: str                 # ok | repaired | error | blocked
    notes: list                 # repairs / guardrail messages
    summary: str                # one-line digest, kept when the full result is compacted away
    output: str = ""            # the text the model saw


@dataclass
class AgentState:
    query: str
    intents: set = field(default_factory=set)        # from the router: price/return/news/screen/...
    mentioned: list = field(default_factory=list)    # tickers named in the question (by ticker or company name)
    wants_all: bool = False                          # "all eight", "rank", "each" -> every ticker needed
    step: int = 0
    calls: list = field(default_factory=list)
    facts: dict = field(default_factory=dict)        # fact text -> step learned (dict keeps order, no dupes)
    numbers: set = field(default_factory=set)        # every number seen in a tool result (for grounding)
    covered: set = field(default_factory=set)        # tickers with price/return data fetched
    news_searched: bool = False
    tools_offered: list = field(default_factory=list)
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    max_prompt_tokens: int = 0
    compactions: int = 0
    revisions: int = 0
    nudges: int = 0
    stop_reason: str = ""
    answer: str = None
    warnings: list = field(default_factory=list)

    # ---------------------------------------------------------------- bookkeeping
    def signature(self, name, args):
        return name + json.dumps(args, sort_keys=True)

    def previous(self, name, args):
        sig = self.signature(name, args)
        return [c for c in self.calls if self.signature(c.name, c.args) == sig]

    def add_fact(self, text):
        if text not in self.facts:
            self.facts[text] = self.step
            return True
        return False

    def add_numbers(self, obj):
        for x in re.findall(r"-?\d+(?:\.\d+)?", json.dumps(obj)):
            self.numbers.add(float(x))

    @property
    def total_tokens(self):
        return self.prompt_tokens + self.completion_tokens

    def pending(self):
        """What the question needs that has not been fetched yet (a cheap, rule-based to-do list)."""
        from .data import TICKERS
        todo = []
        need = TICKERS if self.wants_all else self.mentioned
        if "return" in self.intents:
            # "attempted" counts too: a lookup the harness refused (e.g. dates outside the data) is an answer
            tried = {c.args.get("ticker") for c in self.calls if c.status != "blocked"}
            missing = [t for t in need if t not in self.covered and t not in tried]
            if missing:
                todo.append("price/return data not fetched yet for: " + ", ".join(missing))
        if "news" in self.intents and not self.news_searched:
            todo.append("the question asks why / what happened: search_news has not been called yet")
        return todo

    def working_memory(self, max_facts=40):
        """Compact text block injected into the system prompt each step."""
        lines = ["## Working memory (maintained by the harness; trust it over older messages)"]
        facts = list(self.facts)[-max_facts:]
        lines.append("Facts learned so far:" if facts else "Facts learned so far: none yet.")
        lines += [f"- {f}" for f in facts]
        todo = self.pending()
        if todo:
            lines.append("Still missing:")
            lines += [f"- {t}" for t in todo]
        elif facts:
            lines.append("Still missing: nothing obvious. If the facts answer the question, answer now.")
        return "\n".join(lines)

    def to_record(self):
        return {
            "answer": self.answer, "stop_reason": self.stop_reason, "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "max_prompt_tokens": self.max_prompt_tokens, "compactions": self.compactions,
            "revisions": self.revisions, "nudges": self.nudges, "warnings": self.warnings,
            "intents": sorted(self.intents), "facts": list(self.facts),
            "trace": [{"step": c.step, "tool": c.name, "args": c.args, "raw_args": c.raw_args,
                       "status": c.status, "notes": c.notes, "summary": c.summary, "output": c.output}
                      for c in self.calls],
        }
