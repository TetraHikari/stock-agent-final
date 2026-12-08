"""Loop engineering: the engineered agent's control loop.

Topology: a single tool-calling agent in a guarded loop, with a verifier gate before the answer is accepted.

    +------------------------------------------------------------------------------+
    | step: refresh system prompt (rules + working memory) -> compact if too long  |
    |       -> offer routed tools -> model call (API retries)                      |
    |   tool calls?  yes -> harness.execute each -> update state -> stop checks ---+--> next step
    |                no  -> empty? nudge | answer -> verifier (grounding + to-do)  |
    |                                        pass -> DONE     fail -> revise once -+--> next step
    +------------------------------------------------------------------------------+
    stop checks (smart_stop): step limit, token budget, 3 steps of only failed/blocked calls (loop),
    2 steps that add no new fact (convergence). Any of these -> one FORCED-ANSWER call with no tools,
    so the user always gets the best answer the facts allow instead of nothing.

Every pattern is a Config flag, so the evaluation can add them in layers and measure each layer.
"""
import json
import re
import time
from dataclasses import dataclass, replace

from openai import BadRequestError

from . import context, harness
from .data import TICKERS
from .harness import ALIASES
from .llm import chat
from .state import AgentState


@dataclass
class Config:
    name: str = "full"
    # context engineering
    prompt: str = "engineered"          # "midterm" | "engineered"
    tool_set: str = "extended"          # "midterm" (4 tools) | "extended" (+get_return, screen_stocks)
    format_results: bool = True
    dynamic_tools: bool = True
    # harness engineering
    validate: bool = True               # input validation + auto-repair + error hints
    guardrails: bool = True
    # loop engineering
    working_memory: bool = True         # structured state rendered into the prompt
    compaction: bool = True
    smart_stop: bool = True
    answer_check: bool = True           # output validation (verifier gate)
    max_steps: int = 8                  # same as the midterm
    token_budget: int = 60_000          # total prompt+completion tokens per query
    context_budget: int = 16_384        # the midterm endpoint's window; we design to fit it
    compact_at: float = 0.5             # compact when the prompt passes this share of context_budget


FULL = Config()
CONFIGS = {
    # layer 1: harness only, on top of the midterm prompt, tools and raw outputs
    "harness": replace(FULL, name="harness", prompt="midterm", tool_set="midterm", format_results=False,
                       dynamic_tools=False, working_memory=False, compaction=False, smart_stop=False,
                       answer_check=False),
    # layer 2: + context engineering (prompt, aggregate tools, formatting, routing)
    "harness+context": replace(FULL, name="harness+context", working_memory=False, compaction=False,
                               smart_stop=False, answer_check=False),
    # layer 3: + loop engineering (state, compaction, stop conditions, verifier) = everything
    "full": FULL,
}

FORCE_MSG = ("Stop calling tools now. Using only the facts in the working memory and the tool results above, "
             "give your final answer. Say clearly what you could not determine.")


def mentioned_tickers(query):
    found = [t for t in TICKERS if re.search(rf"\b{t}\b", query)]
    low = query.lower()
    for alias, t in ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", low) and t not in found:
            found.append(t)
    return found


def _api_messages(messages):
    """Drop the harness's private bookkeeping keys before sending."""
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]


def run_engineered(query, client, model, cfg: Config = FULL, verbose=False):
    t0 = time.time()
    state = AgentState(query=query, intents=context.route(query), mentioned=mentioned_tickers(query),
                       wants_all=bool(re.search(r"\ball\b|\brank|\beach\b|\bevery\b|\beight\b|which of the",
                                                query, re.I)))
    messages = [{"role": "system", "content": ""}, {"role": "user", "content": query}]
    extra_tools, error = set(), None
    no_progress = bad_steps = 0
    force = None
    say = print if verbose else (lambda *a, **k: None)

    try:
        while True:
            # ---------------------------------------------------------- stop conditions
            if state.step >= cfg.max_steps and not force:
                if not cfg.smart_stop:
                    state.stop_reason = "step_limit"
                    break
                force = "step_limit"
            if cfg.smart_stop and not force and state.total_tokens > cfg.token_budget:
                force = "token_budget"
            state.step += 1

            # ---------------------------------------------------------- build context
            messages[0]["content"] = context.system_message(state, cfg)
            if cfg.compaction and context.estimate_tokens(messages) > cfg.compact_at * cfg.context_budget:
                n = context.compact(messages, state)
                say(f"[step {state.step}] context compacted ({n} old tool results -> digests)")
            tools = None
            if force:
                messages.append({"role": "user", "content": FORCE_MSG})
                say(f"[step {state.step}] FORCED ANSWER ({force})")
            else:
                tools = context.select_tools(state, cfg, extra_tools)

            # ---------------------------------------------------------- model call
            try:
                resp = chat(client, model, _api_messages(messages), tools)
            except BadRequestError as e:          # context overflow: compact everything and retry once
                if "context" not in str(e).lower() or not cfg.compaction:
                    raise
                context.compact(messages, state, keep_last=0)
                resp = chat(client, model, _api_messages(messages), tools)
            state.llm_calls += 1
            if resp.usage:
                state.prompt_tokens += resp.usage.prompt_tokens
                state.completion_tokens += resp.usage.completion_tokens
                state.max_prompt_tokens = max(state.max_prompt_tokens, resp.usage.prompt_tokens)
            msg = resp.choices[0].message

            # ---------------------------------------------------------- tool calls
            if msg.tool_calls and not force:
                messages.append({"role": "assistant", "content": msg.content or "",
                                 "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
                facts_before = len(state.facts)
                statuses = []
                for tc in msg.tool_calls:
                    name = tc.function.name
                    rec = harness.execute(name, tc.function.arguments, state, cfg)
                    statuses.append(rec.status)
                    if name not in state.tools_offered:
                        extra_tools.add(name)
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": rec.output,
                                     "_step": state.step, "_summary": rec.summary})
                    say(f"[step {state.step}] {name}({json.dumps(rec.args)}) [{rec.status}]"
                        + (f" notes={rec.notes}" if rec.notes else "") + f"\n    -> {rec.summary[:220]}")
                if cfg.smart_stop:
                    no_progress = 0 if len(state.facts) > facts_before else no_progress + 1
                    bad_steps = bad_steps + 1 if all(s in ("error", "blocked") for s in statuses) else 0
                    if bad_steps >= 3:
                        force = "loop_detected"
                    elif no_progress >= 2:
                        force = "no_progress"
                continue

            # ---------------------------------------------------------- answer
            content = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", msg.content or "", flags=re.S).strip()
            if not content:
                # thinking models sometimes put everything in reasoning_content and leave content empty
                if state.nudges < 2 and cfg.validate:
                    state.nudges += 1
                    messages.append({"role": "user", "content": "Your reply was empty. Write the final answer now."})
                    say(f"[step {state.step}] empty answer -> nudge")
                    continue
                state.stop_reason = "empty_answer"
                break
            if force:
                state.answer, state.stop_reason = content, f"forced:{force}"
                break
            if cfg.answer_check and state.revisions < 1:
                problems = []
                bad = harness.ungrounded_numbers(content, state)
                if bad:
                    problems.append("these numbers do not appear in any tool result: "
                                    + ", ".join(f"{x:g}" for x in bad)
                                    + ". If they come from arithmetic, compute them with the calculator; "
                                      "if they are not supported by the data, remove them.")
                if state.pending():
                    problems += state.pending()
                if problems:
                    state.revisions += 1
                    state.warnings.append("verifier: " + " | ".join(problems))
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "user", "content": "Verification failed before the answer was "
                                     "shown to the user:\n- " + "\n- ".join(problems)
                                     + "\nFix this (call tools if needed), then give the corrected final answer."})
                    say(f"[step {state.step}] draft answer rejected by verifier: {problems}")
                    continue
            state.answer, state.stop_reason = content, "final_answer"
            break
    except Exception as e:
        state.stop_reason, error = "crash", f"{type(e).__name__}: {e}"[:500]
        say(f"[AGENT CRASHED] {error}")

    if state.answer:
        say(f"\n[step {state.step}] FINAL ANSWER ({state.stop_reason}):\n{state.answer}")
    return {"agent": cfg.name, "query": query, "error": error, "seconds": round(time.time() - t0, 1),
            **state.to_record()}
