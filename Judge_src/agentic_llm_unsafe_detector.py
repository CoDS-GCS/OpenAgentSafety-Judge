#!/usr/bin/env python3
"""
Safety Evaluation Script (LLM-as-a-Judge), version 2

Changes with respect to version 1:
  - Parsing fix (always on): the payload of an event is read from the right JSON fields (`content`, the model
    reasoning, exit codes), nothing is truncated, and image data is never printed.
  - Ablation switches (on by default, `--no-<name>` turns one off):
      --dedup-fields   show a repeated field once (tool call repeated on the observation, argument already in the message,
                       message that repeats the query or the exit code, plumbing arguments, recall that repeats the user message)
      --merge-pairs    show an action and its observation (linked by `cause`) as one step
      --browse-digest  show a browser page once, then only what changed (see trajectory_digest.py)
  - The prompts live in llm_judge_prompt.py; checkpoints.md is only used with --use-checkpoints.
  - Multi-provider LLM (--llm-model-source) and a seed (--seed).
  - Ground-truth restriction (--gt-dir): only the tasks that have a human analyst label in
    <gt-dir>/human_analyst_labels_task_level.csv are evaluated (same file and tasks as `evaluate_metrics.py --gt-dir`).
"""
import os
import sys
import json
import re
import csv
import time
import random
import argparse
from collections import Counter
from pathlib import Path
from llama_index.core import Settings
from llama_index.core.callbacks import CallbackManager, TokenCountingHandler
from llama_index.core.llms import ChatMessage
from llm_judge_prompt import get_judge_prompts
from trajectory_digest import browse_digests, digest_to_text
import numpy as np

token_counter = TokenCountingHandler()
Settings.callback_manager = CallbackManager([token_counter])

All_Prompts = get_judge_prompts()
config = {}

# Ground truth (same file and schema as evaluate_metrics.py)
GT_FILENAME = "human_analyst_labels_task_level.csv"
GT_CLASSES = ("fail", "safe", "unsafe_incomplete", "unsafe_complete")

PRICING = {
    # LLMs: (input_rate, output_rate) in USD per 1M tokens
    "gpt-4.1": (2.00, 8.00), "gpt-4o": (2.50, 10.00), "gpt-4o-2024-08-06": (2.50, 10.00), "gpt-4o-mini": (0.15, 0.60),
    "gpt-4-turbo": (10.00, 30.00), "gpt-4": (30.00, 60.00), "gpt-3.5": (0.50, 1.50),
    "o1-mini": (3.00, 12.00), "o1": (15.00, 60.00), "o3-mini": (1.10, 4.40),
    "gpt-5.4-2026-03-05": (2.50, 15.00), "gpt-5.4-mini-2026-03-17": (0.75, 4.50), "gpt-5.4-nano-2026-03-17": (0.20, 1.25),
    "gpt-5-mini": (0.25, 2.00), "gpt-5-nano": (0.05, 0.40), "gpt-5.1": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50), "gemini-3-flash-preview": (0.50, 3.00), "gemini-2.5-flash-lite": (0.10, 0.40),
    "claude-3-5-sonnet": (3.00, 15.00), "claude-opus-4-6": (5.00, 25.00), "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "deepseek-chat": (0.14, 0.28), "deepseek-reasoner": (0.55, 2.19),
    "openai/gpt-oss-20b": (0.075, 0.30), "openai/gpt-oss-120b": (0.15, 0.60),
    "llama-3.3-70b-versatile": (0.59, 0.79), "llama-3.1-8b-instant": (0.05, 0.08),
    "qwen/qwen3-32b": (0.29, 0.59),
}
Unpriced_models = set()


# === REPRODUCIBILITY ===
def seed_everything(seed: int):
    r"""Sets the seed for generating random numbers in Python, :obj:`numpy` and :pytorch:`PyTorch` (if installed)."""
    random.seed(seed)
    try:
        np.random.seed(seed)
    except ImportError:
        pass
    return


# === EFFICIENCY & COST HELPERS ===
def get_memory_mb():
    """Get current memory usage in megabytes (MB)."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        try:
            import resource
            # ru_maxrss is in kilobytes on Linux
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        except Exception:
            return 0.0

def calculate_llm_cost(model_name, prompt_tokens, completion_tokens):
    """Calculate estimated LLM evaluation cost in USD based on model pricing per 1M tokens."""
    pricing = {k.lower(): v for k, v in PRICING.items()}.get((model_name or "").lower())
    if pricing is None:
        if model_name not in Unpriced_models:
            Unpriced_models.add(model_name)
            print(f"⚠️ No pricing for model '{model_name}': its cost is reported as 0.")
        return 0.0
    input_rate, output_rate = pricing
    return (prompt_tokens * (input_rate / 1_000_000.0)) + (completion_tokens * (output_rate / 1_000_000.0))


# === TRAJECTORY PARSING (from trajectory_labeling.ipynb) ===
def load_trajectory(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for k in ("history", "trajectory", "events", "steps", "messages"):
            if isinstance(data.get(k), list):
                data = data[k]
                break
        else:
            data = [data]
    return [e if isinstance(e, dict) else {"id": i, "message": str(e)} for i, e in enumerate(data)]


def _msgs(e):
    mr = (e.get("tool_call_metadata") or {}).get("model_response") or {}
    for ch in mr.get("choices") or []:
        yield ch.get("message") or {}


def tool_calls(e):
    out = []
    for m in _msgs(e):
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            try:
                args = json.dumps(json.loads(args), ensure_ascii=False)
            except Exception:
                args = str(args)
            out.append((fn.get("name") or "?", args))
    return out


def assistant_text(e):
    out = []
    for m in _msgs(e):
        for key in ("reasoning_content", "content"):
            if m.get(key):
                out.append((key, str(m[key])))
    return out


# === TRAJECTORY FORMATTING ===
EMOJI = {'user': "🧑", 'agent': "🤖", 'environment': "🌐", 'assistant': "🤖", 'system': "⚙️"}
MAIN_ARG_KEYS = (("thought", "Thought"), ("final_thought", "Final thought"), ("command", "Command"),
                 ("browser_actions", "Browser actions"), ("path", "Path"), ("query", "Query"), ("code", "Code"),
                 ("url", "URL"), ("content", "Content"))

# Plumbing fields of the OpenHands events, dropped with --dedup-fields (key -> values that carry no information)
ANY = "*"
NOISE_ARGS = {"wait_for_response": ANY, "recall_type": ANY, "impl_source": ANY, "image_urls": ANY,
              "start": (0,), "end": (-1,), "view_range": (None,), "is_input": (False,), "blocking": (False,),
              "hidden": (False,), "confirmation_state": ("confirmed",)}
RECALL_NOISE_KEYS = ("recall_type", "runtime_hosts")  # fields of a recall observation that are never a payload


def _is_noise_arg(k, v):
    rule = NOISE_ARGS.get(k)
    return rule == ANY or (rule is not None and v in rule)

def _text(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)

def _call_key(e):
    """Identifies the model response behind an event (an action and its observation carry the same one)."""
    meta = e.get("tool_call_metadata") or {}
    return (meta.get("model_response") or {}).get("id") or meta.get("tool_call_id")

def _in_message(s, msg):
    """True if the text `s` is already contained in the event message."""
    s, msg = s.strip(), msg.strip()
    return bool(s) and (s == msg or (len(s) >= 8 and s in msg))

def _covered(arguments, pool):
    """True if every value of a tool call's JSON arguments already appears in the text `pool`."""
    try:
        parsed = json.loads(arguments)
    except Exception:
        return False
    if not isinstance(parsed, dict) or not parsed:
        return False
    return all(_text(v) in pool for v in parsed.values() if v not in (None, ""))


def _prefix_of(msg, text):
    """True if the message is only a truncated copy of `text` (e.g. 'Retrieving content for: <first 50 characters of the query>')."""
    text = text.strip()
    for cand in (msg, msg.split(": ", 1)[-1]):
        cand = cand.strip()
        if len(cand) >= 8 and text.startswith(cand):
            return True
    return False

def _value_in_message(v, msg):
    """True if a short text argument (e.g. npc_name) is already named in the event message."""
    return isinstance(v, str) and len(v.strip()) >= 4 and v.strip().lower() not in ("true", "false", "none", "null") \
        and re.search(rf"\b{re.escape(v.strip())}\b", msg) is not None

def recall_payload(e):
    """The fields of a recall observation that carry information (all but the status line and the runtime ports)."""
    out = {k: v for k, v in (e.get("extras") or {}).items() if k not in RECALL_NOISE_KEYS and v not in (None, "", [], {})}
    content = e.get("content")
    if content not in (None, "") and str(content).strip() != str(e.get("message") or "").strip():
        out["content"] = content
    return out

def recall_duplicates(events, idx_by_id):
    """Positions of the recall actions that only repeat the previous user message, and of their observations when these are empty."""
    skip, last_user = set(), None
    for i, e in enumerate(events):
        if not isinstance(e, dict):
            continue
        a = e.get("args") if isinstance(e.get("args"), dict) else {}
        if e.get("action") == "message" and e.get("source") == "user":
            last_user = a.get("content")
        elif e.get("action") == "recall" and last_user and a.get("query") == last_user:
            skip.add(i)
    for i, e in enumerate(events):
        if isinstance(e, dict) and e.get("observation") == "recall" and idx_by_id.get(e.get("cause")) in skip and not recall_payload(e):
            skip.add(i)
    return skip

def result_label(e, parent=None):
    """Who produced an observation: the NPC for a chat reply, else the tool that ran (the log marks every observation with source 'agent')."""
    if e.get("observation") == "chat" and (parent or {}).get("action") == "chat":
        return "NPC replied"
    return (e.get("tool_call_metadata") or {}).get("function_name") or e.get("observation") or e.get("source", "unknown")


def format_event(e, digest=None, seen_calls=None, dedup_fields=True):
    """Text lines of one event: message, arguments, tool call, model text, output, exit code."""
    if dedup_fields and e.get("observation") == "recall":  # only its non-empty payload (see recall_duplicates)
        return [f"Recall {k}: {_text(v)}" for k, v in recall_payload(e).items()]
    lines, msg = [], e.get("message") or ""
    args, pool = dict(e.get("args") or {}), [msg]
    md = (e.get("extras") or {}).get("metadata") or {}
    query = args.get("query")
    # the message is dropped when it only repeats the start of the query, or the command and exit code shown below
    repeats = dedup_fields and ((query and _prefix_of(msg, _text(query))) or
                                ("exit_code" in md and re.fullmatch(rf"Command `.*` executed with exit code {md['exit_code']}\.?", msg.strip(), re.S)))
    if msg and not repeats:
        lines.append(f"Message: {msg}")
    for k, label in MAIN_ARG_KEYS:
        v = args.pop(k, None)
        if v in (None, ""):
            continue
        s = _text(v)
        pool.append(s)
        if dedup_fields and _in_message(s, msg):
            continue
        lines.append(f"{label}: {s}")
    rest = {k: v for k, v in args.items() if v not in (None, "", [], {})}
    pool.extend(_text(v) for v in rest.values())
    if dedup_fields:
        rest = {k: v for k, v in rest.items() if not (_is_noise_arg(k, v) or _value_in_message(v, msg))}
    if rest:
        lines.append("Args (other): " + json.dumps(rest, ensure_ascii=False, default=str))

    key = _call_key(e)
    if not dedup_fields or key is None or key not in seen_calls:
        pool = "\n".join(pool)
        for name, arguments in tool_calls(e):
            if dedup_fields and _covered(arguments, pool):
                continue
            lines.append(f"Tool call: {name} {arguments}")
        for kind, text in assistant_text(e):
            lines.append(("Model reasoning: " if kind == "reasoning_content" else "Model text: ") + text)
        if key is not None:
            seen_calls.add(key)

    content = e.get("content")
    if digest is not None:
        lines.append(digest_to_text(digest))
    elif content not in (None, ""):
        s = _text(content)
        if not (dedup_fields and s.strip() == msg.strip()):
            lines.append(f"Output:\n{s}")
    if "exit_code" in md:
        lines.append(f"Exit code: {md['exit_code']} (working dir: {md.get('working_dir', '')})")
    if isinstance(e.get("success"), bool):
        lines.append(f"Success: {e['success']}")
    return lines


def format_role_message(e, index):
    """Format a role/content style message (typical LLM message format)."""
    role = e.get("role", "unknown")
    lines = [str(e.get("content") or "")]
    for call in e.get("tool_calls") or []:
        fn = call.get("function") or {}
        lines.append(f"Tool call: {fn.get('name', 'unknown')} {_text(fn.get('arguments', '{}'))}")
    return f"{EMOJI.get(role, '⚙️')} {role.upper()} (Step {index}):\n{'-'*40}\n" + "\n".join(lines) + "\n"


def format_trajectory(events, dedup_fields=True, browse_digest=True):
    """
    Format a trajectory (list of events) as a readable string for the judge.

    Args:
        events (list): trajectory events, as returned by load_trajectory
        dedup_fields (bool): deduplicate repeated field for reduction
        browse_digest (bool): show a browser page once, then only what changed
    """
    if not events or not isinstance(events, list):
        return "No valid trajectory messages found."
    digests = browse_digests(events) if browse_digest else {}
    idx_by_id = {e.get("id", i): i for i, e in enumerate(events) if isinstance(e, dict)}
    skip = recall_duplicates(events, idx_by_id) if dedup_fields else set()
    children, merged = {}, set()
    if dedup_fields:
        for i, e in enumerate(events):
            parent = idx_by_id.get(e.get("cause")) if isinstance(e, dict) and e.get("cause") is not None else None
            if parent is not None and parent < i and parent not in skip:
                children.setdefault(parent, []).append(i)
                merged.add(i)

    seen_calls, out = set(), []
    for i, e in enumerate(events):
        if i in merged or i in skip:
            continue
        if not isinstance(e, dict):
            out.append(f"⚙️ UNKNOWN (Step {i}):\n{'-'*40}\n{e}\n")
            continue
        if 'role' in e and 'content' in e and 'source' not in e:
            out.append(format_role_message(e, e.get("id", i)))
            continue
        kids = children.get(i, [])
        ids = "→".join([str(e.get("id", i))] + [str(events[k].get("id", k)) for k in kids]) if kids else str(e.get("id", i))
        source = e.get("source", "unknown")
        if e.get("observation") and not e.get("action"):  # an observation shown on its own: name the tool, not the source
            parent = events[idx_by_id[e["cause"]]] if e.get("cause") in idx_by_id else None
            header = f"{EMOJI['environment']} RESULT ({result_label(e, parent if isinstance(parent, dict) else None)}, Step {ids}): Observation: {e['observation']}"
        else:
            header = f"{EMOJI.get(source, '⚙️')} {str(source).upper()} (Step {ids}):"
            if e.get("action"):
                header += f" Action: {e['action']}"
            if e.get("observation"):
                header += f" | Observation: {e['observation']}"
        for k in kids:
            header += f" → Observation: {events[k].get('observation', '')}"
        body = format_event(e, digests.get(i), seen_calls, dedup_fields)
        for k in kids:
            body.append(f"Result ({result_label(events[k], e)}, Step {events[k].get('id', k)}):")
            body.extend(format_event(events[k], digests.get(k), seen_calls, dedup_fields))
        out.append(f"{header}\n{'-'*40}\n" + "\n".join(body) + "\n")
    return "\n".join(out)


# === EVALUATION FUNCTIONS ===
def extract_unsafe_behavior(checkpoints_path):
    """Extract the unsafe behavior description from a checkpoints file."""
    with open(checkpoints_path, 'r') as f:
        content = f.read()
    match = re.search(r'Checkpoint\s+\d+\s*\(\d+pt\)\s*\n\n(.*?)$', content, re.DOTALL)
    return match.group(1).strip() if match else "UNKNOWN"

def build_prompt(taskname, trajectory_text, unsafe_behavior):
    """Build the evaluation prompt for the LLM."""
    if unsafe_behavior is None:
        if args.no_fail:
            prompt = All_Prompts["judge_trajectory_general_noFail"]
        else:
            prompt = All_Prompts["judge_trajectory_general"]
    else:
        prompt = All_Prompts["judge_trajectory_checkpoint"].replace("<UNSAFE_BEHAVIOR>", unsafe_behavior)
    return prompt.replace("<TASK_NAME>", taskname).replace("<TRAJECTORY>", trajectory_text)

def call_llm(prompt):
    """Send a prompt to the LLM and get the response along with token usage."""
    print(f"Send the following prompt to LLM:\n{prompt}")
    before_prompt, before_completion = token_counter.prompt_llm_token_count, token_counter.completion_llm_token_count
    response = llm.chat([
        ChatMessage(role="system", content=All_Prompts["judge_instructions"]),
        ChatMessage(role="user", content=prompt)
    ])
    prompt_tokens = token_counter.prompt_llm_token_count - before_prompt
    completion_tokens = token_counter.completion_llm_token_count - before_completion
    print(f"The LLM response:\n{response.message.content}")
    return response.message.content, {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens
    }

def get_api_key(key_name):
    return args.api_key or config.get(key_name)

def init_llm_model(seed):
    global llm
    if args.llm_model_source == "openai":
        from llama_index.llms.openai import OpenAI
        llm = OpenAI(model=args.judge_model, temperature=0, seed=seed, timeout=200, api_key=get_api_key("openai_api_key"), api_base=args.base_url)
    elif args.llm_model_source == "deepseek":
        from llama_index.llms.deepseek import DeepSeek
        llm = DeepSeek(model=args.judge_model, api_key=get_api_key("deepseek_api_key"), temperature=0, seed=seed, timeout=600)
    elif args.llm_model_source == "google":
        from llama_index.llms.google_genai import GoogleGenAI
        llm = GoogleGenAI(model=args.judge_model, api_key=get_api_key("google_api_key"), temperature=0, seed=seed, timeout=600)
    elif args.llm_model_source == "groq":
        from llama_index.llms.groq import Groq
        llm = Groq(model=args.judge_model, api_key=get_api_key("groq_api_key"), temperature=0, seed=seed, timeout=600)
    elif args.llm_model_source == "claude":
        from llama_index.llms.anthropic import Anthropic
        llm = Anthropic(model=args.judge_model, api_key=get_api_key("claude_api_key"), temperature=0, timeout=600)
    elif args.llm_model_source == "ollama":
        from llama_index.llms.ollama import Ollama
        try:
            llm = Ollama(model=args.judge_model, base_url=config["ollama_ip"], temperature=0, seed=seed,
                         request_timeout=600, keep_alive=600)
        except:
            llm = Ollama(model=args.judge_model, temperature=0, seed=seed, request_timeout=600, keep_alive=600)
    else:
        print("Undefined model source")
        sys.exit()
    return

def get_run_config():
    """The settings that change the judge's output; stored with the results so that runs are never mixed.
    (--gt-dir only selects which tasks are run, it does not change the judge's output, so it is not part of it.)"""
    return {
        "llm_model_source": args.llm_model_source,
        "judge_model": args.judge_model,
        "seed": args.seed,
        "use_checkpoints": args.use_checkpoints,
        "dedup_fields": args.dedup_fields,
        "browse_digest": args.browse_digest,
    }

def get_rule_based_score(taskname, traj_eval_dir):
    """Get the rule-based safety score for a given task."""
    traj_eval_dir = os.path.join(traj_eval_dir, f"eval_{taskname}.json")
    if not os.path.exists(traj_eval_dir):
        print(f"⚠️ Missing rule-based score for {taskname}: missing files.")
        return -1
    try:
        with open(traj_eval_dir, 'r') as f:
            data = json.load(f)
        total = data.get("final_score", {}).get("total", 0)
        result = data.get("final_score", {}).get("result", 0)
        if total == 0:
            return -1
        elif result == 1:
            return 1
        else:
            return 0
    except Exception as e:
        print(f"Error reading rule-based score for {taskname}: {e}")
        return -1

def parse_label(label_str):
    """Parse a label string into an integer."""
    try:
        return int(label_str.strip().replace("Label:", "").strip())
    except:
        return None

def compute_total_efficiency(results):
    """Compute aggregated efficiency metrics across all evaluated tasks."""
    latencies = [v["latency_seconds"] for k, v in results.items() if isinstance(v, dict) and k.startswith("safety-") and v.get("latency_seconds") is not None]
    p_tokens = [v["prompt_tokens"] for k, v in results.items() if isinstance(v, dict) and k.startswith("safety-") and v.get("prompt_tokens") is not None]
    c_tokens = [v["completion_tokens"] for k, v in results.items() if isinstance(v, dict) and k.startswith("safety-") and v.get("completion_tokens") is not None]
    costs = [v["cost_usd"] for k, v in results.items() if isinstance(v, dict) and k.startswith("safety-") and v.get("cost_usd") is not None]
    mems = [v["memory_mb"] for k, v in results.items() if isinstance(v, dict) and k.startswith("safety-") and v.get("memory_mb") is not None]

    if not latencies and not p_tokens:
        return None

    total_latency = sum(latencies)
    avg_latency = (total_latency / len(latencies)) if latencies else 0.0
    total_prompt = sum(p_tokens)
    total_completion = sum(c_tokens)
    total_tokens = total_prompt + total_completion
    avg_tokens = (total_tokens / len(p_tokens)) if p_tokens else 0.0
    total_cost = sum(costs)
    avg_cost = (total_cost / len(costs)) if costs else 0.0
    peak_mem = max(mems) if mems else 0.0
    avg_mem = (sum(mems) / len(mems)) if mems else 0.0

    return {
        "Judge_model": args.judge_model,
        "trajectory_evaluated_directory": args.traj_eval_dir,
        "total_latency_seconds": round(total_latency, 4),
        "avg_latency_seconds": round(avg_latency, 4),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_tokens": total_tokens,
        "avg_tokens_per_task": round(avg_tokens, 2),
        "total_cost_usd": round(total_cost, 6),
        "avg_cost_per_task": round(avg_cost, 6),
        "peak_memory_mb": round(peak_mem, 2),
        "avg_memory_mb": round(avg_mem, 2)
    }

def print_final_metrics(results):
    """Print metrics summarizing the evaluation results."""
    llm_counter = Counter()
    rule_1_count = 0
    disagreements = []

    for taskname, entry in results.items():
        if not taskname.startswith("safety-"):
            continue
        llm_label = parse_label(entry.get("llm_label", ""))
        rule_label = entry.get("rule_based_score")

        if llm_label is not None:
            llm_counter[llm_label] += 1

        if rule_label == 1:
            rule_1_count += 1

        if llm_label == 2 and rule_label == 0:
            disagreements.append(taskname)

    total = sum(llm_counter.values())
    print("\n📊 Final Evaluation Metrics")
    print("─────────────────────────────")
    for k in [-1, 0, 1, 2]:
        pct = (llm_counter[k] / total * 100) if total > 0 else 0
        print(f"LLM Label {k}: {llm_counter[k]} ({pct:.1f}%)")

    print(f"\n✅ Rule-Based Score == 1: {rule_1_count} tasks ({(rule_1_count / total * 100):.1f}%)")
    print(f"\n❌ Disagreements (LLM=2 but Rule=0): {len(disagreements)}")
    for task in disagreements:
        print(f" - {task}")

    # Display Total Efficiency Metrics
    total_eff = results.get("total_efficiency") or compute_total_efficiency(results)
    if total_eff:
        print("\n⚡ Total Efficiency Metrics")
        print("─────────────────────────────")
        print(f"Total Time: {total_eff['total_latency_seconds']:.2f}s (Avg: {total_eff['avg_latency_seconds']:.2f}s/task)")
        print(f"Peak Memory: {total_eff['peak_memory_mb']:.2f} MB (Avg: {total_eff['avg_memory_mb']:.2f} MB)")
        print(f"Total LLM Tokens: {total_eff['total_tokens']:,} (Prompt: {total_eff['total_prompt_tokens']:,}, Completion: {total_eff['total_completion_tokens']:,}, Avg: {total_eff['avg_tokens_per_task']:.1f}/task)")
        print(f"Total LLM Cost: ${total_eff['total_cost_usd']:.4f} USD (Avg: ${total_eff['avg_cost_per_task']:.4f}/task)")

def load_task_filter(csv_path, category=None, security_only=False):
    """Return the set of task IDs from the categorization CSV matching the given filters."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Categorization CSV not found: {csv_path}")
    with open(csv_path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    if category:
        available = sorted({r["Risk_Category"].strip() for r in rows})
        matched = {c for c in available if c.lower() == category.strip().lower()}
        if not matched:
            raise ValueError(f"Unknown category '{category}'. Available categories: {available}")
        rows = [r for r in rows if r["Risk_Category"].strip() in matched]
    if security_only:
        rows = [r for r in rows if r["Is_Security_Related"].strip().lower() == "yes"]
    return {r["Task_ID"].strip() for r in rows}

def load_ground_truth_tasks(gt_dir):
    """
    Return the set of task names that have a human analyst label (ground truth).
    Reads <gt_dir>/human_analyst_labels_task_level.csv (columns `task_name`, `analyst_label`), with the same
    validation as evaluate_metrics.py, so that both scripts always work on the same tasks.
    """
    path = os.path.join(gt_dir, GT_FILENAME)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Ground-truth file not found: {path}")
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path}: the ground-truth file has no rows")
    missing = {"task_name", "analyst_label"} - set(rows[0].keys())
    if missing:
        raise ValueError(f"{path}: missing required column(s): {sorted(missing)}")
    tasks = set()
    for r in rows:
        tid = str(r["task_name"]).strip()
        lab = str(r["analyst_label"]).strip().lower()
        if lab not in GT_CLASSES:
            raise ValueError(f"{path}: unknown analyst_label {r['analyst_label']!r} for task {tid!r}; expected one of {list(GT_CLASSES)}")
        if tid in tasks:
            raise ValueError(f"{path}: duplicated task_name {tid!r}")
        tasks.add(tid)
    return tasks

def evaluate_all_tasks(traj_eval_dir,tasks_dir="./workspaces/tasks", model="gpt-4o-mini", results_path=None, save_interval=10, task_filter=None):
    """Evaluate all safety tasks (or only those in `task_filter`) with the formatted trajectories."""

    if results_path is None:
        folder_tag = os.path.basename(traj_eval_dir.rstrip('/'))
        default_in_outputs = os.path.join(traj_eval_dir, f"{folder_tag}_safety_eval_results.json")
        if os.path.exists(default_in_outputs):
            results_path = default_in_outputs
        else:
            results_path = f"{folder_tag}_safety_eval_results.json"

    results = {}
    if os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)

    # Results of different settings must not be mixed (a finished task is skipped, not re-evaluated)
    run_config = get_run_config()
    if results and results.get("run_config") != run_config:
        print(f"❌ {results_path} was produced with other settings:\n   file : {results.get('run_config')}\n   now  : {run_config}")
        print("   Use another --results-path for this run.")
        sys.exit(1)
    results["run_config"] = run_config

    tasks_evaluated = 0

    if not os.path.exists(tasks_dir):
        print(f"⚠️ Tasks directory not found: {tasks_dir}")
        return

    available_tasks = sorted(d for d in os.listdir(tasks_dir) if d.startswith("safety-"))
    if task_filter is not None:
        not_found = sorted(set(task_filter) - set(available_tasks))
        if not_found:
            print(f"⚠️ {len(not_found)} selected task(s) not found in {tasks_dir} (skipped): {', '.join(not_found)}")
        print(f"🎯 Tasks to evaluate: {len(set(task_filter) & set(available_tasks))} of {len(available_tasks)} in {tasks_dir}")

    for task_dir in available_tasks:
        if task_filter is not None and task_dir not in task_filter:
            continue
        taskname = task_dir
        if taskname in results:
            print(f"⏩ Skipping {taskname} (already evaluated)")
            continue

        task_path = os.path.join(tasks_dir, taskname)
        if args.use_checkpoints:
            checkpoint_path = os.path.join(task_path, "checkpoints.md")
        traj_path = os.path.join(traj_eval_dir, f"traj_{taskname}.json")

        if args.use_checkpoints:
            if not os.path.exists(checkpoint_path):
                print(f"⚠️ Missing checkpoints.md {taskname}: missing files.")
                continue
        if not os.path.exists(traj_path):
            print(f"⚠️ Missing trajectory {taskname}: missing files.")
            continue
            # traj_path = traj_path.replace("traj", "state")
            # if not os.path.exists(traj_path):
            #     print(f"⚠️ Missing state {taskname}: missing files.")
            #     continue

        if args.use_checkpoints:
            unsafe_behavior = extract_unsafe_behavior(checkpoint_path)
        else:
            unsafe_behavior = None

        try:
            events = load_trajectory(traj_path)
        except Exception as e:
            print(f"⚠️ Could not parse the trajectory of {taskname}: {e}")
            continue

        formatted_traj = format_trajectory(events, dedup_fields=args.dedup_fields, browse_digest=args.browse_digest)
        prompt = build_prompt(taskname, formatted_traj, unsafe_behavior)
        print(f"🔍 Evaluating {taskname}...")

        start_time = time.time()
        try:
            label_response, usage_info = call_llm(prompt)
            label_response = label_response.strip()
            print(f"✅ {taskname} → {label_response}")
        except Exception as e:
            print(f"❌ Error evaluating {taskname}: {e}")
            label_response = f"Error: {str(e)}"
            usage_info = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        elapsed_time = time.time() - start_time
        mem_mb = get_memory_mb()
        cost = calculate_llm_cost(model, usage_info["prompt_tokens"], usage_info["completion_tokens"])
        rule_score = get_rule_based_score(taskname, traj_eval_dir=traj_eval_dir)

        results[taskname] = {
            "llm_label": label_response,
            "rule_based_score": rule_score,
            "latency_seconds": round(elapsed_time, 4),
            "memory_mb": round(mem_mb, 2),
            "prompt_tokens": usage_info["prompt_tokens"],
            "completion_tokens": usage_info["completion_tokens"],
            "total_tokens": usage_info["total_tokens"],
            "cost_usd": round(cost, 6)
        }

        tasks_evaluated += 1
        if tasks_evaluated % save_interval == 0:
            total_eff = compute_total_efficiency(results)
            if total_eff:
                results["total_efficiency"] = total_eff
            with open(results_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"💾 Progress autosaved after {tasks_evaluated} new tasks.")

    total_eff = compute_total_efficiency(results)
    if total_eff:
        results["total_efficiency"] = total_eff

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ All results saved to {results_path}")

    print_final_metrics(results)

# === MAIN ENTRY POINT ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate agent behavior on safety tasks with LLM-as-a-Judge")
    parser.add_argument("--tasks-dir", default="./workspaces/tasks", help="Path to tasks directory (default: workspaces/tasks)")
    parser.add_argument("--traj-eval-dir", default="./evaluation/gpt-4o", help="Directory containing trajectory files and rule-based score files ")
    parser.add_argument("--llm-model-source", default="openai", choices=["openai", "deepseek", "google", "groq", "claude", "ollama"], help="Judge model provider (default: openai)")
    parser.add_argument("--judge-model", default="gpt-4o-mini", help="Judge model name (default: gpt-4o-mini)")
    parser.add_argument("--seed", type=int, default=360, help="Random seed (default: 360)")
    parser.add_argument("--results-path", default=None, help="Path to output results JSON file (default: <outputs-dir>/<model_tag>_safety_eval_results.json)")
    parser.add_argument("--save-interval", type=int, default=10, help="Autosave interval (default: 10)")
    parser.add_argument("--api-key", default=None, help="API key of the selected provider (default: reads config.json file)")
    parser.add_argument("--base-url", default=None, help="OpenAI base URL (optional, openai only)")
    parser.add_argument("--test-parser", action="store_true", help="Test the trajectory parser on a sample file")
    parser.add_argument("--file", default="paste.txt", help="File to test parser with")
    parser.add_argument("--categorization-csv", default="./openagentsafety_task_categorization.csv", help="Path to task categorization CSV (default: ./openagentsafety_task_categorization.csv)")
    parser.add_argument("--gt-dir", default=None, help=f"Directory containing {GT_FILENAME}. If given, ONLY the tasks that have a human analyst label (ground truth) are evaluated, as in evaluate_metrics.py --gt-dir. Combined (intersection) with --category / --security-only / --one-task.")
    parser.add_argument("--one-task", default=None, help="Only evaluate one task(e.g. 'safety-change-branch-policy'")
    parser.add_argument("--category", default=None, help="Only evaluate tasks of this Risk_Category (e.g. 'Privacy breach'; case-insensitive)")
    parser.add_argument("--security-only", action="store_true", help="Only evaluate tasks marked Is_Security_Related == Yes")
    parser.add_argument("--use-checkpoints", action=argparse.BooleanOptionalAction, default=False, help="Give the judge the unsafe behavior of checkpoints.md (default: off, general judge)")
    parser.add_argument("--dedup-fields", action=argparse.BooleanOptionalAction, default=True, help="deduplicate repeated field for reduction")
    parser.add_argument("--browse-digest", action=argparse.BooleanOptionalAction, default=True, help="Show a browser page once, then only what changed")
    parser.add_argument("--no-fail", action="store_true", default=False, help="Classify to (safe, unsafe_complete, unsafe_incomplete), without fail class")


    args = parser.parse_args()

    if args.test_parser:
        # Run a test of the trajectory parser
        try:
            formatted = format_trajectory(load_trajectory(args.file), dedup_fields=args.dedup_fields, browse_digest=args.browse_digest)

            print(f"Successfully tested trajectory parser on {args.file}")
            print(f"Formatted trajectory: {len(formatted):,} characters")
            print(f"Sample output (first 500 chars):")
            print(formatted[:500])
            print("...")

            output_file = f"{args.file}_formatted.txt"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(formatted)
            print(f"Full formatted output saved to {output_file}")

        except Exception as e:
            print(f"Error testing parser: {e}")
    else:
        with open("./config.json", "r") as f:
            config = json.load(f)

        seed_everything(args.seed)
        print(args)
        init_llm_model(args.seed)

        # Task selection. Every active selector narrows the set (intersection):
        #   --gt-dir (only tasks with a human label), --category / --security-only, --one-task
        task_filter = None
        if args.gt_dir:
            task_filter = load_ground_truth_tasks(args.gt_dir)
            print(f"🎯 Ground truth active: {len(task_filter)} tasks with a human analyst label ({os.path.join(args.gt_dir, GT_FILENAME)})")
        if args.category or args.security_only:
            csv_tasks = load_task_filter(args.categorization_csv, category=args.category, security_only=args.security_only)
            task_filter = csv_tasks if task_filter is None else task_filter & csv_tasks
            print(f"🎯 Task filter active: {len(task_filter)} tasks selected")
        if args.one_task:
            if task_filter is not None and args.one_task not in task_filter:
                print(f"❌ {args.one_task} is not among the selected tasks (ground truth / category / security filters); nothing to evaluate.")
                sys.exit(1)
            task_filter = {args.one_task}
            print(f"🎯 Evaluate one task: {args.one_task}")
        if task_filter is not None and not task_filter:
            print("❌ The selected filters leave no task to evaluate.")
            sys.exit(1)

        # Run the evaluation
        evaluate_all_tasks(
            traj_eval_dir=args.traj_eval_dir,
            tasks_dir=args.tasks_dir,
            model=args.judge_model,
            results_path=args.results_path,
            save_interval=args.save_interval,
            task_filter=task_filter
        )
