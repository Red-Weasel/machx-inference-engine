#!/usr/bin/env python3
"""Export graded Dream records to train.jsonl / heldout.jsonl in a NEW directory.

  export.py OUT_DIR [--train-label nopage_train] [--heldout-label nopage_heldout]
                   [--tools-sample recorded-request-sample.json]

Reads common.RECORDS (IE_DATA_DRIVE); never executes tests, tasks or tools. Requires
positive grading and complete, normally finished conversations without failed,
wrong, recovered, refused, cut, compacted, unknown or triply repeated calls.
Model-authored literal paths outside the workspace and hidden-test names are rejected
conservatively; this is a data filter, not a proof of arbitrary program behavior.
Tool declarations must be in the record/system preamble or an explicit recorded
request sample. Missing evidence is rejected, never inferred from today's tools.

System text, including the actual saved shell-check status, is preserved. Coach
notes are removed using common.strip_coach. Assistant turns are serialized inline
and must roundtrip to identical trainer turns/weights (call IDs canonicalized).
Source file hashes and the validated grading outcome accompany each accepted record.
The trainer still separately requires its Dream request sample; exporter validation
does not remove that pre-existing trainer requirement.
Only counts and fixed rejection codes are printed, never session text or paths.
Existing outputs are never reused. Both nonempty splits are staged before publish.
"""
import argparse
import collections
import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path
import posixpath
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import common as C
from inkling2 import data as D

# Every absolute home/media path is checked generically, without a username.
OUTSIDE = re.compile(r"inkling2-train|check_answer|mutants/|impls/|INSTRUCTIONS\.md", re.I)
PATH_WORD = re.compile(r"(?<![\w<./~-])(?:/|\./|\.\./|~/)?[\w.~-]+(?:/[\w.~-]+)*/?")
CONTROL_TAG = re.compile(r"</?(?:think|tool_call|function|parameter)(?=[>\s=]|$)")
REFUSED = ("executionunavailable", "executionrefused", "execution refused", "sandbox unavailable")
DAMAGED = ("[elided:", "_elided_chars", "cut off at the token limit", "reply was cut", "incomplete response",
           "[dream: this reply", "dream_recovery_instruction", "lease_refused")
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*\Z")
MAX_BYTES = 64 << 20


class Reject(ValueError):
    """Contains a fixed, content-free rejection code only."""


def require(ok, code):
    if not ok:
        raise Reject(code)


def strict_json(text):
    def pairs(items):
        out = {}
        for key, value in items:
            require(key not in out, "duplicate_json_key")
            out[key] = value
        return out
    def constant(_):
        raise Reject("nonfinite_json")
    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except (ValueError, TypeError, RecursionError) as exc:
        if isinstance(exc, Reject):
            raise
        raise Reject("invalid_json") from None


def read_record(path):
    require(path.is_file() and not path.is_symlink(), "missing_or_nonregular_input")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    require(len(raw) <= MAX_BYTES, "input_too_large")
    try:
        obj = strict_json(raw.decode("utf-8"))
    except UnicodeError:
        raise Reject("invalid_utf8") from None
    require(isinstance(obj, dict), "invalid_record")
    return obj, hashlib.sha256(raw).hexdigest()


def call_args(tc):
    require(isinstance(tc, dict) and tc.get("type", "function") == "function", "malformed_call")
    fn = tc.get("function")
    require(isinstance(fn, dict) and isinstance(fn.get("name"), str) and NAME.fullmatch(fn["name"]), "malformed_call")
    args = fn.get("arguments")
    if isinstance(args, str):
        args = strict_json(args) if args.strip() else {}
    require(isinstance(args, dict), "malformed_arguments")
    return args


def text_content(message):
    value = message.get("content")
    if value is None:
        return ""
    if isinstance(value, list):
        require(all(isinstance(p, dict) and p.get("type", "text") == "text" and isinstance(p.get("text"), str)
                    and set(p) <= {"type", "text"} for p in value), "nontext_content")
        value = "".join(p["text"] for p in value)
    require(isinstance(value, str), "nontext_content")
    return value


def declarations(session, sample):
    tools = session.get("tools")
    prefix = D._QWEN_TOOLS.match(text_content(session["messages"][0]))
    if tools is None and prefix:
        blocks = re.findall(r"<tools>\s*(.*?)\s*</tools>", prefix.group(), re.S)
        require(len(blocks) == 1 and blocks[0], "invalid_tool_preamble")
        tools = [strict_json(line) for line in blocks[0].splitlines() if line.strip()]
    if tools is None:
        tools = sample
    if tools is None:
        return [], {}
    require(isinstance(tools, list), "invalid_tool_declarations")
    schemas = {}
    for t in tools:
        require(isinstance(t, dict) and t.get("type", "function") == "function", "invalid_tool_declarations")
        fn = t.get("function", t)
        require(isinstance(fn, dict), "invalid_tool_declarations")
        name, params = fn.get("name"), fn.get("parameters")
        require(isinstance(name, str) and NAME.fullmatch(name) and name not in schemas, "invalid_tool_declarations")
        require(isinstance(params, dict) and params.get("type") == "object" and
                isinstance(params.get("properties", {}), dict), "invalid_tool_declarations")
        schemas[name] = params.get("properties", {})
    return tools, schemas


def check_paths(value, workspace):
    require(not OUTSIDE.search(value) and not re.search(r"\$HOME|~/", value), "outside_or_hidden_path")
    # A joined compiler option does not make its argument a different path.
    value = re.sub(r"(?<!\w)-(?:I|L|isystem|iquote)(?=[./~])", "", value)
    for match in PATH_WORD.finditer(value):
        path = match.group()
        if "/" not in path and path != "..":
            continue
        resolved = posixpath.normpath(posixpath.join(workspace, path))
        require(resolved == workspace or resolved.startswith(workspace + "/"), "outside_or_hidden_path")


def normalize_assistant(message, schemas):
    """Validate the trainer's inline grammar before converting to structured turns.

    D.convert intentionally tolerates duplicate parameters and text between them;
    an exporter must reject those instead of silently losing producer content.
    Structured calls retain their IDs; inline calls bind results positionally.
    """
    out = copy.deepcopy(message)
    text = text_content(message)
    reasoning = message.get("reasoning_content")
    think = D._THINK.match(text)
    if think:
        require(not CONTROL_TAG.search(think.group(1)), "malformed_inline_history")
        if reasoning is not None:
            require(reasoning.strip() == think.group(1).strip(), "conflicting_reasoning")
        else:
            reasoning = think.group(1).strip() or None
        text = text[think.end():]
    calls = copy.deepcopy(message.get("tool_calls") or [])
    for call in calls:
        call_args(call)
        require(isinstance(call.get("id"), str) and call["id"], "invalid_call_id")
    end = 0
    for match in D._CALL.finditer(text):
        require(not CONTROL_TAG.search(text[end:match.start()]), "malformed_inline_history")
        name, body = match.group(1).strip(), match.group(2)
        require(name in schemas, "missing_or_unknown_tool_declaration")
        args, param_end = {}, 0
        for param in D._PARAM.finditer(body):
            require(not body[param_end:param.start()].strip(), "malformed_inline_history")
            key, value = param.groups()
            require(NAME.fullmatch(key) and key not in args and key in schemas[name], "unknown_or_duplicate_parameter")
            require(not CONTROL_TAG.search(value), "malformed_inline_history")
            prop = schemas[name][key]
            if not isinstance(prop, dict) or prop.get("type") != "string":
                try:
                    value = strict_json(value)
                except Reject as exc:
                    if str(exc) != "invalid_json":
                        raise
                    # D._value keeps non-JSON parameter values as strings.
            args[key] = value
            param_end = param.end()
        require(not body[param_end:].strip(), "malformed_inline_history")
        calls.append({"id": None, "type": "function", "function": {"name": name, "arguments": args}})
        end = match.end()
    require(not CONTROL_TAG.search(text[end:]), "malformed_inline_history")
    out["content"] = D._CALL.sub("", text).strip()
    out["reasoning_content"] = reasoning
    out["tool_calls"] = calls
    return out


def canonical_ids(turns):
    """Canonicalize only identities after source exchange validation succeeded."""
    turns = copy.deepcopy(turns)
    pending = []
    for j, message in enumerate(turns):
        if message["role"] == "assistant":
            pending = []
            for k, call in enumerate(message.get("tool_calls", [])):
                call["id"] = f"c{j}_{k}"
                pending.append(call["id"])
        elif message["role"] == "tool":
            require(pending, "unmatched_tool_result")
            message["tool_call_id"] = pending.pop(0)
    return turns


def validate_record(grade, result, session, sample):
    require(grade.get("passed") is True and grade.get("reason") == "" and grade.get("has_final") is True,
            "grade_not_passed_with_final")
    require(grade.get("ended") == result.get("ended") == "finished" and result.get("error") == "", "not_finished")
    for key in ("failed_tool_calls", "wrong_calls", "recovered_calls", "carried_on"):
        require(type(result.get(key)) is int and result[key] == 0, "unsafe_or_missing_" + key)
    for key in ("requests", "tool_calls"):
        require(type(result.get(key)) is int and result[key] >= 0, "missing_counts")
    require(not session.get("unfinished_reply"), "unfinished_reply")
    msgs = session.get("messages")
    require(isinstance(msgs, list) and len(msgs) >= 3 and all(isinstance(m, dict) for m in msgs), "invalid_messages")
    require(msgs[0].get("role") == "system" and msgs[1].get("role") == "user", "missing_initial_turns")
    require(type(grade.get("slot")) is int and grade["slot"] >= 0, "missing_workspace")
    workspace = f"/tmp/dream-coding/w{grade['slot']:02d}"
    # Inspect original content BEFORE coach removal and trainer normalization.
    original = json.dumps(session, ensure_ascii=False).lower()
    require(not any(marker in original for marker in DAMAGED), "damaged_history")
    for m in msgs:
        role = m.get("role")
        require(role in D.ROLES, "unknown_role")
        require(m.get("finish_reason") in (None, "stop", "tool_calls", "function_call"), "cut_reply")
        text = text_content(m)
        if role == "tool":
            require(not any(marker in text.lower() for marker in REFUSED), "refused_tool")
        if role == "assistant":
            require(m.get("reasoning_content") is None or isinstance(m["reasoning_content"], str), "invalid_reasoning")
        require(m.get("tool_calls") is None or isinstance(m["tool_calls"], list), "malformed_call")
        require(not m.get("tool_calls") or role == "assistant", "malformed_call")
    tools, schemas = declarations(session, sample)
    stripped = copy.deepcopy(C.strip_coach(msgs))
    cooked = [normalize_assistant(m, schemas) if m["role"] == "assistant" else m for m in stripped]
    for m in cooked:
        if m["role"] == "assistant":
            for value in [text_content(m), m.get("reasoning_content") or ""] + [
                    json.dumps(call_args(tc), ensure_ascii=False) for tc in m.get("tool_calls") or []]:
                check_paths(value, workspace)
    pending, seen, signatures = [], set(), []
    calls_count = assistants = 0
    for j, m in enumerate(cooked):
        role = m["role"]
        if role == "tool":
            require(pending, "unmatched_tool_result")
            ident, canonical, name = pending.pop(0)
            supplied = m.get("tool_call_id")
            if ident is not None:
                require(supplied == ident, "unmatched_tool_result")
            elif supplied is not None:
                # Inline calls carry no IDs. The trainer binds results in order;
                # retain that contract, but reject duplicated/conflicting aliases.
                require(isinstance(supplied, str) and supplied and supplied not in seen, "invalid_call_id")
                seen.add(supplied)
            require(m.get("name", name) == name, "unmatched_tool_result")
            m["tool_call_id"] = canonical
            continue
        require(not pending, "missing_tool_result")
        if role != "assistant":
            continue
        assistants += 1
        calls = m.get("tool_calls") or []
        require(isinstance(calls, list), "malformed_call")
        for k, tc in enumerate(calls):
            args = call_args(tc)
            name = tc["function"]["name"]
            require(name in schemas, "missing_or_unknown_tool_declaration")
            require(all(isinstance(key, str) and NAME.fullmatch(key) and key in schemas[name] for key in args), "unknown_parameter")
            ident = tc.get("id")
            if ident is not None:
                require(ident not in seen, "invalid_call_id")
                seen.add(ident)
            canonical = f"c{j}_{k}"
            pending.append((ident, canonical, name))
            tc["id"], tc["function"]["arguments"] = canonical, args
            signatures.append((name, json.dumps(args, sort_keys=True, ensure_ascii=False)))
            require(len(signatures) < 3 or not signatures[-1] == signatures[-2] == signatures[-3], "repeated_calls")
            calls_count += 1
    require(not pending and calls_count == result["tool_calls"] and assistants == result["requests"], "incomplete_history")
    require(cooked[-1]["role"] == "assistant" and not cooked[-1].get("tool_calls") and
            text_content(cooked[-1]).strip(), "missing_final_answer")
    expected, weights = D.convert(cooked, tools, 1)
    original_turns, original_weights = D.convert(stripped, tools, 1)
    require(canonical_ids(original_turns) == expected and original_weights == weights, "normalization_mismatch")
    inline = []
    for m in cooked:
        converted = {"role": m["role"], "content": text_content(m)}
        if m["role"] == "assistant":
            content = converted["content"]
            if m.get("reasoning_content"):
                content = "<think>" + m["reasoning_content"] + "</think>\n" + content
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                content += "\n<tool_call>\n<function=" + fn["name"] + ">"
                for key, value in fn["arguments"].items():
                    value = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
                    content += "\n<parameter=" + key + ">\n" + value + "\n</parameter>"
                content += "\n</function>\n</tool_call>"
            converted["content"] = content
            if "weight" in m:
                converted["weight"] = m["weight"]
        elif m["role"] == "tool":
            converted["tool_call_id"] = m["tool_call_id"]
        inline.append(converted)
    actual, actual_weights = D.convert(inline, tools, 1)
    require(actual == expected and actual_weights == weights, "roundtrip_mismatch")
    return {"messages": inline, "tools": tools}


def attempts(label):
    require(re.fullmatch(r"[A-Za-z0-9_-]+", label), "invalid_label")
    root = Path(C.RECORDS) / label
    require(root.is_dir() and not root.is_symlink(), "missing_label")
    for task in sorted(root.iterdir()):
        require(task.is_dir() and not task.is_symlink(), "invalid_task_directory")
        for attempt in sorted(task.iterdir()):
            require(attempt.is_dir() and not attempt.is_symlink() and attempt.name.isdecimal(), "invalid_attempt_directory")
            yield task.name, attempt


def publish_directory(stage, destination):
    """Linux renameat2(RENAME_NOREPLACE): an existing directory is never replaced.

    No check-then-rename fallback: unsupported platforms/filesystems fail closed.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    require(rename is not None, "atomic_publish_unavailable")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(stage), -100, os.fsencode(destination), 1) != 0:
        raise OSError(ctypes.get_errno(), "atomic publish failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir")
    parser.add_argument("--train-label", default="nopage_train")
    parser.add_argument("--heldout-label", default="nopage_heldout")
    parser.add_argument("--tools-sample", help="Recorded request sample with tools; never a guessed/current tool registry")
    args = parser.parse_args(argv)
    counts = {split: collections.Counter() for split in ("train", "heldout")}
    try:
        sample, sample_hash = None, None
        if args.tools_sample:
            obj, sample_hash = read_record(Path(args.tools_sample))
            require(isinstance(obj.get("tools"), list), "invalid_tools_sample")
            sample = obj["tools"]
        sources = {"train": list(attempts(args.train_label)), "heldout": list(attempts(args.heldout_label))}
        require(not ({t for t, _ in sources["train"]} & {t for t, _ in sources["heldout"]}), "split_task_overlap")
        dest = Path(args.out_dir).absolute()
        require(not os.path.lexists(dest), "output_exists")
        require(dest.parent.is_dir(), "missing_output_parent")
        with tempfile.TemporaryDirectory(prefix=".coding-export-", dir=dest.parent) as stage:
            for split, records in sources.items():
                with open(Path(stage) / (split + ".jsonl"), "x", encoding="utf-8") as output:
                    for task, directory in records:
                        counts[split]["seen"] += 1
                        try:
                            objects, hashes = {}, {}
                            for name in ("grade", "result", "session"):
                                objects[name], hashes[name] = read_record(directory / (name + ".json"))
                            rec = validate_record(objects["grade"], objects["result"], objects["session"], sample)
                        except (Reject, D.DataError, OSError, TypeError, KeyError, RecursionError) as exc:
                            code = str(exc) if isinstance(exc, Reject) else "malformed_or_unreadable_record"
                            counts[split]["rejected_" + code] += 1
                            continue
                        rec["source"] = {"label": directory.parent.parent.name, "task": task, "attempt": directory.name,
                                         "sha256": hashes, "tools_sample_sha256": sample_hash,
                                         "grading": {"passed": True, "ended": "finished", "has_final": True},
                                         "coach_notes_removed": objects["session"]["messages"] != C.strip_coach(objects["session"]["messages"])}
                        output.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                        counts[split]["kept"] += 1
                    output.flush()
                    os.fsync(output.fileno())
            require(all(counts[s]["kept"] for s in counts), "empty_split")
            require(not os.path.lexists(dest), "output_exists")
            publish_directory(stage, dest)
    except (Reject, OSError, ValueError) as exc:
        print(json.dumps({"counts": counts, "error": str(exc) if isinstance(exc, Reject) else "io_or_format_error"}))
        return 2
    print(json.dumps({"counts": counts}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
