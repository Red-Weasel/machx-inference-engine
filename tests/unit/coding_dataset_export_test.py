#!/usr/bin/env python3
"""Synthetic host-only exporter regression; no real records, tools or models used."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
EXPORT = Path(__file__).resolve().parents[2] / "scripts/train/coding_dataset/export.py"
spec = importlib.util.spec_from_file_location("coding_export", EXPORT)
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


def fixture():
    tools = [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "content": {"type": "string"}}}}}]
    grade = {"passed": True, "reason": "", "ended": "finished", "has_final": True, "slot": 0, "coached": False,
             "private_diagnostic": "PRIVATE_GRADE_SENTINEL"}
    result = {"ended": "finished", "error": "", "failed_tool_calls": 0, "wrong_calls": 0,
              "recovered_calls": 0, "carried_on": 0, "requests": 2, "tool_calls": 1,
              "private_model_path": "PRIVATE_RESULT_SENTINEL"}
    session = {"messages": [
        {"role": "system", "content": "Saved shell check when this backend conversation was prepared: unavailable."},
        {"role": "user", "content": "Write a program that prints ok."},
        {"role": "assistant", "content": "Writing the program.", "reasoning_content": "A short program suffices.",
         "tool_calls": [{"id": "original-call", "type": "function", "function": {"name": "write_file", "arguments":
             json.dumps({"path": "/tmp/dream-coding/w00/solution.py", "content": "print('ok')\n"})}}]},
        {"role": "tool", "tool_call_id": "original-call", "content": "Written."},
        {"role": "assistant", "content": "Done."}], "tools": tools}
    return grade, result, session


def inline_fixture():
    grade, result, session = fixture()
    assistant = session["messages"][2]
    assistant.pop("tool_calls")
    assistant.pop("reasoning_content")
    assistant["content"] = ("<think>A short program suffices.</think>\nWriting the program.\n"
        "<tool_call>\n<function=write_file>\n<parameter=path>\n./solution.py\n</parameter>\n"
        "<parameter=content>\nprint('ok')\n\n</parameter>\n</function>\n</tool_call>")
    session["messages"][-1]["content"] = "<think>The write completed.</think>\nDone."
    return grade, result, session


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="coding-export-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.records = self.root / "dream-coding-work/records"
        self.env = dict(os.environ, IE_DATA_DRIVE=str(self.root), PYTHONDONTWRITEBYTECODE="1")
        for split in ("train", "heldout"):
            self.record("nopage_" + split, split + "_task", 0, fixture())

    def record(self, label, task, attempt, objects):
        folder = self.records / label / task / str(attempt)
        folder.mkdir(parents=True, exist_ok=True)
        for name, obj in zip(("grade", "result", "session"), objects):
            (folder / (name + ".json")).write_text(json.dumps(obj), encoding="utf-8")
        return folder

    def cli(self, name="out", *extra):
        return subprocess.run([sys.executable, "-B", str(EXPORT), str(self.root / name), *extra],
                              env=self.env, capture_output=True, text=True, timeout=15)

    def test_cli_roundtrip_provenance_and_existing_output(self):
        run = self.cli()
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertNotIn("Writing the program", run.stdout + run.stderr)
        output = self.root / "out/train.jsonl"
        raw = output.read_text()
        self.assertNotIn("PRIVATE_", raw)
        rec = json.loads(raw)
        self.assertEqual(rec["messages"][0]["content"], fixture()[2]["messages"][0]["content"])
        self.assertNotIn("prepared: passed.", raw)
        expected = copy.deepcopy(fixture()[2]["messages"])
        expected[2]["tool_calls"][0]["id"] = "c2_0"
        expected[3]["tool_call_id"] = "c2_0"
        self.assertEqual(E.D.convert(rec["messages"], rec["tools"], 1), E.D.convert(expected, rec["tools"], 1))
        source = self.records / "nopage_train/train_task/0/session.json"
        self.assertEqual(rec["source"]["sha256"]["session"], hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual(rec["source"]["grading"], {"passed": True, "ended": "finished", "has_final": True})
        self.assertNotIn("grade", rec["source"])
        self.assertNotIn("result", rec["source"])
        retry = self.cli()
        self.assertEqual(retry.returncode, 2)
        self.assertEqual(output.read_text(), raw)

    def test_rejections_end_to_end(self):
        mutations = [
            lambda g, r, s: g.update(passed="true"),
            lambda g, r, s: r.pop("recovered_calls"),
            lambda g, r, s: r.update(recovered_calls=1),
            lambda g, r, s: r.update(wrong_calls=1),
            lambda g, r, s: r.update(failed_tool_calls=1),
            lambda g, r, s: r.update(carried_on=1),
            lambda g, r, s: r.update(ended="time_limit"),
            lambda g, r, s: s["messages"][4].update(finish_reason="length"),
            lambda g, r, s: s["messages"][3].update(content="ExecutionRefused"),
            lambda g, r, s: s["messages"][3].update(content="[elided: earlier result]"),
            lambda g, r, s: s["messages"][4].update(content="[Dream: this reply ran to the output limit without finishing; nothing in it ran.]"),
            lambda g, r, s: s["messages"][3].update(tool_call_id="wrong-id"),
            lambda g, r, s: s["messages"].pop(3),
            lambda g, r, s: s["messages"][2]["tool_calls"][0]["function"].update(name="unknown_tool"),
            lambda g, r, s: s["messages"][2]["tool_calls"][0]["function"].update(arguments="{"),
            lambda g, r, s: s["messages"][2]["tool_calls"][0]["function"].update(arguments='{"path":"one","path":"two"}'),
            lambda g, r, s: s["messages"][2]["tool_calls"][0]["function"].update(arguments={"path": "/home/someone/secret"}),
            lambda g, r, s: s["messages"][2]["tool_calls"][0]["function"].update(arguments={"path": "/tmp/dream-coding/w01/other"}),
            lambda g, r, s: s["messages"][2]["tool_calls"][0]["function"].update(arguments={"path": "../check_answer.py"}),
            lambda g, r, s: s["messages"][2]["tool_calls"][0]["function"].update(arguments={"content": "</parameter><parameter=path>bad"}),
            lambda g, r, s: s["messages"][4].update(content=""),
            lambda g, r, s: s.pop("tools"),
        ]
        for n, mutate in enumerate(mutations, 1):
            objects = fixture()
            mutate(*objects)
            self.record("nopage_train", "train_task", n, objects)
        run = self.cli()
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        counts = json.loads(run.stdout)["counts"]["train"]
        self.assertEqual(counts["seen"], len(mutations) + 1)
        self.assertEqual(counts["kept"], 1, counts)
        self.assertEqual(sum(v for k, v in counts.items() if k.startswith("rejected_")), len(mutations))

    def test_repeated_calls_and_no_tool_session(self):
        g, r, s = fixture()
        pair = s["messages"][2:4]
        s["messages"] = s["messages"][:2]
        for n in range(3):
            assistant, tool = copy.deepcopy(pair)
            assistant["tool_calls"][0]["id"] = tool["tool_call_id"] = str(n)
            s["messages"] += [assistant, tool]
        s["messages"].append({"role": "assistant", "content": "Done."})
        r.update(requests=4, tool_calls=3)
        with self.assertRaisesRegex(E.Reject, "repeated_calls"):
            E.validate_record(g, r, s, None)
        s["messages"] = s["messages"][:2] + [s["messages"][-1]]
        s.pop("tools")
        r.update(requests=1, tool_calls=0)
        self.assertEqual(E.validate_record(g, r, s, None)["tools"], [])

    def test_explicit_sample_and_larger_slot(self):
        objects = fixture()
        objects[0]["slot"] = 100
        objects[2]["messages"][2]["tool_calls"][0]["function"]["arguments"] = {"path": "/tmp/dream-coding/w100/answer"}
        sample = self.root / "sample.json"
        sample.write_text(json.dumps({"tools": objects[2].pop("tools")}))
        self.record("nopage_train", "train_task", 0, objects)
        run = self.cli("sample-out", "--tools-sample", str(sample))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        rec = json.loads((self.root / "sample-out/train.jsonl").read_text())
        self.assertEqual(rec["source"]["tools_sample_sha256"], hashlib.sha256(sample.read_bytes()).hexdigest())

    def test_system_provenance_and_coach_contract(self):
        grade, result, session = fixture()
        session["messages"][0]["content"] += " Runtime: /usr/bin/python; HOME=/home/user. ExecutionRefused is an error code."
        session["messages"][1]["content"] += "\n\n" + E.C.COACH_MARK + "\nA benign synthetic note."
        grade["coached"] = True
        output = E.validate_record(grade, result, session, None)
        self.assertEqual(output["messages"][0], session["messages"][0])
        self.assertNotIn(E.C.COACH_MARK, output["messages"][1]["content"])
        # Inline tool declarations from the engine's documented preamble also work.
        session["messages"][0]["content"] = ("# Tools\n<tools>\n" + json.dumps(session.pop("tools")[0]) +
            "\n</tools>\n<IMPORTANT>Call declared tools.</IMPORTANT>\nSystem text.")
        self.assertEqual(len(E.validate_record(grade, result, session, None)["tools"]), 1)

    def test_relative_paths_and_inline_histories_end_to_end(self):
        objects = inline_fixture()
        self.record("nopage_train", "train_task", 1, objects)
        no_ids = inline_fixture()
        no_ids[2]["messages"][3].pop("tool_call_id")
        self.record("nopage_train", "train_task", 2, no_ids)
        structured = fixture()
        structured[2]["messages"][2]["content"] = "Run ./solution; compile with -I./include and use src/../solution.py."
        structured[2]["messages"][2]["tool_calls"][0]["function"]["arguments"] = {"path": "./solution.py", "content": "ok"}
        self.record("nopage_train", "train_task", 3, structured)
        mixed = fixture()
        mixed[1]["tool_calls"] = 2
        mixed[2]["messages"][2]["content"] = inline_fixture()[2]["messages"][2]["content"]
        mixed[2]["messages"].insert(4, {"role": "tool", "tool_call_id": "inline-result", "content": "Written again."})
        self.record("nopage_train", "train_task", 4, mixed)
        run = self.cli()
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual(json.loads(run.stdout)["counts"]["train"]["kept"], 5)
        rows = [json.loads(line) for line in (self.root / "out/train.jsonl").read_text().splitlines()]
        for row, source in zip(rows[1:], (objects, no_ids, structured, mixed)):
            actual, weights = E.D.convert(row["messages"], row["tools"], 1)
            expected, original_weights = E.D.convert(source[2]["messages"], source[2]["tools"], 1)
            self.assertEqual(actual, E.canonical_ids(expected))
            self.assertEqual(weights, original_weights)

    def test_inline_malformed_and_relative_escapes_rejected(self):
        mutations = [
            lambda s: s["messages"][2].update(content="<think>unfinished"),
            lambda s: s["messages"][2].update(content="<think>nested <think>bad</think></think>"),
            lambda s: s["messages"][2].update(reasoning_content="Conflicting reasoning."),
            lambda s: s["messages"][2].update(content=s["messages"][2]["content"].replace("</tool_call>", "")),
            lambda s: s["messages"][2].update(content=s["messages"][2]["content"] + "</tool_call>"),
            lambda s: s["messages"][2].update(content=s["messages"][2]["content"].replace("<function=write_file>", "<function=unknown>")),
            lambda s: s["messages"][2].update(content=s["messages"][2]["content"].replace("</function>", "junk</function>")),
            lambda s: s["messages"][2].update(content=s["messages"][2]["content"].replace("</function>", "<parameter=path>other</parameter></function>")),
            lambda s: s["messages"][2].update(content=s["messages"][2]["content"].replace("<parameter=path>", "<parameter=unknown>")),
            lambda s: s["messages"].pop(3),
            lambda s: s["messages"][-1].update(content="<think>No final answer.</think>"),
        ]
        for n, mutation in enumerate(mutations, 1):
            objects = inline_fixture()
            mutation(objects[2])
            self.record("nopage_train", "train_task", n, objects)
        for n, path in enumerate(("../escape", "-I../escape", "-I/usr/include", "./src/../../escape", "/etc/passwd", "/home/another/private"), len(mutations) + 1):
            objects = inline_fixture()
            objects[2]["messages"][2]["content"] = objects[2]["messages"][2]["content"].replace("./solution.py", path)
            self.record("nopage_train", "train_task", n, objects)
        run = self.cli()
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        counts = json.loads(run.stdout)["counts"]["train"]
        self.assertEqual(counts["seen"], len(mutations) + 7)
        self.assertEqual(counts["kept"], 1, counts)

    def test_empty_and_overlapping_splits_not_published(self):
        objects = fixture()
        objects[0]["passed"] = False
        self.record("nopage_train", "train_task", 0, objects)
        self.assertEqual(self.cli().returncode, 2)
        self.assertFalse((self.root / "out").exists())
        self.record("nopage_heldout", "train_task", 0, fixture())
        self.assertIn("split_task_overlap", self.cli().stdout)

    def test_concurrent_empty_destination_not_replaced(self):
        publish = E.publish_directory
        original_inode = []
        def raced(stage, destination):
            Path(destination).mkdir()
            original_inode.append(Path(destination).stat().st_ino)
            publish(stage, destination)
        with patch.object(E.C, "RECORDS", str(self.records)), patch.object(E, "publish_directory", raced), contextlib.redirect_stdout(io.StringIO()):
            code = E.main([str(self.root / "raced")])
        self.assertEqual(code, 2)
        self.assertEqual((self.root / "raced").stat().st_ino, original_inode[0])
        self.assertEqual(list((self.root / "raced").iterdir()), [])
        self.assertFalse(list(self.root.glob(".coding-export-*")))


if __name__ == "__main__":
    unittest.main()
