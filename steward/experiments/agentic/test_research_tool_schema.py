"""Check the declaration parser and the native DSH Python callback without a model."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

from research_tool_schema import validate_tools

HERE = Path(__file__).resolve().parent
INDEX = HERE.parents[1] / "dsh/packages/dsh-tool-ego/src/index.ts"
STRING = {"type": "string", "description": "Optional SAM prompt", "maxLength": 24}
NUMBER = {"type": "number", "description": "Confidence threshold", "minimum": 0, "maximum": 1}
FLAG = {"type": "boolean", "description": "Enable diagnostics"}
EXTRA = {"sam_prompt": STRING, "threshold": NUMBER, "diagnostics": FLAG}


def declaration(fields):
    return {"ego_run_python": {"parameters": fields}}


def invalid():
    yield from [
        [],
        None,
        True,
        {"other": {}},
        {"ego_run_python": None},
        {"ego_run_python": {"parameters": EXTRA, "execute": "no"}},
        declaration({}),
        declaration([1]),
        declaration({f"field_{i}": FLAG for i in range(5)}),
    ]
    for reserved in (
        "source",
        "reuse",
        "camera",
        "previous",
        "sam",
        "__proto__",
        "constructor",
        "owner",
        "action",
        "prototype",
        "a.b",
        "token",
        "x" * 33,
    ):
        yield declaration({reserved: FLAG})
    for item in [
        None,
        {},
        {"type": "boolean"},
        FLAG | {"description": " \t"},
        FLAG | {"description": "x" * 193},
        FLAG | {"description": "two\nlines"},
        FLAG | {"required": True},
        FLAG | {"execute": "do_something()"},
        STRING | {"maxLength": None},
        STRING | {"maxLength": 257},
        STRING | {"maxLength": False},
        NUMBER | {"minimum": 2},
        NUMBER | {"maximum": 1e8},
        NUMBER | {"minimum": False},
        FLAG | {"type": "array"},
        FLAG | {"type": "number"},
    ]:
        yield declaration({"sam_prompt": item})


class TestToolSchema(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(validate_tools("{}"), {})
        spec = declaration(EXTRA)
        self.assertEqual(validate_tools(json.dumps(spec)), spec)
        default = declaration({"query": {"type": "string", "description": "测试"}})
        self.assertEqual(
            validate_tools(json.dumps(default))["ego_run_python"]["parameters"]["query"]["maxLength"], 128
        )

    def test_invalid(self):
        for value in invalid():
            with self.subTest(spec=value), self.assertRaises(ValueError):
                validate_tools(json.dumps(value))
        for bad in [
            '{"a":1,"a":2}',
            "{",
            " " * 8192 + "{}",
            None,
            json.dumps(declaration({"a": NUMBER | {"minimum": float("nan")}})),
        ]:
            with self.assertRaises(ValueError):
                validate_tools(bad)

    @unittest.skipUnless(INDEX.is_file() and shutil.which("node"), "Requires Steward DSH source and Node")
    def test_lite_delegates_to_native_python_tool(self):
        # Load the checked-in TypeScript function, with a local strict stand-in for
        # the external SDK's schema wrapper and fake attachment/robot services.
        ts = INDEX.read_text(encoding="utf8")
        native = ts[ts.index("function pythonTool(") : ts.index("function standardTools(")]
        config = json.dumps(validate_tools(json.dumps(declaration(EXTRA))))
        env = {k: v for k, v in os.environ.items() if k.upper() in ("PATH", "SYSTEMROOT", "TEMP", "TMP")}
        node = shutil.which("node")
        strip = subprocess.run(
            [
                node,
                "--input-type=module",
                "-e",
                """
            import * as mod from 'node:module';
            import {readFileSync} from 'node:fs';
            if (!mod.stripTypeScriptTypes) process.exit(77);
            process.stdout.write(mod.stripTypeScriptTypes(readFileSync(0, 'utf8')));
        """,
            ],
            input=native,
            capture_output=True,
            encoding="utf8",
            env=env,
            timeout=10,
        )
        if strip.returncode == 77:
            self.skipTest("Node with TypeScript support (22.13+) required")
        self.assertEqual(strip.returncode, 0, strip.stderr)
        program = "\n".join(
            [
                strip.stdout,
                (HERE / "dsh/plus_tools.js").read_text(encoding="utf8"),
                (HERE / "dsh/lite_tools.js").read_text(encoding="utf8"),
                "const invalid = " + json.dumps(list(invalid())) + ";",
                NODE_TEST,
            ]
        )
        env["STEWARD_RESEARCH_TOOLS_JSON"] = config
        run = subprocess.run(
            [node, "--input-type=module"],
            input=program,
            capture_output=True,
            encoding="utf8",
            env=env,
            timeout=10,
        )
        self.assertEqual(run.returncode, 0, run.stderr[:1400])
        self.assertEqual(run.stdout.strip(), "ok")


NODE_TEST = r"""
import assert from 'node:assert/strict';
const JSON_OUTPUT = {type:"json"}, json = v => v, text = v => [{type:"text", text:JSON.stringify(v)}];
const pluginTools = () => [], standardTools = () => [];
function defineTool(spec) {
    return {...spec, parameters:{type:"object", properties:spec.parameters, additionalProperties:false},
        async execute(args, ctx) {
            for (const k in args) if (!Object.hasOwn(spec.parameters, k))
                throw new Error("Unknown native argument " + k);
            return spec.execute(args, ctx);
        }};
}
const calls = [], exec = {signal:new AbortController().signal};
const ego = {
    supportsPerceptionPython: () => true, supportsRuntimePlugins: () => true,
    async runPerceptionPython(body, signal) {
        assert.equal(signal, exec.signal);
        calls.push(body);
        return {result:body.source ?? body.reuse, jpeg: Buffer.from("rgb").toString("base64")};
    },
};
const store = { async saveImage({data, mediaType}) { return {data:data.toString(), mediaType}; } };
const factory = () => universalLiteTools(ego, "off", store).find(t => t.name === "ego_run_python");
const raw = process.env.STEWARD_RESEARCH_TOOLS_JSON;
delete process.env.STEWARD_RESEARCH_TOOLS_JSON;
const normal = factory();
assert.equal(liteResearchPython(normal, ego, store), normal);
process.env.STEWARD_RESEARCH_TOOLS_JSON = "{}";
assert.equal(liteResearchPython(normal, ego, store), normal);
for (const entry of invalid) {
    process.env.STEWARD_RESEARCH_TOOLS_JSON = JSON.stringify(entry);
    assert.throws(factory);
}
process.env.STEWARD_RESEARCH_TOOLS_JSON = raw;
const tool = factory(), parameters = tool.parameters.properties;
assert.equal(normal.description, tool.description);
for (const [key, spec] of Object.entries(normal.parameters.properties)) assert.deepEqual(parameters[key], spec);
assert.equal(parameters.sam_prompt.maxLength, 24);
assert.equal(tool.parameters.additionalProperties, false);
for (const args of [{}, {source:"", reuse:"p"}, {source:"x", owner:"abc"}, {source:"x", diagnostics:1},
        {source:"x", sam_prompt:"x".repeat(25)}, {source:"x", sam_prompt:{}}, {source:"x", threshold:NaN},
        {source:"x", threshold:1.1}, {source:"x", sam_prompt:"\0"}])
    await assert.rejects(() => tool.execute(args, exec));
assert.equal(calls.length, 0);
const first = {source:"result = 1", previous:["obs_1"], camera:"left", sam:true,
    sam_prompt:"coffee cup", diagnostics:false, threshold:0};
const second = {reuse:"p2", sam_prompt:"bowl"};
const [view] = await Promise.all([tool.execute(first, exec), tool.execute(second, exec)]);
assert.deepEqual(calls, [first, second]);
assert.equal(view.result, first.source);
assert.deepEqual(view.image, {data:"rgb", mediaType:"image/jpeg"});
assert.deepEqual(tool.output.render(first, view)[1], {type:"image", attachment:view.image});
await tool.execute({reuse:"p3"}, exec);
assert.deepEqual(calls[2], {reuse:"p3"});
console.log("ok");
"""

if __name__ == "__main__":
    unittest.main()
