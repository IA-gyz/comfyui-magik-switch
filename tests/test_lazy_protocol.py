"""Lazy-evaluation protocol tests for comfyui-magik-switch (Magik.SimpleSwitch, Magik.MultiSwitch).

V3 sibling of comfyui-magik-combo-switch/tests/test_lazy_protocol.py. The pack
registers through the v3 extension API (comfy_entrypoint -> ComfyExtension ->
io.ComfyNode classes), so this harness drives the REAL v3 execution machinery
against an isolated ComfyUI checkout — never production:

  - comfy_execution.graph.DynamicPrompt / ExecutionList / NodeInputError
  - execution.get_input_data (v3 branch: _io.get_finalized_class_inputs,
    ACCEPT_ALL_INPUTS for MultiSwitch's dynamic InputN slots)
  - execution._async_map_node_over_list (v3 branch: VALIDATE_CLASS,
    PREPARE_CLASS_CLONE, make_locked_method_func, build_nested_inputs)
  - execution.get_output_data / get_output_from_returns (NodeOutput unwrap +
    merge_result_data)
  - ExecutionList.make_input_strong_link

The lazy block of map_node_over_list (execution.py) is replicated here:
get_input_data -> check_lazy_status (with v3_data["create_dynamic_tuple"]
= True, as the engine does) -> make_input_strong_link, except for its
three-line filter:

    required_inputs = [x for x in required_inputs if isinstance(x, str) and (
        x not in input_data_all or x in missing_keys)]

ExecutionList is built via __new__ + field injection, the same construction
pattern ComfyUI's own tests-unit/execution_test/test_execution_list.py uses
(and the combo-switch suite). Cached-link values use the post-merge_
result_data shape (per-socket batch lists, e.g. [[222]]), matching
CacheEntry.outputs in execution.py.

The unconnected-branch regression tests encode the contract established in
comfyui-magik-combo-switch: the engine omits unconnected inputs from the
check_lazy_status call entirely, while a connected-but-unevaluated lazy
input arrives as None; requesting an unconnected input makes the engine
raise NodeInputError and fail the whole prompt.

Requires torch and an isolated ComfyUI checkout (COMFYUI_ROOT env var
overrides the .dev-comfyui default):

    .dev-comfyui/dev-venv/bin/python -m unittest discover \
        -s comfyui-magik-switch/tests -v

Covers: pack registration/schema (v3), Simple Switch lazy selection (only the
branch selected by `switch` is requested and its upstream scheduled),
unconnected and explicit-null selected branches, Multi Switch slot selection
(number order, gaps, clamping, empty error) through ACCEPT_ALL_INPUTS, and
lazy-override detection via first_real_override.
"""

import asyncio
import importlib.util
import os
import sys
import unittest
from importlib import import_module
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = PKG_DIR.parent


def _find_comfyui_root():
    candidates = [
        os.environ.get("COMFYUI_ROOT", ""),
        os.path.join(WORKSPACE_DIR, ".dev-comfyui", "ComfyUI"),
    ]
    for cand in candidates:
        if cand and os.path.exists(os.path.join(cand, "folder_paths.py")):
            return os.path.abspath(cand)
    raise RuntimeError("No ComfyUI checkout found for the test suite; set COMFYUI_ROOT.")


COMFYUI_ROOT = _find_comfyui_root()
if COMFYUI_ROOT not in sys.path:
    sys.path.insert(0, COMFYUI_ROOT)

# Force the CPU code path before comfy.cli_args is imported (headless dev box).
sys.argv = ["test_lazy_protocol", "--cpu"]
import comfy.options

comfy.options.args_parsing = True

import execution
import nodes
from comfy_api.internal import first_real_override
from comfy_execution.graph import DynamicPrompt, ExecutionList, NodeInputError

SIMPLE_ID = "Magik.SimpleSwitch"
MULTI_ID = "Magik.MultiSwitch"
NODE_ID = "42"


def _load_pack():
    """Load the pack through its real __init__.py entry point."""
    name = "comfyui_magik_switch_under_test"
    spec = importlib.util.spec_from_file_location(
        name,
        PKG_DIR / "__init__.py",
        submodule_search_locations=[str(PKG_DIR)],
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[name] = pkg
    spec.loader.exec_module(pkg)
    return pkg


PACK = _load_pack()
_EXT = asyncio.run(PACK.comfy_entrypoint())
NODE_LIST = asyncio.run(_EXT.get_node_list())

# Register through the schema node_ids, mirroring nodes.py's v3 loader
# (NODE_CLASS_MAPPINGS[schema.node_id] = node_cls + display-name mapping).
NODES_BY_ID = {}
for _cls in NODE_LIST:
    _schema = _cls.GET_SCHEMA()
    NODES_BY_ID[_schema.node_id] = _cls
    nodes.NODE_CLASS_MAPPINGS[_schema.node_id] = _cls
    nodes.NODE_DISPLAY_NAME_MAPPINGS[_schema.node_id] = _schema.display_name

MAGIK_SIMPLE_SWITCH = NODES_BY_ID[SIMPLE_ID]
MAGIK_MULTI_SWITCH = NODES_BY_ID[MULTI_ID]


class TestSource:
    """Stand-in for upstream nodes feeding the switches. V1 on purpose: the
    engine resolves V1 and V3 node classes side by side in one prompt."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("INT", {"default": 7})}}

    RETURN_TYPES = ("*",)
    FUNCTION = "run"

    def run(self, value):
        return (value,)


nodes.NODE_CLASS_MAPPINGS["TestSource"] = TestSource


# ------------------------------------------------------------------ fixtures
# Upstream sources: node "10" -> 111, "11" -> 222, "12" -> 333.
SRC_111, SRC_222, SRC_333 = ["10", 0], ["11", 0], ["12", 0]
ALL_NODE_IDS = ["10", "11", "12", "42"]


class FakeCached:
    """Mimics CacheEntry: .outputs is the post-merge per-socket batch list."""

    def __init__(self, outputs):
        self.outputs = outputs


class FakeOutputCache:
    def __init__(self):
        self.store = {}

    def set_local(self, node_id, value):
        self.store[node_id] = value

    def get_local(self, node_id):
        return self.store.get(node_id)


def make_prompt(inputs, class_type=SIMPLE_ID):
    return {
        "10": {"class_type": "TestSource", "inputs": {"value": 111}},
        "11": {"class_type": "TestSource", "inputs": {"value": 222}},
        "12": {"class_type": "TestSource", "inputs": {"value": 333}},
        NODE_ID: {"class_type": class_type, "inputs": inputs},
    }


def build_execution_list(dynprompt):
    el = ExecutionList.__new__(ExecutionList)
    el.dynprompt = dynprompt
    el.pendingNodes = {NODE_ID: True}
    el.blockCount = {n: 0 for n in ALL_NODE_IDS}
    el.blocking = {n: {} for n in ALL_NODE_IDS}
    el.execution_cache = {n: {} for n in ALL_NODE_IDS}
    el.execution_cache_listeners = {n: set() for n in ALL_NODE_IDS}
    el.externalBlocks = 0
    el.externalBlockResults = {}
    el.unblockedEvent = asyncio.Event()
    el.output_cache = FakeOutputCache()
    el.output_link_callback = None
    el.force_rerun = None
    el.staged_node_id = None
    return el


async def _lazy_pass(el, dynprompt, inputs, node_id):
    """One pass of the engine's v3 lazy protocol (see module docstring)."""
    class_def = nodes.NODE_CLASS_MAPPINGS[node_id]
    # unique_id is the prompt's node key (NODE_ID), not the class type
    input_data_all, missing_keys, v3_data = execution.get_input_data(
        inputs, class_def, NODE_ID, el, dynprompt, {}
    )
    obj = class_def()  # the engine instantiates: obj = class_def()
    # engine: v3_data_lazy = v3_data.copy(); v3_data_lazy["create_dynamic_tuple"] = True
    v3_data_lazy = v3_data.copy()
    v3_data_lazy["create_dynamic_tuple"] = True
    raw = await execution._async_map_node_over_list(
        "test", NODE_ID, obj, input_data_all, "check_lazy_status",
        allow_interrupt=False, v3_data=v3_data_lazy,
    )
    resolved = await execution.resolve_map_node_over_list_results(raw)
    needed = set(sum([r for r in resolved if isinstance(r, list)], []))
    # --- replicated engine filter (execution.py, map_node_over_list) ---
    filtered = [
        x
        for x in sorted(needed)
        if isinstance(x, str) and (x not in input_data_all or x in missing_keys)
    ]
    # --- end replication ---
    error = None
    for name in filtered:
        try:
            # engine: execution_list.make_input_strong_link(unique_id, i) —
            # the prompt's node key, not the class type
            el.make_input_strong_link(NODE_ID, name)
        except NodeInputError as exc:
            error = exc
            break
    return {"needed": sorted(needed), "filtered": filtered, "error": error}


async def _execute_pass(el, dynprompt, inputs, node_id):
    """Run the node through the real v3 argument mapping and output merge."""
    class_def = nodes.NODE_CLASS_MAPPINGS[node_id]
    # unique_id is the prompt's node key (NODE_ID), not the class type
    input_data_all, _mk, v3_data = execution.get_input_data(
        inputs, class_def, NODE_ID, el, dynprompt, {}
    )
    obj = class_def()
    output, _ui, _has_subgraph, _has_pending = await execution.get_output_data(
        "test", NODE_ID, obj, input_data_all, v3_data=v3_data
    )
    return output


# -------------------------------------------------------------------- tests
class TestRegistrationAndSchema(unittest.TestCase):
    def test_entrypoint_returns_extension_with_both_nodes(self):
        magik_switch_mod = import_module(f"{PACK.__name__}.magik_switch")
        self.assertIsInstance(_EXT, magik_switch_mod.MagikSwitchExtension)
        self.assertEqual(
            [c.GET_SCHEMA().node_id for c in NODE_LIST], [SIMPLE_ID, MULTI_ID]
        )

    def test_web_directory(self):
        self.assertEqual(PACK.WEB_DIRECTORY, "./js")

    def test_engine_registration(self):
        # mirrors nodes.py: NODE_CLASS_MAPPINGS[schema.node_id] = node_cls
        self.assertIs(nodes.NODE_CLASS_MAPPINGS[SIMPLE_ID], MAGIK_SIMPLE_SWITCH)
        self.assertIs(nodes.NODE_CLASS_MAPPINGS[MULTI_ID], MAGIK_MULTI_SWITCH)
        self.assertEqual(
            nodes.NODE_DISPLAY_NAME_MAPPINGS[SIMPLE_ID], "Magik Simple Switch"
        )
        self.assertEqual(
            nodes.NODE_DISPLAY_NAME_MAPPINGS[MULTI_ID], "Magik Multi Switch"
        )

    def test_simple_switch_schema(self):
        spec = MAGIK_SIMPLE_SWITCH.INPUT_TYPES()
        self.assertEqual(sorted(spec["required"]), ["FALSE", "TRUE", "switch"])
        self.assertFalse(spec.get("optional"))
        for name in ("TRUE", "FALSE"):
            io_type, info = spec["required"][name]
            self.assertEqual(io_type, "*")
            self.assertTrue(info.get("lazy"))
        io_type, info = spec["required"]["switch"]
        self.assertEqual(io_type, "BOOLEAN")
        self.assertTrue(info["default"])
        self.assertEqual(info["label_on"], "TRUE")
        self.assertEqual(info["label_off"], "FALSE")
        self.assertEqual(MAGIK_SIMPLE_SWITCH.FUNCTION, "EXECUTE_NORMALIZED")
        self.assertEqual(MAGIK_SIMPLE_SWITCH.CATEGORY, "Magik/Util")
        self.assertEqual(MAGIK_SIMPLE_SWITCH.RETURN_TYPES, ["*"])
        self.assertEqual(MAGIK_SIMPLE_SWITCH.RETURN_NAMES, ["output"])
        self.assertFalse(MAGIK_SIMPLE_SWITCH.ACCEPT_ALL_INPUTS)

    def test_multi_switch_schema(self):
        spec = MAGIK_MULTI_SWITCH.INPUT_TYPES()
        self.assertEqual(sorted(spec["required"]), ["index"])
        self.assertFalse(spec.get("optional"))
        io_type, info = spec["required"]["index"]
        self.assertEqual(io_type, "INT")
        self.assertEqual(info["default"], 1)
        self.assertEqual(info["min"], 1)
        self.assertEqual(info["max"], 1024)
        self.assertEqual(MAGIK_MULTI_SWITCH.FUNCTION, "EXECUTE_NORMALIZED")
        self.assertEqual(MAGIK_MULTI_SWITCH.CATEGORY, "Magik/Util")
        self.assertEqual(MAGIK_MULTI_SWITCH.RETURN_TYPES, ["*"])
        self.assertEqual(MAGIK_MULTI_SWITCH.RETURN_NAMES, ["output"])
        self.assertTrue(MAGIK_MULTI_SWITCH.ACCEPT_ALL_INPUTS)

    def test_lazy_override_detection(self):
        # execution.py gates the lazy protocol on first_real_override(...)
        self.assertIsNotNone(
            first_real_override(MAGIK_SIMPLE_SWITCH, "check_lazy_status")
        )
        self.assertIsNone(
            first_real_override(MAGIK_MULTI_SWITCH, "check_lazy_status")
        )


class TestSimpleSwitchCheckLazyStatus(unittest.TestCase):
    """Contract mirrors the combo-switch regression suite: the engine omits
    unconnected inputs from the check_lazy_status call entirely, while a
    connected-but-unevaluated lazy input arrives as None."""

    def test_selected_connected_unevaluated_is_requested(self):
        self.assertEqual(
            MAGIK_SIMPLE_SWITCH.check_lazy_status(True, TRUE=None), ["TRUE"]
        )
        self.assertEqual(
            MAGIK_SIMPLE_SWITCH.check_lazy_status(False, FALSE=None), ["FALSE"]
        )

    def test_selected_resolved_not_requested_again(self):
        self.assertEqual(MAGIK_SIMPLE_SWITCH.check_lazy_status(True, TRUE="x"), [])
        self.assertEqual(MAGIK_SIMPLE_SWITCH.check_lazy_status(False, FALSE="y"), [])

    def test_only_selected_branch_considered(self):
        self.assertEqual(
            MAGIK_SIMPLE_SWITCH.check_lazy_status(True, TRUE=None, FALSE=None),
            ["TRUE"],
        )
        self.assertEqual(
            MAGIK_SIMPLE_SWITCH.check_lazy_status(False, TRUE=None, FALSE=None),
            ["FALSE"],
        )

    def test_unconnected_selected_branch_is_not_requested(self):
        """Regression contract (combo-switch): absent keys mean unconnected;
        requesting them makes the engine raise NodeInputError and fail the
        whole prompt. Absent must degrade to no request; present-but-None
        means connected-but-unevaluated and must be requested."""
        self.assertEqual(MAGIK_SIMPLE_SWITCH.check_lazy_status(True), [])
        self.assertEqual(MAGIK_SIMPLE_SWITCH.check_lazy_status(False), [])
        self.assertEqual(MAGIK_SIMPLE_SWITCH.check_lazy_status(True, TRUE=None), ["TRUE"])


class TestSimpleSwitchExecute(unittest.TestCase):
    def test_selects_branch(self):
        self.assertEqual(
            MAGIK_SIMPLE_SWITCH.execute(True, TRUE="t", FALSE="f").result, ("t",)
        )
        self.assertEqual(
            MAGIK_SIMPLE_SWITCH.execute(False, TRUE="t", FALSE="f").result, ("f",)
        )

    def test_unconnected_branches_yield_none_output(self):
        out = MAGIK_SIMPLE_SWITCH.execute(True)
        self.assertEqual(out.result, (None,))


class TestMultiSwitchUnit(unittest.TestCase):
    def test_selects_nth_connected_slot_in_number_order(self):
        out = MAGIK_MULTI_SWITCH.execute(index=2, Input1="a", Input2="b", Input3="c")
        self.assertEqual(out.result, ("b",))

    def test_slot_order_is_numeric_not_argument_order(self):
        out = MAGIK_MULTI_SWITCH.execute(index=2, Input3="c", Input1="a", Input2="b")
        self.assertEqual(out.result, ("b",))

    def test_index_clamped_to_connected_count(self):
        self.assertEqual(
            MAGIK_MULTI_SWITCH.execute(index=99, Input1="a", Input2="b").result,
            ("b",),
        )
        self.assertEqual(
            MAGIK_MULTI_SWITCH.execute(index=0, Input1="a", Input2="b").result,
            ("a",),
        )
        self.assertEqual(
            MAGIK_MULTI_SWITCH.execute(index=-5, Input1="a").result, ("a",)
        )

    def test_gaps_select_among_connected_slots(self):
        # Input2 unconnected: connected slots are [Input1, Input3]; index 2 -> Input3
        out = MAGIK_MULTI_SWITCH.execute(index=2, Input1="a", Input3="c")
        self.assertEqual(out.result, ("c",))

    def test_none_valued_slots_are_skipped(self):
        out = MAGIK_MULTI_SWITCH.execute(index=2, Input1="a", Input2=None, Input3="c")
        self.assertEqual(out.result, ("c",))

    def test_non_slot_kwargs_ignored(self):
        out = MAGIK_MULTI_SWITCH.execute(index=1, foo="x", Input1="a")
        self.assertEqual(out.result, ("a",))

    def test_no_connected_inputs_raises(self):
        with self.assertRaises(ValueError) as ctx:
            MAGIK_MULTI_SWITCH.execute(index=1)
        self.assertIn("no inputs connected", str(ctx.exception))


class TestLazyProtocolSimpleSwitch(unittest.IsolatedAsyncioTestCase):
    """Engine-level scenarios against the real lazy machinery."""

    async def test_switch_true_schedules_only_true_branch(self):
        inputs = {"switch": True, "TRUE": SRC_111, "FALSE": SRC_222}
        dynprompt = DynamicPrompt(make_prompt(inputs))
        el = build_execution_list(dynprompt)
        r = await _lazy_pass(el, dynprompt, inputs, SIMPLE_ID)
        self.assertIsNone(r["error"])
        self.assertEqual(r["needed"], ["TRUE"])
        self.assertIn("10", el.pendingNodes)
        self.assertNotIn("11", el.pendingNodes)  # unselected upstream stays put
        # simulate upstream execution + caching, then run the node
        el.execution_cache[NODE_ID]["10"] = FakeCached([[111]])
        out = await _execute_pass(el, dynprompt, inputs, SIMPLE_ID)
        self.assertEqual(out, [[111]])

    async def test_switch_false_schedules_only_false_branch(self):
        inputs = {"switch": False, "TRUE": SRC_111, "FALSE": SRC_222}
        dynprompt = DynamicPrompt(make_prompt(inputs))
        el = build_execution_list(dynprompt)
        r = await _lazy_pass(el, dynprompt, inputs, SIMPLE_ID)
        self.assertIsNone(r["error"])
        self.assertEqual(r["needed"], ["FALSE"])
        self.assertIn("11", el.pendingNodes)
        self.assertNotIn("10", el.pendingNodes)
        el.execution_cache[NODE_ID]["11"] = FakeCached([[222]])
        out = await _execute_pass(el, dynprompt, inputs, SIMPLE_ID)
        self.assertEqual(out, [[222]])

    async def test_cached_selected_branch_skips_lazy_scheduling(self):
        inputs = {"switch": True, "TRUE": SRC_111, "FALSE": SRC_222}
        dynprompt = DynamicPrompt(make_prompt(inputs))
        el = build_execution_list(dynprompt)
        el.execution_cache[NODE_ID]["10"] = FakeCached([[111]])  # already evaluated
        r = await _lazy_pass(el, dynprompt, inputs, SIMPLE_ID)
        self.assertIsNone(r["error"])
        self.assertEqual(r["needed"], [])  # resolved value present -> nothing requested
        self.assertEqual(r["filtered"], [])
        self.assertNotIn("11", el.pendingNodes)
        out = await _execute_pass(el, dynprompt, inputs, SIMPLE_ID)
        self.assertEqual(out, [[111]])

    async def test_unconnected_unselected_branch_is_fine(self):
        inputs = {"switch": True, "TRUE": SRC_111}  # FALSE omitted entirely
        dynprompt = DynamicPrompt(make_prompt(inputs))
        el = build_execution_list(dynprompt)
        r = await _lazy_pass(el, dynprompt, inputs, SIMPLE_ID)
        self.assertIsNone(r["error"])
        self.assertEqual(r["needed"], ["TRUE"])
        el.execution_cache[NODE_ID]["10"] = FakeCached([[111]])
        out = await _execute_pass(el, dynprompt, inputs, SIMPLE_ID)
        self.assertEqual(out, [[111]])

    async def test_unconnected_selected_branch_degrades_to_none(self):
        """Regression contract: switch=True with TRUE omitted from the prompt
        (as the UI serializes a disconnected input) must NOT raise
        NodeInputError; the node must output None instead of failing the prompt."""
        inputs = {"switch": True, "FALSE": SRC_222}  # TRUE omitted
        dynprompt = DynamicPrompt(make_prompt(inputs))
        el = build_execution_list(dynprompt)
        r = await _lazy_pass(el, dynprompt, inputs, SIMPLE_ID)
        if r["error"] is not None:
            self.fail(f"unconnected selected branch raised: {r['error']!r}")
        self.assertEqual(r["needed"], [])
        self.assertEqual(r["filtered"], [])
        out = await _execute_pass(el, dynprompt, inputs, SIMPLE_ID)
        self.assertEqual(out, [[None]])

    async def test_explicit_null_selected_input_yields_none(self):
        """Synthetic: an API prompt carrying "TRUE": null (not what the UI
        sends) is present-but-not-a-link; the engine filter drops it and the
        node outputs None — no strong link, no error, FALSE never consulted."""
        inputs = {"switch": True, "TRUE": None, "FALSE": SRC_222}
        dynprompt = DynamicPrompt(make_prompt(inputs))
        el = build_execution_list(dynprompt)
        el.execution_cache[NODE_ID]["11"] = FakeCached([[222]])  # surfaces if consulted
        r = await _lazy_pass(el, dynprompt, inputs, SIMPLE_ID)
        self.assertIsNone(r["error"])
        self.assertEqual(r["needed"], ["TRUE"])  # node requested it ...
        self.assertNotIn("TRUE", r["filtered"])  # ... engine filtered it (present, not missing)
        out = await _execute_pass(el, dynprompt, inputs, SIMPLE_ID)
        self.assertEqual(out, [[None]])


class TestLazyProtocolMultiSwitch(unittest.IsolatedAsyncioTestCase):
    """MultiSwitch has no lazy protocol (no check_lazy_status override);
    these drive the ACCEPT_ALL_INPUTS argument mapping through the engine."""

    async def test_selects_nth_cached_slot(self):
        inputs = {"index": 2, "Input1": SRC_111, "Input2": SRC_222, "Input3": SRC_333}
        dynprompt = DynamicPrompt(make_prompt(inputs, MULTI_ID))
        el = build_execution_list(dynprompt)
        el.execution_cache[NODE_ID]["10"] = FakeCached([[111]])
        el.execution_cache[NODE_ID]["11"] = FakeCached([[222]])
        el.execution_cache[NODE_ID]["12"] = FakeCached([[333]])
        out = await _execute_pass(el, dynprompt, inputs, MULTI_ID)
        self.assertEqual(out, [[222]])

    async def test_gap_selects_among_connected_slots(self):
        # Input2 omitted: connected slots are [Input1, Input3]; index 2 -> 333
        inputs = {"index": 2, "Input1": SRC_111, "Input3": SRC_333}
        dynprompt = DynamicPrompt(make_prompt(inputs, MULTI_ID))
        el = build_execution_list(dynprompt)
        el.execution_cache[NODE_ID]["10"] = FakeCached([[111]])
        el.execution_cache[NODE_ID]["12"] = FakeCached([[333]])
        out = await _execute_pass(el, dynprompt, inputs, MULTI_ID)
        self.assertEqual(out, [[333]])

    async def test_index_clamped_via_engine(self):
        inputs = {"index": 99, "Input1": SRC_111, "Input2": SRC_222}
        dynprompt = DynamicPrompt(make_prompt(inputs, MULTI_ID))
        el = build_execution_list(dynprompt)
        el.execution_cache[NODE_ID]["10"] = FakeCached([[111]])
        el.execution_cache[NODE_ID]["11"] = FakeCached([[222]])
        out = await _execute_pass(el, dynprompt, inputs, MULTI_ID)
        self.assertEqual(out, [[222]])

    async def test_no_connected_inputs_fails_with_value_error(self):
        inputs = {"index": 1}  # no InputN keys at all
        dynprompt = DynamicPrompt(make_prompt(inputs, MULTI_ID))
        el = build_execution_list(dynprompt)
        with self.assertRaises(ValueError) as ctx:
            await _execute_pass(el, dynprompt, inputs, MULTI_ID)
        self.assertIn("no inputs connected", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()