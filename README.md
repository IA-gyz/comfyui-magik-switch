# Magik Switch

Extract this folder into ComfyUI/custom_nodes/, restart ComfyUI, then refresh the browser.
Find the nodes under **Magik/Util**.

Two control-flow nodes. **Magik Simple Switch** picks between two connections with a
boolean: wire a TRUE source and a FALSE source, set the `switch` widget, and `output`
carries the selected value. **Magik Multi Switch** picks the Nth of many connections:
`Input1`, `Input2`, ... sockets are added by the frontend as you connect, and the
`index` widget selects which one reaches `output`.

Typical use: connect two checkpoint loaders to a Multi Switch, set `index`, feed
`output` into the rest of the workflow. Or gate a branch with the Simple Switch.

- **Magik Simple Switch** (`Magik.SimpleSwitch`): inputs `TRUE` and `FALSE` (any type,
  lazy) plus `switch` (boolean, default TRUE, labelled TRUE/FALSE). Only the selected
  branch is ever evaluated — the unselected branch does not run.
- **Magik Multi Switch** (`Magik.MultiSwitch`): input `index` (INT, 1–1024, default 1)
  and any number of `*` (any type) dynamic inputs. The node collects the connected
  `InputN` slots, sorts them by slot number, and outputs the index-th one; the index is
  clamped to the number of connected slots. Execution fails with an error if nothing
  is connected.
- Frontend (`js/magik_multi_switch.js`): always keeps one free input slot, pulls
  remaining links down so there are no gaps when a connection is removed, and clamps
  the `index` widget to 1..connected count. Re-runs on node creation, connection
  changes, and workflow load.
- Registers through the ComfyUI v3 extension API (`comfy_entrypoint`); there are no
  legacy `NODE_CLASS_MAPPINGS`.

No extra dependencies.
