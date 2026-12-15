# Public scene and task descriptions

Collaborators must provide or review a description before evaluation. Do not ask the agent to infer hidden scoring requirements.

Use `descriptions/<task>.json`. All four fields are delivered to the model; the runner saves the exact assembled text in `protocol.json`.

| Field | What to write |
|---|---|
| `scene` | Visible workspace, objects, fixtures and tools. Describe randomized possibilities accurately. |
| `objective_and_rules` | Goal; required sequence; containment/support/release/orientation conditions; acceptable alternatives. |
| `observation_rules` | Available cameras; how visual inspection counts; what may be remembered or revisited. |
| `termination_rules` | Permanent failures and stopping rules. Distinguish them from temporary incomplete progress. |

A ready example is [label_memory.json](descriptions/label_memory.json). It says: inspect both underside labels before concealment; keep labels face down afterwards; stack on the pad; weigh then correctly sort each package before weighing the other. Main wrist visibility counts. Reinspection or an incorrect sequence permanently fails. Two same-color labels may use the same tray.

To provide your own description:

1. Read the native checker and `evaluation/defaults.json`; identify every scored rule.
2. Copy the task JSON and write all four fields in plain language. Define directions relative to the robot or fixture. Avoid ambiguous “left” without a reference.
3. Flag unreasonable or invisible requirements before running. Do not silently relax scoring to match your description.
4. Set `description_file` to the absolute path in your copied run config. Keep `task` equal to the selected task.
5. Run preflight, read its generated `instruction.txt`, and inspect all three camera PNGs.
6. Freeze description/config before held-out runs. If either changes, start a separately labelled experiment.

The loader rejects empty fields, missing fields, mismatched tasks, and obvious template placeholders. This checks formatting, **not semantic agreement with the checker**; the researcher must perform that review. The supplied non-label descriptions are starting points and require task-specific review. They do not grant a validated campaign claim for other tasks.

Do not include: hidden labels/assignments, exact simulator object coordinates, demonstrations, expert action sequences, previous successful programs, private debugging conclusions, credentials or API keys. Explain requirements, not a solution program.

## Dual-arm tasks

The twenty `descriptions/task*.json` files contain the English translation of the user-approved dual-arm descriptions. They use the same four task fields as the single-arm files. The policy assigns work between arms; required cooperation, support, and handoffs still apply.

For `task31_repair_kit`, append only the `public_order_text` from the `public_order_variants` entry matching the selected `episode_NNN`. The five variants cover the ten held-out repair-kit cases. Do not append the legacy scene instruction or orders for another case.

Robot/controller interface documentation is supplied separately by the dual-arm adapter. These files are task descriptions, not a new evaluator. Existing native checkers still contain some fixed-arm and preset-sequence restrictions; updating descriptions does not claim those scorer restrictions have been changed or validated against free arm assignment.
