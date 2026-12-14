# HorizonLogic with AMP

Run the published single-arm test scenes with AMP, your own model access, three RGB-D cameras, and replayable recordings. **150 model calls per episode** is the default and can be changed with `--max-calls`.

This is the portable HorizonLogic integration, not an official Apple benchmark release. It preserves AMP's policy tools and adds the HorizonLogic simulator bridge and declared context/transport adaptations.

| Setting | Released configuration |
|---|---|
| Harness | AMP1 basic, pinned upstream commit `d887c5f2accb258a633cd6d3db308adc677a7a27` |
| Model in the original run | `gpt-6-astra`, medium effort; requires your own access |
| Model access | Codex login **or your own API key** |
| Model-call budget | **150** per episode |
| Wall budget | 7,200 seconds per episode |
| Robot budget | Published task-specific step budget; label memory: 9,590 steps |
| Robot control | Panda; seven absolute joint targets plus gripper closed fraction, 20 Hz |
| Cameras | `ego`, `robot0_eye_in_hand`, `wrist_lower`; separate 800×512 RGB/depth |
| Scene | Enhanced visuals; frozen test reset and native physical geometry preserved |
| Test selection | Repository `horizonlogic_20261203` manifest; no guessed “last ten” |
| Independence | Fresh policy program and conversation for every episode |
| Recording | Applied actions, full physics state, semantic context, three MP4s, final checks |
| Acceptance | Independent action replay must reproduce state and score |

**Coverage:** label memory reproduces the completed campaign's description, camera configuration, scoring and no-reinspection/off-table termination. The shared bridge loads all 20 single-arm tasks. Other tasks require their own description/rule review and `--allow-unvalidated-task`; this release does not claim their full campaign-specific public cues or early-failure adaptations are reproduced. Dual-arm execution is not implemented here; collaborators can adapt the current setup using the [dual-arm porting guide](DUAL_ARM.md). See [validation](validation/README.md).

## 1. Download code, test starts and assets

Use Git LFS. A GitHub source ZIP can contain LFS pointer text instead of initial states. Repository access is required if this repository is private.

To avoid downloading training videos:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --sparse https://github.com/yutaod-crypto/robodataSim-data.git
cd robodataSim-data
git sparse-checkout set evaluation docs splits/horizonlogic_20261203/single_arm_initial_states 'test scene example'
python3 evaluation/amp/download_inputs.py
git lfs pull --include='data/*/single_arm/*/provenance/source_evidence/initial_states/*.npz,test scene example/**' --exclude=''
```

`download_inputs.py` expands the checkout to the required scene/state/context/camera directories listed by the manifest. It does not download demonstration action trajectories. The runtime and existing asset bundle are shared with the benchmark; the AMP folder contains the enhanced XML plus six additional deduplicated visual textures. Each file is checksum-checked on loading.

## 2. Install the two environments

Linux/Ubuntu with working MuJoCo EGL rendering, GPU driver, `git`, `git-lfs`, `bubblewrap`, and [uv](https://docs.astral.sh/uv/). Use a disk with room for environments and recordings. Do not disable the policy sandbox if user namespaces are unavailable; fix the machine's bubblewrap support first.

```bash
bash evaluation/amp/setup.sh /absolute/path/to/horizon-amp-env
source /absolute/path/to/horizon-amp-env/env.sh
```

The agent uses Python 3.11; the frozen simulator uses Python 3.14 and MuJoCo 3.9.0. AMP's pure-Python bridge is exposed to the simulator through a `.pth` file. No training package, successful trajectory, or collection helper is imported. The upstream checkout is pinned; do not update it silently during a campaign.

## 3. Choose your own model access

### Direct API

```bash
read -rsp 'API key: ' OPENAI_API_KEY; echo
export OPENAI_API_KEY
cp evaluation/amp/configs/label-memory-api.json /absolute/path/to/my-api-config.json
```

Edit the copied JSON: set `model` to the actual model identifier available from your provider and retain `max_calls: 150`. Default `provider: openai-chat` and `endpoint: https://api.openai.com/v1` use OpenAI Chat Completions. Your endpoint must support vision, native function calls, streaming, and the chosen reasoning setting. `gpt-6-astra` is the recorded account model identifier, **not a promise that your API account exposes that ID**. Choose explicitly; there is no silent model substitution.

For a compatible third-party endpoint, change `endpoint` and `model`. Compatibility is not universal: this adapter sends `max_completion_tokens`, `reasoning_effort`, and native tool calls. For a model without reasoning controls, set `effort` to `null`. Native Gemini/Anthropic transports require an additional port and budget/usage tests; this release accepts `openai-chat` only. An OpenAI-compatible gateway is usable only if it meets the interface above.

Keys stay in the local environment. Never put a key in the JSON, description, Git repository, issue, or shared results. API usage is billed to your provider account. See [OpenAI authentication](https://developers.openai.com/codex/auth/) and [API parameters](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).

### Codex account login

```bash
codex login
codex login status
export HORIZON_CODEX_BIN="$(command -v codex)"
```

Use `configs/label-memory-login.json`. This reproduces the account-session transport rather than direct API billing. The tested CLI was **0.162.0-alpha.17.2**. Your CLI must support `exec`, `resume`, `--ignore-user-config`, `--output-schema`, images, and the recorded JSON event/usage schema. Other CLI versions are not guaranteed compatible. The sandbox expects your own local `~/.codex/auth.json`; keyring-only login needs a local file-credential setup permitted by your administrator. Credentials and private sessions are not distributed. Model availability depends on your account.

## 4. Review the description and run preflight

**Before every task:** read the actual scoring code, report unreasonable rules, review the scene/task description, and inspect the enhanced camera views. See [description guide](DESCRIPTIONS.md) and [checklist](PRE_EVAL_CHECKLIST.md).

The supplied label-memory description explicitly prohibits reinspection and explains the main-wrist visibility requirement. It is identical to the text delivered in the completed local run. To customize a description, copy its JSON, fill all four sections, set `description_file` in your config to its absolute path, and use a new output directory. Do not disclose demonstration solutions, hidden labels, exact object coordinates, or previous programs. Description changes create a different experimental condition.

```bash
export HORIZON_RUN_CONFIG=/absolute/path/to/my-api-config.json
AMP_TASK=label_memory AMP_EVAL_EPISODE=7 "$HORIZON_SIM_PYTHON" \
  evaluation/amp/runner/preflight.py /absolute/path/to/preflight-label7
```

This makes no model calls or robot actions by default. Review the three PNGs and `instruction.txt`. `--hold-steps 4` is an optional adapter diagnostic, not a scored policy run. Do not tune a policy on held-out diagnostics.

## 5. Run one case, then the ten-case batch

```bash
"$HORIZON_AMP_PYTHON" evaluation/amp/run.py \
  --config /absolute/path/to/my-api-config.json \
  --task label_memory --episodes 7 --max-calls 150 \
  --output /absolute/path/to/results/label-api-one

"$HORIZON_AMP_PYTHON" evaluation/amp/run.py \
  --config /absolute/path/to/my-api-config.json \
  --task label_memory --episodes all --max-calls 150 \
  --output /absolute/path/to/results/label-api-ten
```

Use separate output folders for pilot and official evaluations; do not count the same test state twice or tune on its outcome. Label-memory test indices are **7, 12, 17, 21, 27, 34, 36, 39, 40, 42**. `--episodes all` looks them up in the published manifest. For another task, review its description and camera preflight first, then explicitly pass `--allow-unvalidated-task`.

The runner advances the selected cases, preserves completed results on restart, and refuses to overwrite partial attempts. A file lock prevents duplicate supervisors. Transient account requests have bounded backoff without replaying robot actions; API requests use bounded upstream HTTP retries. **Unknown/partial failures stop for investigation**; policy failures are never automatically retried. A fresh retry must use a separately labelled output and be reported as an infrastructure retry. This portable runner does not silently resume Python state after a crashed simulator.

For terminal-independent execution, run the same command in `tmux`, or a user `systemd-run` service with the environment above. See [monitoring](MONITORING.md). Successful launch is not a completed experiment: check `status.json`, per-case logs and `validated_result.json`.

## Caching and context

| Layer | Behavior |
|---|---|
| Codex login | Continue the episode's existing transport session; append new messages only |
| Duplicate login images | Reference exact byte-identical images already attached in that session; explicit image requests reattach |
| AMP context | Trigger at 80 images or 18 MB base64; trim toward 12 images / 25% byte budget, with token headroom |
| Session rebuild | Rebuild from AMP's retained history after trimming or a failed transport session |
| Direct API | Send the retained history with a stable prefix; provider manages prompt caching |
| Between episodes | No conversation, solver, generated summary or Python program reuse |

API mode does not send Codex-specific image-reference markers. [OpenAI prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching) is automatic on supported models and depends on an exact matching prefix; a session or repeated task does not guarantee a cache hit. Record actual cached-input usage. No cost-per-episode or cache-hit guarantee is made. API and login modes are distinct transport conditions even with identical robot budgets.

## Results and provenance

Each case stores `protocol.json` (actual instruction and config), `applied_actions.jsonl`, `terminal_state.npz`, `simulator_final.json`, `videos/{ego,robot0_eye_in_hand,wrist_lower}.mp4`, and `validated_result.json`. AMP keeps tool traces and token usage under `episode/`; login mode additionally records per-call cache/segment/retry metadata. Recordings are 5 fps sampled every four control steps; actions/full states are recorded at every 20 Hz control step. Exact replay uses actions, not MP4 interpolation.

Keep raw runs private until reviewed: logs can contain model outputs and private session details. Publish only reviewed summaries/videos/trajectories, never `private-scratch`, authentication, operator keys or unreviewed model traces. Private scratch is outside canonical results and is not needed to replay the robot.

`SHA256SUMS` freezes package sources/assets. `provenance.json` records the upstream and benchmark revisions and original module digests. The original campaign is unchanged. See [third-party notices](THIRD_PARTY_NOTICES.md).
