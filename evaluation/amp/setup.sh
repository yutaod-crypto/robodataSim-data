#!/usr/bin/env bash
set -euo pipefail
# Choose a large writable disk, e.g. /media/your-user/T7/horizon-amp.
PREFIX=${1:?Usage: bash evaluation/amp/setup.sh /absolute/environment/directory}
PREFIX=$(realpath -m "$PREFIX")
PACKAGE=$(cd -- "$(dirname -- "$0")" && pwd)
REPO=$(cd "$PACKAGE/../.." && pwd)
command -v uv >/dev/null || { echo 'Install uv first: https://docs.astral.sh/uv/'; exit 1; }
command -v bwrap >/dev/null || { echo 'Install bubblewrap (sudo apt install bubblewrap).'; exit 1; }
mkdir -p "$PREFIX"
if [ ! -d "$PREFIX/ml-amp/.git" ]; then git clone https://github.com/apple-aiml-research/ml-amp.git "$PREFIX/ml-amp"; fi
git -C "$PREFIX/ml-amp" checkout --detach d887c5f2accb258a633cd6d3db308adc677a7a27
uv venv --python 3.11 "$PREFIX/agent"
uv pip install --python "$PREFIX/agent/bin/python" -r "$PACKAGE/requirements-agent.lock.txt"
uv pip install --python "$PREFIX/agent/bin/python" --no-deps -e "$PREFIX/ml-amp"
uv venv --python 3.14 "$PREFIX/sim"
uv pip install --python "$PREFIX/sim/bin/python" -e "$REPO/test scene example"
# AMP's simulator bridge is pure Python; upstream agent itself requires Python 3.11.
"$PREFIX/sim/bin/python" - "$PREFIX/ml-amp/src" <<'PY'
import pathlib,sys,sysconfig
(pathlib.Path(sysconfig.get_paths()['purelib'])/'amp-bridge.pth').write_text(sys.argv[1]+'\n')
PY
# Quote paths safely; do not write authentication into this file.
{
 printf 'export HORIZON_SIM_PYTHON=%q\n' "$PREFIX/sim/bin/python"
 printf 'export HORIZON_AMP_PYTHON=%q\n' "$PREFIX/agent/bin/python"
 printf 'export HORIZON_SCRATCH=%q\n' "$PREFIX/private-scratch"
 printf 'export MUJOCO_GL=egl PYNPUT_BACKEND=dummy OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1\n'
} > "$PREFIX/env.sh"
mkdir -p "$PREFIX/private-scratch";chmod 700 "$PREFIX/private-scratch"
echo "Ready. Source $PREFIX/env.sh. Read the README before running."
