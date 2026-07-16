#!/usr/bin/env bash
# One-shot setup + run for the describe+embed pipeline on Sherlock (Stanford HPC).
#
#   export ANTHROPIC_API_KEY=sk-ant-...   # the ONLY thing you need to provide
#   ./setup.sh                            # installs deps, runs describe.py + embed.py
#
# Everything HPC-specific (cache dirs off $HOME, the Python pin, the CUDA torch
# build) is hardcoded below for this account (rli2 / tomyyc) and this cluster.
# Run it on a GPU node, since step 2 (embed) needs CUDA, e.g.:
#   srun -p rli2 --gpus-per-node=1 --cpus-per-task=8 --time=08:00:00 --pty bash
set -euo pipefail
cd "$(dirname "$0")"

# --- Hardcoded Sherlock paths (rli2 / tomyyc) -------------------------------
# Keep the ~16 GB Qwen model + multi-GB wheel caches OFF $HOME (which has a
# ~15 GB quota that they would otherwise blow).
export HF_HOME=/home/groups/rli2/tomyyc/hf_cache
export UV_CACHE_DIR=/home/groups/rli2/tomyyc/uv_cache
mkdir -p "$HF_HOME" "$UV_CACHE_DIR"

# --- API key ----------------------------------------------------------------
# Prefer an exported ANTHROPIC_API_KEY; fall back to a local .env if present.
if [ -f .env ]; then
  set -a; . ./.env; set +a
fi
if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  echo "ERROR: ANTHROPIC_API_KEY is not set." >&2
  echo "       Run:  export ANTHROPIC_API_KEY=sk-ant-...   then re-run ./setup.sh" >&2
  exit 1
fi

# --- uv ---------------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
  echo "installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# --- CUDA torch build -------------------------------------------------------
# Pinned to cu121 in pyproject.toml. Override without editing the file, e.g.:
#   UV_TORCH_INDEX=cu118 ./setup.sh     (match `nvidia-smi` on your GPU node)
if [ -n "${UV_TORCH_INDEX:-}" ]; then
  echo "using torch index ${UV_TORCH_INDEX}"
  sed -i "s#/whl/cu[0-9]\+#/whl/${UV_TORCH_INDEX}#" pyproject.toml
fi

# --- Environment ------------------------------------------------------------
# Standard CPython 3.12 (GIL-enabled) so uv installs prebuilt wheels instead of
# building from source. The version caps in pyproject.toml keep glibc-2.17
# (manylinux2014) wheels available for Sherlock's CentOS 7 nodes.
uv python install 3.12
uv sync --python 3.12

# --- Step 1: describe (Claude Sonnet 4.6; CPU + internet; resumable) --------
echo ""
echo "== step 1/2: describe (Claude Sonnet 4.6) =="
uv run python describe.py

# --- Step 2: embed (Qwen3-Embedding-8B; GPU) --------------------------------
echo ""
echo "== step 2/2: embed (Qwen3-Embedding-8B) =="
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  echo "WARNING: no GPU visible — embed.py will be extremely slow on CPU." >&2
  echo "         Run this on a GPU node: srun -p rli2 --gpus-per-node=1 --pty bash" >&2
fi
uv run python embed.py

echo ""
echo "Done. Artifacts in ./outputs/ — commit them:"
echo "  git add outputs/ && git commit -m 'bake similarity artifacts' && git push"
