#!/usr/bin/env bash
# The advisor reads only verified snapshots. Training never changes the selected model.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin=${DDZ_PYTHON:-/root/.venvs/ddz/bin/python}
if [[ ! -x "$python_bin" ]]; then
    echo "找不到斗地主运行环境 $python_bin，请确认正在使用原来的 Ubuntu。" >&2
    exit 1
fi
if [[ -n "${DDZ_CHECKPOINT:-}" && "$DDZ_CHECKPOINT" != recommended && ! -f "$DDZ_CHECKPOINT" ]]; then
    echo "没有找到指定的模型文件 $DDZ_CHECKPOINT，请检查路径或取消 DDZ_CHECKPOINT 设置。" >&2
    exit 1
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# A single table needs only a few CPU milliseconds. Keep the GPU available
# for training and allow an explicit --device cuda override.
exec "$python_bin" -m ddz.cli.advisor --checkpoint "${DDZ_CHECKPOINT:-recommended}" \
    --rule classic_rob_v1 --arch large_v1 --search-profile none --device cpu "$@"
