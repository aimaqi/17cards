#!/usr/bin/env bash
# Use the selected P2-6 policy. Keep the regular advisor defaults independent.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin=${DDZ_PYTHON:-/root/.venvs/ddz/bin/python}
policy=${DDZ_CHECKPOINT:-runs/p2-6/decay-2h/champion.pt}
if [[ ! -s "$policy" ]]; then
    echo "找不到冠军权重 $policy，请用 DDZ_CHECKPOINT 指定已有策略文件。" >&2
    exit 1
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "$python_bin" -m ddz.cli.advisor --checkpoint "$policy" --search-profile adaptive3 "$@"
