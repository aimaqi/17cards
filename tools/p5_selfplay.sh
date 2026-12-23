#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (( $# < 2 )); then
    echo '用法  bash tools/p5_selfplay.sh 试验名 start [--hours 0] [--pilot-gens 64] | extend --hours 2 | resume | report | status | rollback | export 目录' >&2
    exit 2
fi
[[ $1 =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
root="runs/p5/$1"
action=$2
shift 2
defaults=()
if [[ $action == start ]]; then
    defaults=(--p5-from runs/p4/pilot01 --offset 500000000 --hours 0)
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "${DDZ_PYTHON:-/root/.venvs/ddz/bin/python}" -u -m ddz.cli.champion "$root" "$action" "${defaults[@]}" "$@"
