#!/usr/bin/env bash
# Each start uses a new P4 branch. All other actions use the same champion registry.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (( $# < 2 )); then
    echo '用法  bash tools/p4_joint.sh 试验名 start [--hours 0] [--pilot-gens 64] | extend --hours 2 | resume | status | rollback | export 目录' >&2
    exit 2
fi
[[ $1 =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
root="runs/p4/$1"
action=$2
shift 2
defaults=()
if [[ $action == start ]]; then
    defaults=(--source runs/p2-6/decay-16h/stage53-e350s7kt --team runs/farmers-1217/full/team.pt
              --offset 132000000 --hours 0 --decay-gens 5000)
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "${DDZ_PYTHON:-/root/.venvs/ddz/bin/python}" -u -m ddz.cli.champion "$root" "$action" "${defaults[@]}" "$@"
