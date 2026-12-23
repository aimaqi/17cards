#!/usr/bin/env bash
# Start from a verified P4 champion pair, keeping both the source and joint branch intact.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (( $# < 2 )) || [[ ! $1 =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo '用法  bash tools/p4_landlord.sh 试验名 start [--pilot-gens 128] | extend --hours 2 | resume | status | rollback | export 目录' >&2
    exit 2
fi
root="runs/p4-2/$1"
action=$2
shift 2
defaults=()
if [[ $action == start ]]; then
    defaults=(--source runs/p4/pilot01/stage05-xykaju4a --landlord-only --pilot-gens 128
              --offset 142000000 --hours 0 --decay-gens 3000 --seeds 4096)
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "${DDZ_PYTHON:-/root/.venvs/ddz/bin/python}" -u -m ddz.cli.champion "$root" "$action" "${defaults[@]}" "$@"
