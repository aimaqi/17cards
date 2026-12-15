#!/usr/bin/env bash
# Run a time-limited P1 training trial from a frozen checkpoint in a new directory.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

usage() {
    echo '用法  bash tools/p1_trial.sh [--dry-run] {full|gru|skip|graph|graph-skip|long} [分钟数，默认 10]'
    echo '起点  runs/p1/start/ckpt_latest.pt，可用 DDZ_START 指定其他兼容存档'
    echo '输出  runs/p1-trials/ 下的新目录。只训练和统计，不进行外部对战。'
}
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
preview=0
if [[ ${1:-} == --dry-run ]]; then preview=1; shift; fi
mode=${1:-}
minutes=${2-10}
if (( $# < 1 || $# > 2 )) || [[ ! $minutes =~ ^[1-9][0-9]*$ ]]; then
    usage >&2
    exit 2
fi
python_bin=${DDZ_PYTHON:-/root/.venvs/ddz/bin/python}
start=${DDZ_START:-runs/p1/start/ckpt_latest.pt}
flags=(--no-cuda-graphs --no-incremental-gru --no-skip-forced)
case "$mode" in
    full) ;;
    gru) flags=(--no-cuda-graphs --incremental-gru --no-skip-forced) ;;
    skip) flags=(--no-cuda-graphs --no-incremental-gru --skip-forced) ;;
    graph) flags=(--cuda-graphs --no-skip-forced) ;;
    graph-skip) flags=(--cuda-graphs --skip-forced) ;;
    long)
        flags=(--cuda-graphs --no-skip-forced --long-league)
        for g in 020000 032000 040000 044000; do
            flags+=(--milestone "runs/classic_large_v1/policy_gen$g.pt")
        done
        flags+=(--challenger runs/classic_large_v1/champion.pt)
        ;;
    *) usage >&2; exit 2 ;;
esac
if [[ ! -f $start || ! -r $start ]]; then echo "无法读取起点 $start" >&2; exit 1; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
hours=$("$python_bin" -c 'import sys; print(int(sys.argv[1])/60)' "$minutes")
cmd=("$python_bin" -u -m ddz.cli.train --arch large_v1 --rule classic_rob_v1
     --config configs/local_5080.yaml --device cuda --no-compile --resume "$start"
     --max-hours "$hours" --eval-interval 0 --archive-interval 0 --save-interval 2000
     "${flags[@]}")
if (( preview )); then
    printf '%q ' "${cmd[@]}" --run-dir "runs/p1-trials/$mode-XXXXXX"
    printf '\n'
    exit 0
fi
"$python_bin" -c 'import torch; torch.cuda.get_device_properties(0)'
mkdir -p runs/p1-trials
out=$(mktemp -d "runs/p1-trials/$mode-XXXXXX")
echo "本次训练目录 $out"
"${cmd[@]}" --run-dir "$out"
if [[ -s $out/metrics.jsonl ]]; then
    "$python_bin" -m ddz.cli.trial_report "$out" --out "$out/summary.json"
fi
