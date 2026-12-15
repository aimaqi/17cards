#!/usr/bin/env bash
# Short, matched-generation trials. A fresh directory protects the source weights.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
usage() {
    echo '用法  bash tools/p2_trial.sh [--dry-run] {baseline|decay|value|teacher|focus} [代数，默认 64]'
    echo '默认起点 runs/p1/start/ckpt_latest.pt。输出到 runs/p2-trials 下的新目录。'
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
preview=0
if [[ ${1:-} == --dry-run ]]; then preview=1; shift; fi
name=${1:-}
gens=${2-64}
if (( $# < 1 || $# > 2 )) || [[ ! $gens =~ ^[1-9][0-9]*$ ]] || (( gens < 2 )); then
    usage >&2
    exit 2
fi
python_bin=${DDZ_PYTHON:-/root/.venvs/ddz/bin/python}
start=${DDZ_START:-runs/p1/start/ckpt_latest.pt}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
decay=(--lr 0.0001 --lr-final 0.00004 --lr-decay-gens "$gens" --kl-stop 0.015)
value=("${decay[@]}" --mask-value --high-value-weight 1.75)
teacher=("${value[@]}" --teacher-coef 0.003 --teacher-rows 4096)
case "$name" in
    baseline) flags=() ;;
    decay) flags=("${decay[@]}") ;;
    value) flags=("${value[@]}") ;;
    teacher) flags=("${teacher[@]}") ;;
    focus) flags=("${teacher[@]}" --opening-weight 4 --partner-weight 2) ;;
    *) usage >&2; exit 2 ;;
esac
end=$("$python_bin" -c '
import sys,torch
ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=True, mmap=True)
if ckpt["schema"] not in ("ddz_ckpt_v1.3", "ddz_ckpt_v1.4"):
    raise SystemExit("For matched trials use a P0/P1 training checkpoint. Resume P2 via ddz.cli.train.")
print(ckpt["generation"]+int(sys.argv[2]))' "$start" "$gens")
cmd=("$python_bin" -u -m ddz.cli.train --arch large_v1 --rule classic_rob_v1
     --config configs/local_5080.yaml --device cuda --cuda-graphs --no-skip-forced
     --no-compile --deterministic --resume "$start" --max-gens "$end"
     --eval-interval 0 --archive-interval 0 --save-interval 500 "${flags[@]}")
if (( preview )); then
    printf '%q ' "${cmd[@]}" --run-dir "runs/p2-trials/$name-XXXXXX"
    printf '\n'
    exit 0
fi
mkdir -p runs/p2-trials
out=$(mktemp -d "runs/p2-trials/$name-XXXXXX")
echo "试验目录 $out"
"${cmd[@]}" --run-dir "$out"
if [[ -s $out/metrics.jsonl ]]; then
    "$python_bin" -m ddz.cli.trial_report "$out" --out "$out/summary.json"
fi
