#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
out="data/benchmarks/sharding_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
echo "A4000 results: $out"
remote=cs336-run/assignment2-systems
rsync -az --exclude=__pycache__ cs336_systems/ "a6000:$remote/cs336_systems/"
rsync -az --exclude=__pycache__ cs336-basics/cs336_basics/ "a6000:$remote/cs336-basics/cs336_basics/"
for mode in standard sharded; do
    echo "===== $mode ====="
    ssh a6000 bash -s -- "$mode" <<'REMOTE' | tee "$out/$mode.jsonl"
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate phase5a-gpu
cd ~/cs336-run/assignment2-systems
export PYTHONPATH="$PWD/cs336-basics:$PWD:$PYTHONPATH"
export NCCL_IB_DISABLE=1
extra=()
if [[ "$1" == sharded ]]; then extra=(--sharded); fi
python -u -m cs336_systems.ddp_benchmark --strategy overlap --model xl \
    --world-size 2 --dtype bf16 --global-batch-size 4 --context-length 512 \
    --warmup 5 --steps 10 "${extra[@]}"
REMOTE
done
echo "Saved both runs in $out"
