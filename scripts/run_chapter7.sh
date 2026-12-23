#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" != "--profile-only" ]]; then
    for round in 1 2 3 4 5; do
        echo "FSDP test $round/5"
        CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_fsdp.py -q
    done
fi

out="data/benchmarks/fsdp_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
remote=cs336-run/assignment2-systems
rsync -az --exclude=__pycache__ cs336_systems/ "a6000:$remote/cs336_systems/"
rsync -az --exclude=__pycache__ cs336-basics/cs336_basics/ "a6000:$remote/cs336-basics/cs336_basics/"
ssh a6000 bash -s -- "$out" <<'REMOTE' | tee "$out/run.log"
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate phase5a-gpu
cd ~/cs336-run/assignment2-systems
export PYTHONPATH="$PWD/cs336-basics:$PWD:$PYTHONPATH"
export NCCL_IB_DISABLE=1
export PATH="/usr/local/cuda-12.5/bin:$PATH"
nsys --version
mkdir -p "$1"
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o "$1/forward" \
    python -m torch.distributed.run --standalone --nproc-per-node=2 \
    -m cs336_systems.profile_fsdp "$1"
REMOTE
rsync -az "a6000:$remote/$out/" "$out/"
echo "A4000: $out"
for file in "$out"/rank*.csv; do
    head -n 10 "$file"
done
