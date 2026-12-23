#!/bin/bash
# Run the benchmark on a DGX Spark from the Mac: benchmark/spark.sh <host> [arguments of benchmark.run]
# Sends this checkout, the tabs and the links. The Spark gets the recordings itself, its line being a
# hundred times faster than the Mac's; those YouTube refuses it are sent from here. The results come back.
set -euo pipefail
cd "$(dirname "$0")/.."
host=$1; shift
to=leadsheet-bench/now
data=benchmark/data
on() {
  ssh "$host" "cd $to && export PATH=\$HOME/leadsheet-bench/env2/bin:\$HOME/leadsheet-bench/env/bin:\$PATH OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMBA_CPU_NAME=generic HF_HOME=\$HOME/leadsheet-bench/hfcache \
    LEADSHEET_GUITARNET=\$HOME/leadsheet-bench/models/guitar-gaps-paper-version-12200_iterations.pth; $*"
}
ssh "$host" "mkdir -p $to/$data"
rsync -az --delete --exclude __pycache__ --exclude /$data --exclude /bench/data --exclude /bench/runs leadsheet benchmark bench "$host:$to/"
rsync -az --include '*.gp' --include '*.gpx' --include '*.json' --include youtube.csv --exclude '*' $data/ "$host:$to/$data/"
on python -W ignore -m benchmark fetch 2>/dev/null || true
there=$(ssh "$host" "cd $to/$data && ls")
for f in $data/*.m4a $data/*.webm $data/*.opus; do
  name=$(basename "$f"); id=${name%.*}
  if [ -f "$f" ] && ! grep -qE "^$id\.(m4a|webm|opus)$" <<<"$there"; then echo "$f"; fi
done > $data/to-send.txt
rsync -a --files-from=$data/to-send.txt . "$host:$to/"
rm $data/to-send.txt
on python -W ignore -m benchmark.run "$@"
mkdir -p $data/results
rsync -az "$host:$to/$data/results/" $data/results/
