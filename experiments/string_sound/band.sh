#!/bin/bash
# band.sh SONGS: backings of 24 train songs, then the practice songs, one thread each, as many at once as memory allows
cd ~/leadsheet-bench/strings; export CUDA_VISIBLE_DEVICES= PATH=$PWD/bin:$PATH THREADS=1; P="nice ../env/bin/python"; N=${JOBS:-8}
for i in $(seq 0 $((N-1))); do $P band.py back $i 40 > logs/back$i.txt 2>&1 & done
while [ $(ls band/back/*.flac 2>/dev/null | wc -l) -lt 24 ] && [ -n "$(jobs -r)" ]; do sleep 5; done; kill $(jobs -p) 2>/dev/null; wait
each=$(( ($1+N-1)/N )); for i in $(seq 0 $((N-1))); do $P band.py make $((i*each)) $(((i+1)*each)) > logs/make$i.txt 2>&1 & done; wait; ../env/bin/python band.py pack band.npz > logs/band_pack.txt 2>&1; date > logs/band_done
