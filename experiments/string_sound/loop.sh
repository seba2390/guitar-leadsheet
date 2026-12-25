#!/bin/bash
# loop.sh I N: stems.py again and again until all 106 songs are done, as they arrive (at most 3 hours)
cd ~/leadsheet-bench/strings; export PATH=$PWD/bin:$PATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4
for k in $(seq 60); do ../env/bin/python stems.py $1 $2 2>&1 | grep -v Warn; [ "$(ls stems/*.flac 2>/dev/null | wc -l)" -ge 106 ] && break; sleep 60; done
