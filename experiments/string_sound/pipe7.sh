#!/bin/bash
# the passage layer: what keeps it from learning the songs by heart?
cd ~/leadsheet-bench/strings; export CUDA_VISIBLE_DEVICES= SEEDS=1 JOBS=5 THREADS=1; P=../env/bin/python
go(){ echo "== $*"; env "$@" $P passage.py every n6pitch both; }
go STEPS=60 WIDE=32 
go STEPS=200 WIDE=32 SHIFT=6 HOLD=.05 DROP=.3
go STEPS=200 WIDE=32 SHIFT=6 HOLD=.3 DROP=.3
go STEPS=200 WIDE=72 SHIFT=6 HOLD=.1 DROP=.3
go STEPS=500 WIDE=32 SHIFT=6 HOLD=.1 DROP=.3 TAG=_long
date > logs/pipe7_done
