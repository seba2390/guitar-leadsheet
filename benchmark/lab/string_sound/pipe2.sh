#!/bin/bash
# after pipe.sh: every note of the songs, heard, and mixed with the fingering network
cd ~/leadsheet-bench/strings; export CUDA_VISIBLE_DEVICES=; P=../env/bin/python
until [ -e logs/pipe_done ]; do pgrep -f "^bash pipe.sh" >/dev/null || exit 1; sleep 30; done
$P full.py cut; for n in pitch songs both all gset; do $P full.py hear $n; $P full.py mix $n; done > logs/mix.txt 2>&1; date > logs/pipe2_done
