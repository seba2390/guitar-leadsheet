#!/bin/bash
# after pipe2.sh: the fingering network taught to listen to the new sound network, five folds
cd ~/leadsheet-bench/strings; export CUDA_VISIBLE_DEVICES=; P=../env/bin/python
until [ -e logs/pipe2_done ]; do pgrep -f "^bash pipe2.sh" >/dev/null || exit 1; sleep 30; done
$P mixer.py all pitch > logs/mixer.txt 2>&1
for k in 0 1 2 3 4; do $P refit.py all 300 $k > logs/refit$k.log 2>&1 & done; wait
$P refit.py all show > logs/refit_show.txt 2>&1; date > logs/pipe3_done
