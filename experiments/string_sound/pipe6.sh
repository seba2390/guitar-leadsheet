#!/bin/bash
# the third round, after separate.py: four other guitars made of every song
cd ~/leadsheet-bench/strings; export CUDA_VISIBLE_DEVICES=; P=../env/bin/python; mkdir -p st7
while pgrep -f "python separate.py [0-9]" > /dev/null; do sleep 10; done; $P separate.py show > logs/own_show.txt 2>&1
for v in 1 2 3 4; do [ -f vary6_$v.npz ] || VARY=$v CAP=5 MOST=6 $P songs.py vary6_$v.npz 12 > logs/vary6_$v.txt 2>&1 || exit 1; done
for j in 0 1; do $P round3.py $j 2 > logs/st7_$j.log 2>&1 & done; wait; $P round3.py show > logs/st7_show.txt 2>&1; date > logs/pipe6_done
