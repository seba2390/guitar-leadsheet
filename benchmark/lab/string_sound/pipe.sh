#!/bin/bash
# pipe.sh: when every song is separated: cut the notes, train five folds of each network, score them
cd ~/leadsheet-bench/strings; export CUDA_VISIBLE_DEVICES=; P=../env/bin/python
while pgrep -f "bash loop.sh" >/dev/null || pgrep -f "many.py [0-9]" >/dev/null; do sleep 30; done
$P many.py show > logs/many_show.txt 2>&1
$P songs.py songs.npz 12 > logs/songs.txt 2>&1 || exit 1
for j in 0 1 2 3 4 5 6; do $P st.py $j 7 > logs/st$j.log 2>&1 & done; wait
$P st.py show > logs/st_show.txt 2>&1; date > logs/pipe_done
