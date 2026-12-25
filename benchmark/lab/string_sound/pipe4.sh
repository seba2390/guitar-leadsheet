#!/bin/bash
# the second round: up to six notes at once, a larger network, two of each averaged
cd ~/leadsheet-bench/strings; export CUDA_VISIBLE_DEVICES= MOST=6 ST_SONGS=songs6.npz ST_OUT=st6 ST_MADE="synth6_*.npz" ST_PRE=st6/pre.pt NET_CH=48 NET_HID=256; P=../env/bin/python; mkdir -p st6
SYNTH_MANY=.22,.2,.18,.16,.12,.12 $P synth.py synth6_1.npz 9000 3 15 > logs/synth6.txt 2>&1
$P songs.py songs6.npz 14 > logs/songs6.txt 2>&1 || exit 1
ST_THREADS=8 PRE_STEPS=9000 $P st.py pre > logs/pre6.txt 2>&1 || exit 1
export ST_KINDS="pitch,all,all b" ST_STEPS=5000 ST_THREADS=4
for j in 0 1 2; do $P st.py $j 3 > logs/st6_$j.log 2>&1 & done; wait
$P st.py show > logs/st6_show.txt 2>&1
export TAG=n6; for n in pitch all "all b"; do $P full.py hear "$n"; done > logs/full6.txt 2>&1
$P average.py n6both n6all "n6all b"; $P full.py mix n6both n6pitch > logs/mix6.txt 2>&1; $P mixer.py n6both n6pitch > logs/mixer6.txt 2>&1; date > logs/pipe4_done
