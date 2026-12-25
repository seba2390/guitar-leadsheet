#!/bin/bash
# the end of pipe4.sh: the second round's networks on whole songs, and all of both rounds averaged
cd ~/leadsheet-bench/strings; export CUDA_VISIBLE_DEVICES= MOST=6 ST_OUT=st6 NET_CH=48 NET_HID=256 TAG=n6; P=../env/bin/python
for n in pitch all "all b"; do $P full.py hear "$n" || exit 1; done > logs/full6.txt 2>&1
$P average.py n6both n6all "n6all b"; $P average.py every n6all "n6all b" all
$P full.py mix n6both n6pitch > logs/mix6.txt 2>&1
for n in n6both every; do $P mixer.py $n n6pitch > logs/mixer_$n.txt 2>&1; $P final.py ${n}_all "${n}_+_sound" > logs/final_$n.txt 2>&1; $P blend.py ${n}_all > logs/blend_$n.txt 2>&1; done; date > logs/pipe5_done
