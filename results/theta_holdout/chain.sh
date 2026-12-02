#!/bin/bash
# chain.sh <a|b|c>: the units of one GPU, in order (each unit independent; a failure does not stop the chain).
# SPLIT: n/a, launcher only; the units' splits are in unit.sh
U=/mnt/home/nghosh/lora/results/theta_holdout/unit.sh
case $1 in
  a) bash $U m3 l1 own; bash $U k64 l1 own ;;
  b) bash $U m3 l1 th0.0001; bash $U k64 l1 th0.0001 ;;
  c) bash $U fx l1 l1,l1d4; bash $U m3 cand own; bash $U m3 cand polonrule ;;
esac
