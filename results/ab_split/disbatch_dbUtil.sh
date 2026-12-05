#!/bin/bash

export DISBATCH_KVSSTCP_HOST=10.250.149.141:43577

if [[ $1 == '--mon' ]]
then
    exec /mnt/sw/nix/store/a8ppasiv1n969bz16j9109jm05a13ncy-python-3.11.11-view/bin/python3 -m disbatch.dbMon /mnt/home/nghosh/lora/results/ab_split/disbatch
elif [[ $1 == '--engine' ]]
then
    exec /mnt/sw/nix/store/a8ppasiv1n969bz16j9109jm05a13ncy-python-3.11.11-view/bin/python3 -m disbatch "$@"
else
    exec /mnt/sw/nix/store/a8ppasiv1n969bz16j9109jm05a13ncy-python-3.11.11-view/bin/python3 -m disbatch --context /mnt/home/nghosh/lora/results/ab_split/disbatch_dbUtil.sh "$@" < /dev/null 1> /mnt/home/nghosh/lora/results/ab_split/disbatch_${BASHPID-$$}_context_launch.log
fi
