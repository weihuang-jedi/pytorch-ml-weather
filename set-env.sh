#!/bin/bash

EAGLEhome=/scratch5/purged/Wei.Huang/src/EAGLE

source ${EAGLEhome}/conda/etc/profile.d/conda.sh

eval "$(mamba shell hook --shell bash)"

mamba activate anemoi

##salloc --nodes=1 --exclusive --time=03:30:00 --account=epic --partition=u1-h100 --qos=gpuwf --x11
#salloc --nodes=1 --exclusive --time=03:30:00 --account=epic --partition=u1-mi300x --qos=gpuwf --x11

exit 0

