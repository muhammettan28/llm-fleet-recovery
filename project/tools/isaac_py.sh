#!/bin/bash
L=$(ls -d ${ISAACSIM_PATH}/extscache/omni.usd.libs-* | head -1)
export PYTHONPATH="$L:$(cd "$(dirname "$0")/.." && pwd):$PYTHONPATH"
export LD_LIBRARY_PATH="$L/bin:$LD_LIBRARY_PATH"
unset CONDA_PREFIX CONDA_DEFAULT_ENV
exec ${ISAACSIM_PATH}/python.sh "$@"
