#!/bin/bash
# Run python with the repo venv (override with HD_VENV), the library source
# on PYTHONPATH (override with HD_SRC, e.g. a worktree's harmonic_distance/
# directory), and the pip-bundled CUDA libraries on the loader path -- without LD_LIBRARY_PATH TensorFlow silently falls back
# to CPU in that venv.
V=${HD_VENV:-/home/andrewcsmith/workspaces/tf-harmonic-distance/.venv}
export LD_LIBRARY_PATH=$(ls -d $V/lib/python3.12/site-packages/nvidia/*/lib | tr '\n' ':')
export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONPATH=${HD_SRC:-/home/andrewcsmith/workspaces/tf-harmonic-distance/harmonic_distance}:$PYTHONPATH
[ -n "$HD_NO_CD" ] || cd "$(dirname "$0")"
exec $V/bin/python "$@" 2> >(grep -v "^WARNING: All log\|^[IWE]0000\|^$" >&2)
