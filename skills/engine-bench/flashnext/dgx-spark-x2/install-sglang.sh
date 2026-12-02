#!/bin/bash
# usage: install-sglang.sh [version]   (weekly.sh runs it on both nodes before the matrix)
# Installs SGLang <version> (default: the latest PyPI release) into $FN_DIR/venvs/sglang-<version> (FN_DIR default
# ~/bench-pair-fn) unless a working install is already there, points venvs/sglang at it and prints the version.
# MAX_JOBS keeps any source build from flooding the box.
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin
W=${FN_DIR:-$HOME/bench-pair-fn}; mkdir -p $W/venvs $W/logs
ver=${1:-$(curl -sSf -m 30 https://pypi.org/pypi/sglang/json | python3 -c 'import json,sys; print(json.load(sys.stdin)["info"]["version"])')} || exit 1
d=$W/venvs/sglang-$ver; check="import sglang, sgl_kernel, torch"  # no GPU check: outside a gpu-lock lease the GPU is invisible
if ! { [ -x $d/bin/python ] && $d/bin/python -c "$check" > /dev/null 2>&1; }; then
  rm -rf $d
  uv venv -q -p /usr/bin/python3.12 $d && MAX_JOBS=4 uv pip install --python $d/bin/python "sglang[all]==$ver" --torch-backend=auto > $W/logs/install-sglang-$ver.log 2>&1 || exit 1
fi
$d/bin/python -c "$check" || exit 1
ln -sfn $d $W/venvs/sglang
echo $ver
