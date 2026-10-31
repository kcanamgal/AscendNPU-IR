#!/bin/bash
# 复现 EnableStrideAlign mirror 拆分缺陷。用法: ./run.sh <path-to-bishengir-opt>
set -eu
OPT="${1:?usage: run.sh <path-to-bishengir-opt>}"
D="$(cd "$(dirname "$0")" && pwd)"
for f in repro repro2 repro3 ctlA; do
  echo "########## $f ##########"
  "$OPT" -hivm-enable-stride-align "$D/$f.mlir"
done
echo "########## inject 前的 IR (repro) ##########"
"$OPT" -hivm-enable-stride-align -debug-only=hivm-enable-stride-align "$D/repro.mlir" 2>&1 >/dev/null \
  | sed -n '/IR after propagating align marks/,/EnableAlignAllocation begin/p'
echo "########## 传播失败判定 (repro) ##########"
"$OPT" -hivm-enable-stride-align -debug-only=hivm-align-buffer-util "$D/repro.mlir" 2>&1 >/dev/null \
  | grep "propagate unrealized conversion cast down" || true
