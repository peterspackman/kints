#!/bin/sh
# Per-instantiation nvcc times from a clean build configured with
# -DKINT_TU_BUDGET=0, as kint_cost entries for cmake/KintCompileCosts.cmake.
# usage: tools/compile_costs.sh <build dir> [fixed per-TU seconds, default 11.5]
b=$1
base=${2:-11.5}
awk '{t[$4] = ($2 - $1) / 1000} END {for (o in t) printf "%.1f %s\n", t[o], o}' "$b/.ninja_log" |
  grep "kint.dir/gen/" |
  while read -r t o; do
    f=$(echo "$o" | sed 's|src/CMakeFiles/kint.dir/||; s|\.o$||')
    a=$(grep -o "INSTANTIATE_[A-Z0-9_]*(.*)" "$b/src/$f" | sed 's/INSTANTIATE_//')
    echo "$t $a"
  done | awk -v base="$base" '{t=$1; $1=""; a=$0; gsub(/[(), ]+/,"_",a); sub(/^_/,"",a);
    sub(/_$/,"",a); c=int((t-base)*10+0.5); if(c<5)c=5; print "set(KINT_COST_" a " " c ")"}' |
  sort -u
