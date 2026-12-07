#!/bin/bash
# Reproduce results.jsonl (one JSON object per line).
cd "$(dirname "$0")"
: > results.jsonl
export HD_VEC=1
for cfg in "19,6,2,1 9 2" "5,5,3,3,2,1 9 2" "4,3,2,1 9 3" "19,6,2,1 9 3" "5,5,3,3,2,1 9 3"; do
  for m in full summaries none; do timeout 900 ./run.sh bench_modes.py $cfg $m >> results.jsonl || echo "{\"cfg\": \"$cfg\", \"mode\": \"$m\", \"error\": \"timeout/crash\"}" >> results.jsonl; done
  for v in f64 f32 tables:8; do timeout 900 ./run.sh bench_fast.py $cfg $v >> results.jsonl || echo "{\"cfg\": \"$cfg\", \"mode\": \"factored-$v\", \"error\": \"timeout/crash\"}" >> results.jsonl; done
done
