#!/usr/bin/env bash
# Direct-clue control experiment (docs/arr2027/DIRECT_CONTROL_PLAN.md), end to end.
# Every step resumes from its JSONL output, so the script can be re-run after an interruption.
#   ./run_direct_control.sh            (from the repo root, in the crosswords conda env)
#   ./run_direct_control.sh solve      (Phase C only: resume the solver runs)
set -euo pipefail
export PYTHONPATH=src
LOG=data/direct_control/logs; mkdir -p "$LOG" data/direct_clues
GEN=data/direct_clues/direct_sample3000_cb-glm-5.3.jsonl
VERIFIERS="cb-muse-spark cb-deepseek-v4.1-flash-noreason"

if [ "${1:-all}" = all ]; then
echo "== Phase A: generate direct clues (GLM-5.3)"
python -u -m crosswords.gen_direct_clues --model_id cb-glm-5.3 --concurrency 32 --rate_limit 600 > "$LOG/gen.log" 2>&1

verify() {
  for v in $VERIFIERS; do
    python -u -m crosswords.verify_direct_clues --model_id "$v" --input "$GEN" --concurrency 32 --rate_limit 600 \
      > "$LOG/verify_$v.$1.log" 2>&1 &
  done
  wait
}
echo "== Phase B: verify, regenerate rejects once, re-verify"
verify round1
python -m crosswords.build_direct_dataset --feedback_out data/direct_clues/feedback_round1.jsonl | tee "$LOG/build_round1.log"
python -u -m crosswords.gen_direct_clues --model_id cb-glm-5.3 --feedback_file data/direct_clues/feedback_round1.jsonl \
  --concurrency 32 --rate_limit 600 > "$LOG/gen_round2.log" 2>&1
verify round2
python -m crosswords.build_direct_dataset | tee "$LOG/build_final.log"

fi

# Phase C. Keep the aggregate load near 7 x 32 in-flight requests: doubling it (extra helper processes)
# got the gateway to answer every call with HTTP 403. solve_cb retries gateway errors with backoff and
# stops after 100 consecutive errors; this loop then waits and resumes (up to 4 rounds per model).
echo "== Phase C: solve LEN,P1-P3,R1-R3 on original, direct, themshort; 7 models in parallel"
solve() {  # model max_tokens concurrency
  for round in 1 2 3 4; do
    python -u -m crosswords.solve_cb --model_id "$1" --sets original,direct,themshort \
      --conditions LEN,P1,P2,P3,R1,R2,R3 --concurrency "$3" --rate_limit 600 --max_tokens "$2" \
      >> "$LOG/solve_$1.log" 2>&1
    tail -1 "$LOG/solve_$1.log" | grep -q ABORTED || break
    echo "$1: aborted (round $round), waiting 15 min" >> "$LOG/solve_$1.log"; sleep 900
  done
}
solve cb-deepseek-v4.1-flash-noreason 8192 24 &
solve cb-glm-5.3 8192 48 &
solve cb-muse-spark 8192 48 &
solve cb-nemotron-3-ultra 8192 32 &
solve cb-granite-5.0-230b 8192 32 &
solve cb-ergo 8192 24 &
solve cb-inkling-2-small 12000 32 &
wait
echo "== done"
