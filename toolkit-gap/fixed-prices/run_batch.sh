#!/bin/bash
# Run run_dolark.py for every line of a job list, at most $JOBS at a time, one thread each.
# Each line: ROUTE TASK CELL POINTS [POP_POINTS [START]]. Results and logs go to results/ROUTE/.
#   PYTHON=<python of the environment> JOBS=10 ./run_batch.sh joblist
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
: "${PYTHON:?set PYTHON to the python of the environment}"
: "${INPUTS:?set INPUTS to the folder holding fixed_prices.json and the model files}"
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
run_one() {
    route=$1 task=$2 cell=$3 points=$4 pop=${5:-} start=${6:-time_iteration}
    tag="$cell-$points-$task"; [ -n "$pop" ] && [ "$pop" != "-" ] && tag="$tag-pop$pop"; [ "$start" != time_iteration ] && tag="$tag-start$start"
    mkdir -p "$HERE/results/$route/logs"
    extra=(); [ -n "$pop" ] && [ "$pop" != "-" ] && extra=(--pop-points "$pop")
    timeout 3600 "$PYTHON" -I "$HERE/run_dolark.py" --route "$route" --task "$task" --cell "$cell" --points "$points" \
        --start "$start" "${extra[@]}" --inputs "$INPUTS" --out "$HERE/results/$route/$tag.json" \
        > "$HERE/results/$route/logs/$tag.log" 2>&1
    echo "$(date '+%H:%M:%S') exit $? $route $tag"
}
export -f run_one; export HERE PYTHON INPUTS
grep -v '^#' "$1" | xargs -P "${JOBS:-10}" -L 1 bash -c 'run_one "$@"' _
