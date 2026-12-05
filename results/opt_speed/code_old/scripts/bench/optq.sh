#!/bin/bash
# Submit an optimizer-only timing request (scripts/bench/optim_step_fast.py args) to the warm worker of an env,
# requesting the worker's allocation first if none is alive. Blocks until the result is in.
#   scripts/bench/optq.sh bw-torch28 <request-id> [mu-worker run options ...] -- --steps 30 --arm "name=cell:flags" ...
set -euo pipefail
env=$1; rid=$2; shift 2
tag=${env//-/}
root=$(cd "$(dirname "$0")/../.." && pwd)
exec mu-worker run --dir "$root/.optworker_$tag" --id "$rid" --ensure-alloc "$root/scripts/bench/workers/worker_$tag.alloc" \
  --alloc-root "$root" --wait "$@"
