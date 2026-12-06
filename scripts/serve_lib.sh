# Helpers for the slurm scripts (sourced). Expect: PORTS, SERVE_YAML, .venv/bin/python, logs/.

# own_port P: the process listening on 127.0.0.1:P belongs to THIS Slurm job. Without this check a job
# whose server could not bind would pass the health check against another job's server on the node.
own_port() {
  local p="$1" pid
  [ -z "${SLURM_JOB_ID:-}" ] && return 0
  command -v ss >/dev/null || { echo "WARNING: ss not found; cannot verify that :$p is this job's server" >&2; return 0; }
  pid=$(ss -ltnpH "sport = :$p" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
  [ -n "$pid" ] || { echo "!!! nothing of ours listens on :$p" >&2; return 1; }
  if ! tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "SLURM_JOB_ID=$SLURM_JOB_ID"; then
    echo "!!! :$p is served by pid $pid, which is NOT part of job $SLURM_JOB_ID (another job on this node)" >&2
    return 1
  fi
}

# wait_healthy: block until every replica answers /health (20 min max each) and is this job's own server
wait_healthy() {
  local p i
  for p in $PORTS; do
    for i in $(seq 1 120); do
      curl -sf "http://127.0.0.1:$p/health" >/dev/null && break
      if [ "$i" = 120 ]; then echo "replica :$p never became healthy"; tail -30 logs/vllm_*"$p".log 2>/dev/null; return 1; fi
      sleep 10
    done
    own_port "$p" || return 1
    echo "replica :$p healthy (own server)"
  done
}

# restart_servers: stop this job's vLLM replicas (matched by port) and launch them again
restart_servers() {
  local p i
  for p in $PORTS; do
    pkill -u "$(id -u)" -f -- "vllm serve .*--port $p( |\$)" || true
  done
  for i in $(seq 1 90); do  # wait until the servers are gone and the GPUs are released
    local busy=0
    for p in $PORTS; do
      pgrep -u "$(id -u)" -f -- "vllm serve .*--port $p( |\$)" >/dev/null && busy=1
      curl -s -o /dev/null "http://127.0.0.1:$p/health" && busy=1
    done
    if command -v nvidia-smi >/dev/null && [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; then
      busy=1  # the EngineCore child can outlive the API server for a few seconds
    fi
    [ "$busy" = 0 ] && break
    sleep 2
  done
  .venv/bin/python scripts/serve_replicas.py "$SERVE_YAML" --launch
  wait_healthy
}

# reset_prefix_cache MODE: make the next run start with an empty prefix cache so it cannot reuse
# prefixes (system prompt, task, first screenshot) cached by the previous run.
#   MODE=reset    POST /reset_prefix_cache on every replica (needs VLLM_SERVER_DEV_MODE=1 at server
#                 start); if any replica refuses, fall back to a restart
#   MODE=restart  always restart the servers (slow but certain)
#   MODE=none     keep the cache (only for debugging; cost numbers are then order-dependent)
# Prints one of: reset | restart | none
reset_prefix_cache() {
  local mode="${1:-reset}" p ok=1
  case "$mode" in
    none) echo none; return 0 ;;
    restart) restart_servers >&2 && echo restart; return ;;
    reset)
      for p in $PORTS; do
        curl -sf -X POST "http://127.0.0.1:$p/reset_prefix_cache" >/dev/null || { ok=0; echo "reset_prefix_cache refused on :$p" >&2; }
      done
      if [ "$ok" = 1 ]; then echo reset; else restart_servers >&2 && echo restart; fi
      return ;;
    *) echo "unknown DIAG_CACHE_RESET=$mode (reset|restart|none)" >&2; return 2 ;;
  esac
}
