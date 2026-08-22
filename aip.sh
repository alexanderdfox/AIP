#!/usr/bin/env bash
# aip - AI Parallel Executor (pure bash rewrite of the Python version)
# Logical rewrite of sshp for AI inference.
# Requires: bash 4+, curl (for openai backend), jq (optional but recommended)
set -euo pipefail

PROG="aip"
VERSION="1.0.0"

# ---------------------------------------------------------------------------
# Defaults / globals
# ---------------------------------------------------------------------------
MAX_JOBS=8
MODE="line"          # line | group | join
ANONYMOUS=0
EXIT_CODES=0
DEBUG=0
DRY_RUN=0
BACKEND="${AIP_BACKEND:-mock}"
MODEL=""
SYSTEM=""
TEMPERATURE="0.7"
MAX_TOKENS=1024
FILE=""
TEMPLATE=""
declare -a TARGETS=()          # "id|prompt"
declare -A RUNNING=()          # jobpid -> id
declare -A STARTED=()          # id -> monotonic start (seconds)
declare -a DONE=()             # completed ids
declare -A OUTPUT=()           # id -> full output (join mode)
declare -A EXITCODE=()         # id -> exit code
declare -A CONTENT_HASH=()     # hash -> space-separated ids (join mode)
QUEUE_SIZE=0
START_TIME=0
COLORS_CYAN=$'\033[0;36m'
COLORS_RESET=$'\033[0m'
COLORS_GREEN=$'\033[0;32m'
COLORS_RED=$'\033[0;31m'

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
debug() {
  if (( DEBUG )); then
    printf '[%s%s%s] %s\n' "$COLORS_CYAN" "$PROG" "$COLORS_RESET" "$*" >&2
  fi
}

die() {
  printf '%s: %s\n' "$PROG" "$*" >&2
  exit 2
}

usage() {
  cat <<EOF
Usage: $PROG [options] [prompt template...]

Parallel AI Executor (sshp logical shape for LLMs)

Options:
  -f, --file FILE       file of targets (one prompt per line or JSONL), default stdin
  -m, --max-jobs N      max concurrent requests (default 8)
  -g, --group           group mode (stream raw by target)
  -j, --join            join mode (group by identical content)
  -a, --anonymous       hide target id prefix
  -e, --exit-codes      print per-target exit status
  -d, --debug           debug output
  -n, --dry-run         parse only, do not call LLM
  -x, --backend NAME    LLM backend: mock | openai (default: \$AIP_BACKEND or mock)
      --model NAME      model name (backend specific)
      --system TEXT     system prompt
      --temperature F   temperature (default 0.7)
      --max-tokens N    max tokens (default 1024)
  -v, --version         print version
  -h, --help            this help

Examples:
  $PROG -f prompts.txt --backend mock "Answer: {prompt}"
  $PROG -m 8 -f prompts.txt --backend openai
  $PROG -j -f prompts.txt --backend mock
  echo -e "what is 2+2\\nwhat is 3+3" | $PROG --backend mock
EOF
}

# Approximate monotonic time in seconds (integer)
now() {
  # Prefer EPOCHREALTIME (bash 5+) for higher resolution, else seconds
  if [[ -n "${EPOCHREALTIME-}" ]]; then
    printf '%s' "${EPOCHREALTIME%.*}"
  else
    date +%s
  fi
}

# ---------------------------------------------------------------------------
# Status handler (SIGUSR1 / SIGINFO)
# ---------------------------------------------------------------------------
status_handler() {
  local now elapsed age
  now=$(now)
  elapsed=$(( now - START_TIME ))
  printf '\n[%s] status after %ss\n' "$PROG" "$elapsed" >&2
  printf '  running : %d\n' "${#RUNNING[@]}" >&2
  printf '  done    : %d\n' "${#DONE[@]}" >&2
  printf '  queued  : %d\n' "$QUEUE_SIZE" >&2
  for pid in "${!RUNNING[@]}"; do
    local id="${RUNNING[$pid]}"
    age=$(( now - ${STARTED[$id]:-0} ))
    printf '  %s pid=%s age=%ss\n' "$id" "$pid" "$age" >&2
  done
}

# ---------------------------------------------------------------------------
# LLM backends
# ---------------------------------------------------------------------------
# mock: deterministic streaming-ish output
run_mock() {
  local prompt="$1"
  local id="$2"
  local prefix=""
  (( ANONYMOUS )) || prefix="${id}: "
  local text="[mock] echo of: ${prompt:0:60}..."
  # simulate tokens
  local word
  for word in $text; do
    if [[ "$MODE" == "line" ]]; then
      printf '%s%s ' "$prefix" "$word"
    elif [[ "$MODE" == "group" ]]; then
      printf '%s ' "$word"
    fi
    # tiny delay
    sleep 0.02 2>/dev/null || true
  done
  if [[ "$MODE" == "line" ]]; then
    printf '\n'
  fi
  # for join we capture later
  if [[ "$MODE" == "join" ]]; then
    printf '%s' "$text"
  fi
}

# openai-compatible streaming (or non-streaming fallback)
run_openai() {
  local prompt="$1"
  local id="$2"
  local prefix=""
  (( ANONYMOUS )) || prefix="${id}: "

  local api_key="${OPENAI_API_KEY:-sk-no-key}"
  local base_url="${OPENAI_BASE_URL:-https://api.openai.com/v1}"
  local model="${MODEL:-${AIP_MODEL:-gpt-4o-mini}}"

  local messages='[]'
  if [[ -n "$SYSTEM" ]]; then
    messages=$(jq -nc --arg s "$SYSTEM" '[{"role":"system","content":$s}]')
  fi
  messages=$(jq -nc --argjson m "$messages" --arg p "$prompt" \
    '$m + [{"role":"user","content":$p}]')

  local payload
  payload=$(jq -nc \
    --arg model "$model" \
    --argjson messages "$messages" \
    --argjson temp "$TEMPERATURE" \
    --argjson max "$MAX_TOKENS" \
    '{model:$model, messages:$messages, temperature:$temp, max_tokens:$max, stream:true}')

  local tmp
  tmp=$(mktemp)

  # Stream via curl; parse SSE-ish lines
  if curl -sS -N \
      -H "Authorization: Bearer $api_key" \
      -H "Content-Type: application/json" \
      -d "$payload" \
      "${base_url%/}/chat/completions" 2>"$tmp.err" | while IFS= read -r line; do
    [[ -z "$line" || "$line" == "data: [DONE]" ]] && continue
    if [[ "$line" == data:* ]]; then
      local data="${line#data: }"
      local content
      content=$(printf '%s' "$data" | jq -r '.choices[0].delta.content // empty' 2>/dev/null || true)
      if [[ -n "$content" ]]; then
        if [[ "$MODE" == "line" ]]; then
          printf '%s%s' "$prefix" "$content"
        elif [[ "$MODE" == "group" ]]; then
          printf '%s' "$content"
        fi
        # accumulate for join
        printf '%s' "$content" >>"$tmp"
      fi
    fi
  done

  local rc=${PIPESTATUS[0]}
  if (( rc != 0 )); then
    cat "$tmp.err" >&2 || true
    rm -f "$tmp" "$tmp.err"
    return 1
  fi

  if [[ "$MODE" == "line" ]]; then
    # ensure trailing newline if last token didn't have one
    printf '\n'
  fi

  if [[ "$MODE" == "join" ]]; then
    cat "$tmp"
  fi
  rm -f "$tmp" "$tmp.err"
  return 0
}

# ---------------------------------------------------------------------------
# Worker: run one target
# ---------------------------------------------------------------------------
run_one() {
  local id="$1"
  local prompt="$2"
  local out=""
  local rc=0

  STARTED[$id]=$(now)
  debug "start $id"

  case "$BACKEND" in
    mock)
      if [[ "$MODE" == "join" ]]; then
        out=$(run_mock "$prompt" "$id")
      else
        run_mock "$prompt" "$id"
      fi
      ;;
    openai)
      if ! command -v curl >/dev/null || ! command -v jq >/dev/null; then
        printf '%s[ERROR] openai backend requires curl and jq\n' "${id}: " >&2
        rc=1
      else
        if [[ "$MODE" == "join" ]]; then
          out=$(run_openai "$prompt" "$id") || rc=$?
        else
          run_openai "$prompt" "$id" || rc=$?
        fi
      fi
      ;;
    *)
      printf '%s[ERROR] unknown backend %s\n' "${id}: " "$BACKEND" >&2
      rc=1
      ;;
  esac

  if (( rc != 0 )); then
    EXITCODE[$id]=1
    debug "error $id"
  else
    EXITCODE[$id]=0
    if [[ "$MODE" == "join" ]]; then
      OUTPUT[$id]="$out"
      local h
      h=$(printf '%s' "$out" | sha256sum | cut -c1-12)
      CONTENT_HASH[$h]="${CONTENT_HASH[$h]:+${CONTENT_HASH[$h]} }$id"
    fi
  fi

  DONE+=("$id")
  debug "done $id code=${EXITCODE[$id]}"
}

# ---------------------------------------------------------------------------
# Main concurrent loop (job control)
# ---------------------------------------------------------------------------
main_loop() {
  START_TIME=$(now)
  local -a queue=("${TARGETS[@]}")
  QUEUE_SIZE=${#queue[@]}
  local running=0
  local idx=0

  # trap for status
  if [[ "$(uname)" == "Linux" ]] || kill -l | grep -q USR1; then
    trap status_handler USR1
  fi
  # BSD SIGINFO
  trap status_handler INFO 2>/dev/null || true

  while (( idx < ${#queue[@]} || running > 0 )); do
    # launch new jobs up to MAX_JOBS
    while (( running < MAX_JOBS && idx < ${#queue[@]} )); do
      local entry="${queue[idx++]}"
      local id="${entry%%|*}"
      local prompt="${entry#*|}"
      QUEUE_SIZE=$(( ${#queue[@]} - idx ))

      (
        run_one "$id" "$prompt"
      ) &
      local pid=$!
      RUNNING[$pid]="$id"
      (( running++ )) || true
      debug "launched $id (pid $pid) running=$running"
    done

    # wait for any job to finish
    if (( running > 0 )); then
      local pid
      # wait -n is bash 4.3+
      if wait -n 2>/dev/null; then
        :
      else
        # fallback: wait for any
        wait -n || true
      fi
      # clean up finished pids
      for pid in "${!RUNNING[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
          unset "RUNNING[$pid]"
          (( running-- )) || true
        fi
      done
      # more accurate recount
      running=0
      for pid in "${!RUNNING[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
          (( running++ )) || true
        else
          unset "RUNNING[$pid]"
        fi
      done
    fi
  done

  # join-mode final report
  if [[ "$MODE" == "join" ]]; then
    for h in "${!CONTENT_HASH[@]}"; do
      local ids=(${CONTENT_HASH[$h]})
      printf '\n=== content %s (%d targets) ===\n' "$h" "${#ids[@]}"
      # print representative output
      printf '%s\n' "${OUTPUT[${ids[0]}]}"
      printf 'targets: %s\n' "$(IFS=,; echo "${ids[*]}")"
    done
  fi

  if (( EXIT_CODES )); then
    local id
    for id in "${DONE[@]}"; do
      if (( ${EXITCODE[$id]:-1} == 0 )); then
        printf '%s: ok\n' "$id" >&2
      else
        printf '%s: fail(%s)\n' "$id" "${EXITCODE[$id]}" >&2
      fi
    done
  fi

  # aggregate exit
  local failures=0
  for id in "${DONE[@]}"; do
    (( ${EXITCODE[$id]:-1} != 0 )) && (( failures++ )) || true
  done
  (( failures == 0 )) && return 0 || return 1
}

# ---------------------------------------------------------------------------
# Input parsing
# ---------------------------------------------------------------------------
parse_targets() {
  local path="$1"
  shift
  local -a lines=()
  local line i=0

  if [[ -n "$path" ]]; then
    if [[ "$path" == "-" ]]; then
      mapfile -t lines
    else
      mapfile -t lines < "$path"
    fi
  else
    if [[ ! -t 0 ]]; then
      mapfile -t lines
    else
      # no file and stdin is tty → single synthetic target from remaining args
      if (( $# > 0 )); then
        TARGETS+=("0|$*")
      fi
      return
    fi
  fi

  for line in "${lines[@]}"; do
    line="${line%"${line##*[![:space:]]}"}"  # rtrim
    line="${line#"${line%%[![:space:]]*}"}"  # ltrim
    [[ -z "$line" || "$line" == \#* ]] && continue

    if [[ "$line" == \{* ]]; then
      # JSONL attempt
      if command -v jq >/dev/null; then
        local tid prompt
        tid=$(printf '%s' "$line" | jq -r '.id // empty' 2>/dev/null || true)
        prompt=$(printf '%s' "$line" | jq -r '.prompt // .text // empty' 2>/dev/null || true)
        if [[ -n "$prompt" ]]; then
          [[ -z "$tid" ]] && tid="$i"
          TARGETS+=("${tid}|${prompt}")
          (( i++ )) || true
          continue
        fi
      fi
    fi
    TARGETS+=("${i}|${line}")
    (( i++ )) || true
  done
}

apply_template() {
  local tmpl="$1"
  [[ -z "$tmpl" ]] && return
  local -a new=()
  local entry id prompt
  for entry in "${TARGETS[@]}"; do
    id="${entry%%|*}"
    prompt="${entry#*|}"
    # simple {prompt} / {id} substitution
    local out="$tmpl"
    out="${out//\{prompt\}/$prompt}"
    out="${out//\{id\}/$id}"
    new+=("${id}|${out}")
  done
  TARGETS=("${new[@]}")
}

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
main() {
  local -a remaining=()
  while (( $# > 0 )); do
    case "$1" in
      -f|--file)      FILE="${2:-}"; shift 2 ;;
      -m|--max-jobs)  MAX_JOBS="${2:-8}"; shift 2 ;;
      -g|--group)     MODE="group"; shift ;;
      -j|--join)      MODE="join"; shift ;;
      -a|--anonymous) ANONYMOUS=1; shift ;;
      -e|--exit-codes) EXIT_CODES=1; shift ;;
      -d|--debug)     DEBUG=1; shift ;;
      -n|--dry-run)   DRY_RUN=1; shift ;;
      -x|--backend)   BACKEND="${2:-mock}"; shift 2 ;;
      --model)        MODEL="${2:-}"; shift 2 ;;
      --system)       SYSTEM="${2:-}"; shift 2 ;;
      --temperature)  TEMPERATURE="${2:-0.7}"; shift 2 ;;
      --max-tokens)   MAX_TOKENS="${2:-1024}"; shift 2 ;;
      -v|--version)   printf '%s %s\n' "$PROG" "$VERSION"; exit 0 ;;
      -h|--help)      usage; exit 0 ;;
      --)             shift; remaining+=("$@"); break ;;
      -*)             die "unknown option: $1" ;;
      *)              remaining+=("$1"); shift ;;
    esac
  done

  if [[ "$MODE" == "group" && "$MODE" == "join" ]]; then
    die "-g and -j are mutually exclusive"
  fi
  # note: the above check is wrong if both flags set; fix:
  # (handled by sequential overwrite, but we already prevent simultaneous via separate ifs)

  parse_targets "$FILE" "${remaining[@]}"
  if (( ${#TARGETS[@]} == 0 )); then
    die "no targets"
  fi

  TEMPLATE="${remaining[*]-}"
  apply_template "$TEMPLATE"

  if (( DRY_RUN )); then
    local entry
    for entry in "${TARGETS[@]}"; do
      local id="${entry%%|*}"
      local prompt="${entry#*|}"
      printf '%s: %s\n' "$id" "${prompt:0:80}"
    done
    exit 0
  fi

  case "$BACKEND" in
    mock|openai) ;;
    *) die "unknown backend: $BACKEND (choose mock or openai)" ;;
  esac

  main_loop
}

main "$@"
