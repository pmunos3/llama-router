#!/usr/bin/env bash
# scripts/smoke.sh — bugfix-handoff deliverable 3.
#
# Starts the router (if needed), loads qwen4-35b-abliterated, sends a
# streaming completion, cancels it mid-way, then asserts for 90 s that the
# reaper does NOT stop the backend and that no CLOSE_WAIT sockets linger on
# the llama.cpp ports. Exit 0 = PASS.
#
# Env overrides: LLAMA_ROUTER_URL, SMOKE_MODEL, SMOKE_SVC, SMOKE_INT_PORT.
# LLAMA_ROUTER_URL is required when the router binds a non-loopback address
# (e.g. a tailnet IP); the default assumes a loopback bind.
set -uo pipefail

BASE="${LLAMA_ROUTER_URL:-http://127.0.0.1:11450}"
MODEL="qwen4-35b-abliterated"
if [ -n "${SMOKE_MODEL:-}" ]; then MODEL="$SMOKE_MODEL"; fi
SVC="llama-server-qwen4-35b.service"
if [ -n "${SMOKE_SVC:-}" ]; then SVC="$SMOKE_SVC"; fi
INT_PORT=11443
if [ -n "${SMOKE_INT_PORT:-}" ]; then INT_PORT="$SMOKE_INT_PORT"; fi
WATCH_S=90

fail() { echo "FAIL: $1"; exit 1; }
pass() { echo "PASS: $1"; }

# 0) router reachable (start the user unit if it exists but is down)
if ! curl -fsS -m 3 "$BASE/healthz" >/dev/null 2>&1; then
  systemctl --user start llama-router.service 2>/dev/null || true
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    curl -fsS -m 2 "$BASE/healthz" >/dev/null 2>&1 && break
    sleep 1
  done
fi
curl -fsS -m 3 "$BASE/healthz" >/dev/null 2>&1 || fail "router not reachable at $BASE"
pass "router reachable ($BASE)"

# 1) load the model through the router (cold load can take minutes)
curl -fsS -m 330 -X POST "$BASE/admin/preload?model=$MODEL" >/dev/null 2>&1 \
  || fail "preload $MODEL failed"
pass "preload $MODEL"

# 2) streaming completion, cancelled mid-way (client goes away)
curl -fsS -N -m 120 -X POST "$BASE/v1/chat/completions" \
  -H "content-type: application/json" \
  -d "{\"model\":\"$MODEL\",\"stream\":true,\"max_tokens\":4096,\"messages\":[{\"role\":\"user\",\"content\":\"Write a 4000-word essay about the history of computing. Do not stop early.\"}]}" \
  >/tmp/llama-router-smoke-stream.out 2>/dev/null &
CURL_PID=$!
sleep 6
kill "$CURL_PID" 2>/dev/null || true
wait "$CURL_PID" 2>/dev/null || true
pass "stream cancelled mid-way"

# 3) the backend must NOT be stopped by the reaper for at least 90 s
END=$((SECONDS + WATCH_S + 5))
while [ "$SECONDS" -lt "$END" ]; do
  if [ "$(systemctl --user is-active "$SVC")" != "active" ]; then
    journalctl --user -u "$SVC" -n 15 --no-pager -o short-iso 2>/dev/null | tail -n 15
    fail "$SVC stopped during the $WATCH_S s watch (reaper or Conflicts?)"
  fi
  sleep 5
done
pass "backend stayed active for $WATCH_S s after cancel"

# 4) no CLOSE_WAIT sockets on the llama.cpp ports (handoff validation checklist)
sleep 3
CW=$(ss -tn 2>/dev/null | grep CLOSE-WAIT | grep -Ec ":1144[234567]" || true)
if [ "$CW" != "0" ]; then
  ss -tn | grep CLOSE-WAIT | grep -E ":1144[234567]" || true
  fail "$CW CLOSE_WAIT sockets remain on backend ports"
fi
pass "zero CLOSE_WAIT on backend ports"

# 5) /status exposes the reaper visibility fields (fix 5)
curl -fsS -m 5 "$BASE/status" 2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); r=d.get("router",{}); assert "reaper_last_tick" in r, "missing reaper_last_tick"; assert "reaper_last_action" in r, "missing reaper_last_action"; print("reaper_last_action:", r["reaper_last_action"])' \
  || fail "/status reaper visibility fields missing"
pass "/status reaper visibility fields present"

echo "SMOKE OK"
