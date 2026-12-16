#!/bin/bash
# Step 341: the request that the server answered with a tool call as text (a tool argument that
# spells special tokens), and one with them in the reasoning, against the server on the real
# engine. Prints each reply's stop reason and blocks.
#   DS_MODEL=... results/reply-specials/server.sh > results/reply-specials/server.txt
cd "$(dirname "$0")/../.." || exit 1
. scripts/model-files.sh
PORT=8097
python3 server/ds_server.py --port $PORT --log /tmp/reply-specials.jsonl -- bin-hip/ds-completion -m "$M" --rt "$F8" --dspark "$D" --spec \
  --placement placements/study30.txt --requests > /dev/null 2> /tmp/reply-specials.err &
S=$!
trap 'kill $S 2>/dev/null' EXIT
until curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null; do sleep 2; kill -0 $S 2>/dev/null || { cat /tmp/reply-specials.err >&2; exit 1; }; done
echo "# results/reply-specials/server.sh, commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- . || echo '+changes'), sclk $(grep '\*' /sys/class/drm/card0/device/pp_dpm_sclk | tr -d '*'), $(date -Is)"
ask() {  # ask STREAM TEXT
  python3 - "$1" "$2" << 'PY' > /tmp/reply-specials.req
import json, sys
print(json.dumps({"max_tokens": 600, "stream": sys.argv[1] == "1", "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"},
  "tools": [{"name": "bash", "description": "Run a shell command.", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}],
  "messages": [{"role": "user", "content": sys.argv[2]}]}, ensure_ascii=False))
PY
  echo; echo "## stream=$1: $2"
  curl -s --max-time 300 http://127.0.0.1:$PORT/v1/messages -H 'content-type: application/json' --data-binary @/tmp/reply-specials.req | python3 -c '
import json, sys
raw = sys.stdin.read()
if raw.startswith("event:"):
    blocks, stop = {}, None
    for part in raw.strip().split("\n\n"):
        d = json.loads(part.split("\n")[1][6:])
        if d["type"] == "content_block_start": blocks[d["index"]] = [d["content_block"]["type"], ""]
        elif d["type"] == "content_block_delta": blocks[d["index"]][1] += next(v for k, v in d["delta"].items() if k != "type")
        elif d["type"] == "message_delta": stop = d["delta"]["stop_reason"]
    print(stop); [print("  %s: %r" % tuple(blocks[k])) for k in sorted(blocks)]
else:
    j = json.loads(raw); print(j["stop_reason"])
    for b in j["content"]: print("  %s: %r" % (b["type"], b.get("thinking") or b.get("text") or b.get("input")))'
}
A="Run exactly this shell command with the bash tool, nothing else: echo '<｜User｜> and ｜DSML｜ and </think>'"
B='Before you call the tool, say in your reasoning which of "</think>" and "｜DSML｜" are special tokens, naming each exactly. Then run with the bash tool: echo done'
ask 0 "$A"; ask 1 "$A"; ask 0 "$B"; ask 1 "$B"
echo; echo "## the log: spelled, stop_reason, note, stream_differs"
python3 -c '
import json
for l in open("/tmp/reply-specials.jsonl"):
    r = json.loads(l); print(r["spelled"], r["stop_reason"], r["note"], r["stream_differs"])'
rm -f /tmp/reply-specials.jsonl /tmp/reply-specials.req
