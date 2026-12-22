#!/usr/bin/env bash
# SPINE demo without the paid OpenAI API. Default (DEMO_STAGES=offline), no LLM and no GPU:
#   C1-C3  docker/offline_checks.py   parser, validator, graph simulator, frontiers
# Added with DEMO_STAGES=all (default of the image target "llm"):
#   C4     docker/closed_loop.py      paper Example III.1 with a local LLM standing in for GPT-4
#   C5     scripts/test_spine.py      upstream example script, unmodified, same mission
#   D1, D2 closed_loop.py again, with the in-context replies repaired / with JSON mode off (reported only)
# Environment: DEMO_PATCH=1 runs on a temporary copy of src/ with docker/suggested_fixes.patch applied
#   DEMO_STAGES [offline | all]  DEMO_MODEL [qwen2.5-coder:7b]  DEMO_RUNS [3]
#   DEMO_PULL=1 only downloads the model into $OLLAMA_MODELS  DEMO_OUT [new temporary directory]
set -uo pipefail

REPO="${SPINE_ROOT:-/opt/spine}"
STAGES="${DEMO_STAGES:-offline}"
MODEL="${DEMO_MODEL:-qwen2.5-coder:7b}"
OUT="${DEMO_OUT:-$(mktemp -d -t spine_demo_XXXXXX)}"
# The upstream OpenAI client runs unchanged; these two variables keep it on this machine.
export OPENAI_BASE_URL="http://127.0.0.1:11434/v1"
export OPENAI_API_KEY="local-server-no-key"
mkdir -p "${OUT}"
FAILED=0

start_server() {
    ollama serve >"${OUT}/ollama.log" 2>&1 &
    SERVER=$!
    trap 'kill "${SERVER}" 2>/dev/null; wait "${SERVER}" 2>/dev/null' EXIT
    for _ in $(seq 1 60); do
        ollama list >/dev/null 2>&1 && return 0
        sleep 1
    done
    echo "[demo] the local LLM server did not start"
    exit 2
}

if [ "${DEMO_PULL:-0}" = "1" ]; then
    start_server
    ollama pull "${MODEL}" >/dev/null 2>&1 && ollama list
    exit
fi

if [ "${DEMO_PATCH:-0}" = "1" ]; then
    PATCHED="$(mktemp -d -t spine_patched_XXXXXX)"
    cp -r "${REPO}/src" "${PATCHED}/src"
    patch -d "${PATCHED}" -p1 <"${REPO}/docker/suggested_fixes.patch" || exit 2
    export PYTHONPATH="${PATCHED}/src"
fi

python3 "${REPO}/docker/offline_checks.py" || FAILED=1

if [ "${STAGES}" = "offline" ]; then
    exit "${FAILED}"
fi

if [ "${STAGES}" = "all" ]; then
    if ! command -v ollama >/dev/null; then
        echo '[demo] DEMO_STAGES=all needs the image built with "--target llm"'
        exit 2
    fi
    start_server
    if ! ollama show "${MODEL}" >/dev/null 2>&1; then
        echo "[demo] model ${MODEL} not found in ${OLLAMA_MODELS}; run once with -e DEMO_PULL=1"
        exit 2
    fi
    ollama cp "${MODEL}" gpt-4o >/dev/null 2>&1   # the model name written in src/spine/spine.py
    echo "[demo] ${MODEL} stands in for gpt-4o: C4 and C5 say nothing about the paper's LLM"
    python3 "${REPO}/docker/closed_loop.py" || FAILED=1

    python3 "${REPO}/docker/river_graphs.py" "${OUT}" >/dev/null
    # test_spine.py waits for more input after the first plan; closing stdin ends it.
    python3 "${REPO}/scripts/test_spine.py" --task "I need to cross the river." \
        --graph "${OUT}/river_prior.json" --init-node region_1 \
        </dev/null >"${OUT}/test_spine.log" 2>&1
    sed 's/^/[C5] /' "${OUT}/test_spine.log"
    if grep -q '^success: True' "${OUT}/test_spine.log" \
        && sed -n '/^plan:/,/^reason:/p' "${OUT}/test_spine.log" | grep -v '^reason' | grep -q 'dock'; then
        echo "[demo] C5 test_spine.py: PASS"
    else
        echo "[demo] C5 test_spine.py: FAIL"
        FAILED=1
    fi
    # Diagnostics: reported, not part of the result.
    DEMO_LABEL=D1-examples-repaired DEMO_REPAIR_EXAMPLES=1 python3 "${REPO}/docker/closed_loop.py"
    DEMO_LABEL=D2-json-mode-off DEMO_JSON_MODE=0 python3 "${REPO}/docker/closed_loop.py"
    grep -E 'offloaded|truncating' "${OUT}/ollama.log" | sort | uniq -c | head -n 3
fi

if [ "${FAILED}" = "0" ]; then
    echo "[demo] RESULT: PASS (stages: ${STAGES})"
else
    echo "[demo] RESULT: FAIL (stages: ${STAGES})"
fi
exit "${FAILED}"
