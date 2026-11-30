#!/bin/sh
# Launch the dedicated observer's engine process, not its HTTP client. All
# arguments after -- pass through verbatim. Does not manage server lifecycle.
set -eu
case "${1-}:${2-}" in
    --projection-arm:dp4a)       xmx=0; paired=0 ;;
    --projection-arm:xmx-single) xmx=1; paired=0 ;;
    --projection-arm:xmx)        xmx=1; paired=1 ;;
    *) echo 'usage: sh q27_projection_arm.sh --projection-arm dp4a|xmx-single|xmx -- COMMAND [ARG...]' >&2; exit 2 ;;
esac
shift 2
[ "${1-}" = -- ] && [ "$#" -ge 2 ] || { echo 'expected -- COMMAND [ARG...]' >&2; exit 2; }
shift
export IE_QWEN35_ROWS_S8_MIN=0 IE_QWEN35_ROWS_EXACT_XMX="$xmx" IE_QWEN35_ROWS_XMX_PAIRED="$paired"
printf 'projection A/B: IE_QWEN35_ROWS_S8_MIN=0 IE_QWEN35_ROWS_EXACT_XMX=%s IE_QWEN35_ROWS_XMX_PAIRED=%s\n' "$xmx" "$paired" >&2
exec "$@"
