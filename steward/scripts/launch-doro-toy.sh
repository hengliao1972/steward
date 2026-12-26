#!/usr/bin/env bash
# Existing launch scripts delegate to the RSI profile.
exec "$(dirname "$0")/launch-rsi-toy.sh" "$@"
