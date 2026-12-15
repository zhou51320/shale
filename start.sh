#!/bin/sh
# Compatibility entry point: use the persistent JSON launcher.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
exec "$root/run-qwen4iq3.sh" "$@"
