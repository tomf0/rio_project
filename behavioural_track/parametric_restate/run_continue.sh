#!/usr/bin/env bash
# Continue-from-step check on the A800 prompt A run. README.md explains it; the work is done by run_restate.sh.
#   HF_TOKEN=... bash run_continue.sh test    English, stops after about 30 min
#   HF_TOKEN=... bash run_continue.sh         the whole check (README.md: time and cost)
CHECK=cont exec bash "$(dirname "${BASH_SOURCE[0]}")/run_restate.sh" "$@"
