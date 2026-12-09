#!/usr/bin/env bash
# Start the ContractIQ API with the project-local environment (no Docker).
#   ./run.sh                 -> http://127.0.0.1:8020  (docs at /docs)
#   PORT=8030 ./run.sh
set -euo pipefail
cd "$(dirname "$0")"
source .local/env.sh
exec uvicorn contractiq.api.main:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8020}"
