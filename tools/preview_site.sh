#!/usr/bin/env bash
# Preview the course website on this computer: http://localhost:8000
# Rebuilds when you save a file. Uses the same foliate version as the deploy.
# Locally the site is served from the root (/), not /applied-soft-comp/.
# Needs uv (https://docs.astral.sh/uv/). Stop with Ctrl-C.
set -euo pipefail
cd "$(dirname "$0")/../site"
sha=$(grep -o 'foliate@[0-9a-f]\{40\}' ../.github/workflows/deploy-site.yml | head -1 | cut -d@ -f2)
exec uvx --from "git+https://github.com/skojaku/foliate@${sha}" foliate watch --port "${1:-8000}"
