#!/usr/bin/env bash
# Opt in to the frozen landlord and both trained farmer seats.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export DDZ_CHECKPOINT=${DDZ_CHECKPOINT:-runs/farmers-1217/full/team.pt}
exec bash tools/p2_search.sh --search-profile none "$@"
