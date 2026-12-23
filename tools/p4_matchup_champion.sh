#!/usr/bin/env bash
# P4-8 changes landlord play only. Keep the P4 champion for the other roles.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export DDZ_CHECKPOINT=${DDZ_CHECKPOINT:-runs/p4/pilot01/champion.pt}
exec bash tools/p2_search.sh --search-profile matchup-champion "$@"
