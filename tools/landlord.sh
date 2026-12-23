#!/usr/bin/env bash
# Opt-in standalone landlord policy. Override --search-profile to add real-time search.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export DDZ_CHECKPOINT=${DDZ_CHECKPOINT:-runs/landlord-1217/full/landlord.pt}
exec bash tools/p2_search.sh --search-profile none "$@"
