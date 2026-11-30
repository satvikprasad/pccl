#!/usr/bin/env bash
# Apply pccl's patches to the pinned ASTRA-sim submodules and build the
# congestion-aware analytical backend.
#
# Usage: scripts/build_astra_sim.sh
# Extra environment (e.g. PROTOBUF_FROM_SOURCE=True) is passed through to ASTRA-sim's build.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASTRA_SIM="${ROOT}/third_party/astra-sim"

# apply_patches <submodule dir> <patch dir>: apply each patch once, in name order.
apply_patches() {
  local repo="$1" patch_dir="$2" patch
  for patch in "${patch_dir}"/*.patch; do
    if git -C "${repo}" apply --reverse --check "${patch}" 2>/dev/null; then
      echo "already applied: $(basename "${patch}")"
    elif git -C "${repo}" apply --check "${patch}"; then
      git -C "${repo}" apply "${patch}"
      echo "applied: $(basename "${patch}")"
    else
      echo "error: $(basename "${patch}") does not apply to ${repo}" >&2
      exit 1
    fi
  done
}

# Only the submodules the analytical backend needs (skips the large ns-3 and htsim backends).
git -C "${ROOT}" submodule update --init third_party/astra-sim
git -C "${ASTRA_SIM}" submodule update --init \
  extern/graph_frontend/chakra \
  extern/helper/fmt \
  extern/helper/spdlog \
  extern/network_backend/analytical \
  extern/remote_memory_backend/analytical
apply_patches "${ASTRA_SIM}" "${ROOT}/patches/astra-sim"
apply_patches "${ASTRA_SIM}/extern/network_backend/analytical" "${ROOT}/patches/astra-network-analytical"

"${ASTRA_SIM}/build/astra_analytical/build.sh" -t congestion_aware
echo "built: ${ASTRA_SIM}/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware"
