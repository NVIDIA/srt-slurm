#!/usr/bin/env bash
# Muse-Spark-Open GB300 SOL, PB1a (DEP16 decode): put the DFlash2 rejection-sampling CUDA sources into the installed
# tensorrt_llm package before the worker starts. The image's wheel (ftp/tekit feat/musespark-open-agentx @ 9c12864ed9)
# leaves them out of setup.py package_data, and the decode profile GB300_DEP16_GEN_B32 compiles them at first use
# (TRTLLM_RS_SLOT_CHAIN, TRTLLM_RS_CHAIN_SPLIT, TRTLLM_RS_FUSED_PROBS, TRTLLM_DFLASH_PATH_SAMPLE_FUSED), so executor init
# fails with "ninja: error: .../rs_slot_chain.cu ... missing". The files beside the recipe are that commit's blobs,
# unchanged, checked against their SHA256SUMS. A file the image already has is left alone, so this is a no-op on an
# image built with the packaging fix; drop it then.
set -euo pipefail
S=/musespark-sol/gb300-sol-rs-sources
cd "$S"
sha256sum -c --quiet SHA256SUMS
T=$(python3 -c 'import importlib.util as u, os; print(os.path.join(u.find_spec("tensorrt_llm").submodule_search_locations[0], "_torch", "speculative"))')
test -d "$T/rs_fused"
for f in rs_slot_chain.cu rs_fused/*.cu rs_fused/*.cuh rs_fused/*.h; do
  # Copy then rename: workers sharing a node never see a half-written source.
  if [ ! -e "$T/$f" ]; then
    cp "$f" "$T/$f.tmp.$$"
    mv -f "$T/$f.tmp.$$" "$T/$f"
    echo "rs-sources: added $T/$f"
  fi
done
