#!/usr/bin/env bash
# Fetch pinned official code into third_party/ (docs/agent-runtime-architecture.md §2.1). Commits must match
# vagent/eval/third_party.py::PINNED. Re-run is idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
fetch() {  # name url commit
  local name=$1 url=$2 commit=$3
  if [ ! -d "third_party/$name/.git" ]; then
    git clone --quiet "$url" "third_party/$name"
  fi
  git -C "third_party/$name" fetch --quiet origin "$commit" 2>/dev/null || git -C "third_party/$name" fetch --quiet origin
  git -C "third_party/$name" checkout --quiet "$commit"
  echo "$name @ $(git -C third_party/$name rev-parse --short HEAD)"
}
fetch AndroTMem       https://github.com/CVC2233/AndroTMem         0c2da7002baa5b0ee71f80dd6fbd90e33071e259
fetch MMLongBench-Doc https://github.com/mayubo2333/MMLongBench-Doc d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384
