#!/bin/bash
# AndroidControl (Li et al. 2024, arXiv 2406.03679): 20 TFRecord shards (~2.5 GB each, ~50 GB) + splits.json.
# Training data for the progressive visual memory encoder; its own test split is not used.
set -euo pipefail
cd "$(dirname "$0")/../data/AndroidControl"
B=https://storage.googleapis.com/gresearch/android_control
curl -sSfL -o splits.json "$B/splits.json"
for i in $(seq -w 0 19); do
  f=android_control-000$i-of-00020
  [ -s "$f" ] && [ "$(stat -c %s "$f")" = "$(curl -sI "$B/$f" | awk 'tolower($1)=="content-length:"{print $2}' | tr -d '\r')" ] && { echo "have $f"; continue; }
  curl -sSfL -C - -o "$f" "$B/$f" && echo "got $f"
done
ls -la | tail -3; du -sh .
