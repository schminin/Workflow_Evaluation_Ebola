#!/usr/bin/env bash
# Clone every repository in data/repositories.csv next to this folder, at the
# commit the paper figures were made from. Existing folders are left as they are.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
parent="$(dirname "$here")"
tail -n +2 "$here/data/repositories.csv" | while IFS=, read -r name url commit _; do
  if [ -e "$parent/$name" ]; then
    echo "$name: exists, left as is"
    continue
  fi
  git clone --quiet "$url" "$parent/$name"
  git -C "$parent/$name" checkout --quiet "$commit"
  echo "$name: cloned at ${commit:0:12}"
done
