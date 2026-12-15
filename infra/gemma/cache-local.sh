#!/usr/bin/env bash
# Fetch a pinned foundation once. Training and chat never need network access.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$root/.local/pet-model"
cd "$root/.local/pet-model"
read -r model revision < <(python3 -c 'import json,sys; f=json.load(open(sys.argv[1]))["foundation"];print(f["id"], f["revision"])' "$root/experiments/gemma/protocol.json")
while read -r sha file; do
    if [[ -f "$file" ]]; then
        echo "$sha  $file" | sha256sum -c -
        continue
    fi
    curl --fail --location --retry 3 --continue-at - \
        "https://huggingface.co/$model/resolve/$revision/$file" -o "$file.part"
    echo "$sha  $file.part" | sha256sum -c -
    mv "$file.part" "$file"
done < "$root/infra/gemma/model.sha256"
