#!/usr/bin/env bash
set -euo pipefail

mkdir -p external
if [ ! -d "external/fx2-cmix-transformer-v1" ]; then
    git clone https://github.com/astOwOlfo/fx2-cmix-transformer-v1.git external/fx2-cmix-transformer-v1
    echo "Cloned upstream champion into external/fx2-cmix-transformer-v1"
else
    echo "external/fx2-cmix-transformer-v1 already exists."
fi
