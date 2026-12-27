#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${DIR}/.venv"

if [[ ! -x "${VENV}/bin/python3" ]]; then
  echo "[*] Virtual environment not found; running setup.sh first..."
  bash "${DIR}/setup.sh"
fi

cd "$DIR"
exec "${VENV}/bin/python3" -m streamlit run app.py "$@"
