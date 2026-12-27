#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${DIR}/.venv"

if [[ ! -d "$VENV" ]]; then
  echo "[*] Creating virtual environment at $VENV..."
  python3 -m venv "$VENV"
fi

echo "[*] Installing Python dependencies..."
"${VENV}/bin/python3" -m pip install --upgrade pip
"${VENV}/bin/python3" -m pip install pandas plotly streamlit joblib scikit-learn requests pyarrow

echo "[*] Training model for installed scikit-learn version..."
(cd "$DIR" && "${VENV}/bin/python3" model.py)

echo "[+] Setup complete! Run ./start.sh to launch the app."
