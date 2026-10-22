# Sourced by every run.sh. Finds (or creates) the venv and exports $SIM and $PY.
# Works from Git Bash / WSL / Linux / macOS.  Override the interpreter used to *create* the venv with BOOTSTRAP_PYTHON.
SIM="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SIM
export PYTHONUTF8=1          # llama.cpp prints UTF-8 (±, Δ); make Python read/write it as such on Windows
export PYTHONIOENCODING=utf-8

_find_py() {
  for p in "$SIM/.venv/Scripts/python.exe" "$SIM/.venv/bin/python"; do [ -x "$p" ] && { echo "$p"; return; }; done
}
PY="$(_find_py || true)"
if [ -z "${PY:-}" ]; then
  echo ">> creating venv in $SIM/.venv"
  BP="${BOOTSTRAP_PYTHON:-$(command -v python3 || command -v python)}"
  "$BP" -m venv "$SIM/.venv"
  PY="$(_find_py)"
  "$PY" -m pip install --quiet --upgrade pip
  "$PY" -m pip install --quiet -r "$SIM/requirements.txt"
fi
export PY
cd "$SIM"
