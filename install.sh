#!/usr/bin/env bash
# Install FLUX and fluxpype with one command, then check the result with flux-doctor.
#
#   ./install.sh                       # everything
#   ./install.sh --core                # rebuild the FLUX core even when a working one is found
#   ./install.sh --no-core             # only the Python half
#   ./install.sh --core-src DIR        # build the core from your own fluxon-mhd checkout (implies --core)
#   ./install.sh --perl PATH           # build the core for this Perl, e.g. a conda environment's (implies --core)
#   PYTHON=/path/to/python ./install.sh
#
# Two halves:
#   Python   fluxpype with the plumber and mcp extras, in ./.venv (python3.12, 3.13, 3.11 or 3.10).
#   Core     FLUX itself (C library, Perl, PDL), in ~/.local/flux ($FLUX_HOME to change it). It is built only when
#            the Perl your jobs would run cannot load FLUX already; fluxon-mhd/install.sh does the work. The .venv
#            then gets a `perl` that has FLUX on its path, so no shell startup file needs editing.
# Missing packages come from apt (Ubuntu, Debian; asks for your password) or Homebrew (Mac).
set -euo pipefail
cd "$(dirname "$0")"

# The FLUX core this version of fluxpype is installed with. It gives the recorded realflux golden answers byte for byte
# (.github/workflows/install.yml checks).
CORE_REPO=https://github.com/GillySpace27/fluxon-mhd.git
CORE_SHA=a81bf01fba869e48cf37e04f867e25972f931b6d
FLUX_HOME=${FLUX_HOME:-$HOME/.local/flux}

core=auto
core_src=
core_perl=
while [ $# -gt 0 ]; do
  case $1 in
    --core) core=yes; shift ;;
    --no-core) core=no; shift ;;
    --core-src) core=yes; core_src=$(cd "${2:?--core-src needs a folder}" && pwd); shift 2 ;;
    --perl) core=yes; core_perl=${2:?--perl needs a path}; shift 2 ;;
    -h|--help) sed -n '2,/^set -/{/^set -/d;s/^# \{0,1\}//;p;}' "$0"; exit 0 ;;
    *) echo "Unknown option: $1 (try --help)" >&2; exit 2 ;;
  esac
done

# ---------------------------------------------------------------- Python
ok_py() { "$1" -c 'import sys; sys.exit(not (3,10) <= sys.version_info[:2] <= (3,13))' 2>/dev/null; }
find_py() {
  local c
  for c in python3.12 python3.13 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null && ok_py "$c"; then echo "$c"; return; fi
  done
}
as_root() { if [ "$(id -u)" = 0 ]; then "$@"; else sudo "$@"; fi; }
apt_get() {
  echo "Installing with apt: $*"
  as_root apt-get update -qq
  as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "$@" >/dev/null
}

PY=${PYTHON:-$(find_py)}
if [ -z "$PY" ]; then
  if command -v apt-get >/dev/null; then apt_get python3 python3-venv
  elif command -v brew >/dev/null; then brew install python@3.12
  fi
  PY=$(find_py)
fi
if [ -z "$PY" ] || ! ok_py "$PY"; then
  echo "fluxpype needs Python 3.10-3.13."
  echo "Install one (macOS: brew install python@3.12) or set PYTHON=/path/to/python."
  exit 1
fi
echo "Using $("$PY" -c 'import sys; print(sys.executable, sys.version.split()[0])')"
# Ubuntu and Debian ship Python without the part that makes a virtual environment.
if ! "$PY" -c 'import ensurepip, venv' 2>/dev/null && command -v apt-get >/dev/null; then
  apt_get "$("$PY" -c 'import sys; print("python%d.%d-venv" % sys.version_info[:2])')"
fi
"$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -e ".[FLUXcore,plumber,mcp]"

# ---------------------------------------------------------------- FLUX core
flux_loads() { PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -c 'import sys; from fluxpype.doctor import flux_loads; sys.exit(not flux_loads())'; }

linked=0
if [ -e .venv/bin/perl ]; then linked=1; fi
built=$(cat "$FLUX_HOME/commit" 2>/dev/null || true)
if [ "$core" = auto ]; then
  if [ "$built" = "$CORE_SHA" ]; then # built for another checkout or worktree already: share it
    ln -sf "$FLUX_HOME/bin/flux-perl" .venv/bin/perl
  elif [ $linked = 1 ] && [ "$built" != own ]; then # ours, but from an older version of this script
    core=yes
  fi
fi
if [ "$core" = auto ]; then
  if flux_loads; then core=no; echo "FLUX already loads in the Perl that jobs use; keeping it (--core rebuilds)."
  else core=yes; fi
fi
if [ "$core" = yes ]; then
  stamp=own
  if [ -z "$core_src" ]; then
    stamp=$CORE_SHA
    command -v git >/dev/null || { echo "git is missing; install it and run this again."; exit 1; }
    core_src=$FLUX_HOME/src
    mkdir -p "$core_src"
    git -C "$core_src" init -q
    git -C "$core_src" fetch -q --depth 1 "$CORE_REPO" "$CORE_SHA"
    git -C "$core_src" checkout -q --force FETCH_HEAD
  fi
  "$core_src/install.sh" --prefix "$FLUX_HOME" ${core_perl:+--perl "$core_perl"}
  echo "$stamp" > "$FLUX_HOME/commit"
  ln -sf "$FLUX_HOME/bin/flux-perl" .venv/bin/perl
  if ! flux_loads; then
    echo "FLUX was built, but the Perl that jobs run is another one: check flux_perl in fluxpype/config.ini."
  fi
fi

# Verify in a fresh login shell: that is where stale PERL5LIB lines in rc files break Flux.
echo; echo "Checking the stack (flux-doctor, in a login shell):"
"${SHELL:-/bin/bash}" -lc "PATH=\"$PWD/.venv/bin:\$PATH\" flux-doctor"

echo
echo "Installed. Each session:  source $PWD/.venv/bin/activate"
echo "First run:                flux-config-run --config quickstart"
