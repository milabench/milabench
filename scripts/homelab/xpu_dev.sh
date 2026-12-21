#!/usr/bin/env bash
# Intel XPU: the Level Zero / GPU compiler files torch.compile needs, for a machine without root.
#
# Inductor + triton-xpu (vLLM's compiled graphs) build their kernel launchers against Level Zero (the headers and
# -lze_loader of libze-dev) and run ocloc (intel-ocloc) when autotuning. A machine with only the runtime (libze1,
# libze-intel-gpu1) has neither, and vLLM's engine dies at start. With root: apt install libze-dev intel-ocloc.
# Without: this script unpacks both .debs under $MILABENCH_BASE/extra/xpu-dev, ocloc at the version of the installed
# compute runtime (it loads the runtime's IGC), and scripts/homelab/run.sh puts the folder on the paths.
#
#   MILABENCH_BASE=/opt/milabench scripts/homelab/xpu_dev.sh
set -euo pipefail
DEST=${MILABENCH_BASE:-/opt/milabench}/extra/xpu-dev
PPA=https://launchpad.net/~kobuk-team/+archive/ubuntu/intel-graphics/+files
ARCH=$(dpkg --print-architecture)

fetch() {  # fetch <package> <version>: from apt, else the PPA's archive (it keeps the old builds)
    apt-get download "$1=$2" 2>/dev/null || curl -sSfLO "$PPA/${1}_${2}_${ARCH}.deb" || apt-get download "$1"
}

RT=$(dpkg-query -W -f='${Version}' libze-intel-gpu1)
ZE=$(dpkg-query -W -f='${Version}' libze1)
echo "compute runtime $RT, Level Zero loader $ZE -> $DEST"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cd "$TMP"
fetch intel-ocloc "$RT"
fetch libze-dev "$ZE"
rm -rf "$DEST" && mkdir -p "$DEST"
for deb in *.deb; do echo "  $deb"; dpkg -x "$deb" "$DEST"; done

LIB=$DEST/usr/lib/$(dpkg-architecture -qDEB_HOST_MULTIARCH 2>/dev/null || echo x86_64-linux-gnu)
# the .debs' links point at the runtime's files in the system folder: make them absolute
ln -sfn "$(ldconfig -p | awk '/libze_loader\.so\.1 /{print $NF; exit}')" "$LIB/libze_loader.so"
# ocloc is installed as ocloc-<version>, the alternatives system names it ocloc
ln -sfn "$(ls "$DEST"/usr/bin/ocloc-* | head -1)" "$DEST/usr/bin/ocloc"

echo 'kernel void k(global float *a) { a[get_global_id(0)] *= 2; }' > k.cl
LD_LIBRARY_PATH=$LIB "$DEST/usr/bin/ocloc" compile -file k.cl -device bmg -q && echo "ocloc ok: $DEST/usr/bin/ocloc"
