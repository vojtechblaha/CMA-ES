#!/bin/bash
#PBS -N production_audit
#PBS -l select=1:ncpus=8:mem=16gb:scratch_local=10gb
#PBS -l walltime=02:00:00

# Audit a complete production corpus on a compute node (it is too large to
# copy locally). Stage scripts/local/{audit_production_corpus,e00_validation}.py
# into cluster_jobs/audit/ first, then: qsub -v CORPUS=production_v1 run_production_audit.sh
# Writes results/production_corpus/<CORPUS>_manifest.json and <CORPUS>_audit_<jobid>.log.

set -euo pipefail
project=/storage/brno2/home/furdav/CMA-ES
commit=48607c37ee826b939b4b941cc30158a5c90009af
corpus=${CORPUS:-production_v1}
root=$project/results/production_corpus
: "${SCRATCHDIR:?Run on a PBS compute node}"
exec > "$root/${corpus}_audit_${PBS_JOBID%%.*}.log" 2>&1
export OMP_NUM_THREADS=1 PYTHONUTF8=1 TMPDIR="$SCRATCHDIR"
export UV_CACHE_DIR="$SCRATCHDIR/uv-cache" UV_PYTHON_INSTALL_DIR="$SCRATCHDIR/uv-python"

mkdir "$SCRATCHDIR/source"
if git -C "$project" cat-file -e "$commit^{commit}" 2>/dev/null; then
    git -C "$project" archive --format=tar "$commit" | tar -xf - -C "$SCRATCHDIR/source"
else
    git -C "$SCRATCHDIR/source" init --quiet
    git -C "$SCRATCHDIR/source" fetch --depth 1 https://github.com/vojtechblaha/CMA-ES.git "$commit"
    git -C "$SCRATCHDIR/source" checkout --detach "$commit"
fi
cp "$project/cluster_jobs/audit/"*.py "$SCRATCHDIR/source/scripts/local/"
cd "$SCRATCHDIR/source"
sha256sum scripts/local/audit_production_corpus.py scripts/local/e00_validation.py
curl -fsSL https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$SCRATCHDIR/bin" sh
uv="$SCRATCHDIR/bin/uv"
"$uv" venv --python 3.11 "$SCRATCHDIR/venv"
py="$SCRATCHDIR/venv/bin/python"
"$uv" pip install --python "$py" --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
"$uv" pip install --python "$py" -r requirements-tabpfn-v3.txt -e .
"$py" scripts/local/audit_production_corpus.py "$root/$corpus" "$root/${corpus}_manifest.json" \
    --workers "${PBS_NCPUS:-${NCPUS:-1}}"
echo AUDIT_PASSED
