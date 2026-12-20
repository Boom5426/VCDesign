#!/bin/bash
# J1: check and unpack the relayed cache, build the presage venv, import the released model file, and build the
# label-free knowledge table once for every source. Runs inside the container on a CPU node.
set -euo pipefail
source "$RUN_DIR/env.sh"
cd "$B"
echo "== cache integrity"
EXPECTED=269273abc4f1d0da500898e35c514889       # md5 of cache.tar.gz on Zenodo record 15587986
ACTUAL=$(md5sum inputs/cache.tar.gz | cut -d' ' -f1)
echo "md5 $ACTUAL"
test "$ACTUAL" = "$EXPECTED"
echo "== extraction (configs, pathway_embeddings, other_embeddings; the cached assembled tensor and cache/data stay out)"
mkdir -p inputs/cache_sel
tar -xzf inputs/cache.tar.gz -C inputs/cache_sel --wildcards 'cache/configs/*' 'cache/pathway_embeddings/*' \
    'cache/other_embeddings/*' --exclude '*WeightedDeepset*'
find inputs/cache_sel -type f | wc -l
du -sh inputs/cache_sel
echo "== baseline versions of the container"
python3 - <<'PY' | tee "$RUN_DIR/versions_before.txt"
import numpy, torch, pandas, scipy
print("numpy", numpy.__version__, "torch", torch.__version__, "pandas", pandas.__version__, "scipy", scipy.__version__)
PY
echo "== venv"
python3 -m venv --system-site-packages envs/presage
set +u; source envs/presage/bin/activate; set -u
python -m pip install --quiet scikit-learn scanpy pytorch-lightning torch_geometric
python -m pip freeze > "$RUN_DIR/pip_freeze.txt"
python - <<'PY' | tee "$RUN_DIR/versions_after.txt"
import numpy, torch, pandas, scipy, sklearn, scanpy, pytorch_lightning, torch_geometric
print("numpy", numpy.__version__, "torch", torch.__version__, "pandas", pandas.__version__, "scipy", scipy.__version__)
print("sklearn", sklearn.__version__, "scanpy", scanpy.__version__, "pytorch_lightning", pytorch_lightning.__version__,
      "torch_geometric", torch_geometric.__version__)
PY
cmp <(head -1 "$RUN_DIR/versions_before.txt") <(head -1 "$RUN_DIR/versions_after.txt") \
  || { echo "pip changed numpy, torch, pandas or scipy of the container"; exit 3; }
echo "== released model file"
python - <<PY
import sys
sys.path.insert(0, "$B/presage_src/src")
import presage
print("presage import ok:", presage.__file__, [n for n in ("GeneEmbeddingTransformation", "PathwayMLP", "Pool", "GATPool", "ItemNet", "ItemMLP") if hasattr(presage, n)])
PY
echo "== knowledge table"
python "$RUN_DIR/code/presage_nscc.py" build-static --cache inputs/cache_sel/cache --table-ids bundles/table_ids.npy --output-dir "$B/static"
ls -la "$B/static"
