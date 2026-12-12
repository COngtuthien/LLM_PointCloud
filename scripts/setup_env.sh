#!/bin/bash
# Creates the isolated project environment. Does not touch any existing env.
set -euo pipefail
source "$(dirname "$0")/env_vars.sh"
LOG=$PROJECT_ROOT/research_logs/environment_setup.log
exec >> "$LOG" 2>&1
echo "==== $(date -Is) setup_env start"
if [ ! -x "$ENV_PREFIX/bin/python" ]; then
  $CONDA_EXE create -y -p "$ENV_PREFIX" python=3.10 pip
fi
PY=$ENV_PREFIX/bin/python
$PY -m pip install --upgrade pip==24.3.1
$PY -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
$PY -m pip install -r $PROJECT_ROOT/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
$PY -m ipykernel install --prefix "$ENV_PREFIX" --name lidar-pt24 --display-name "Python (lidar-pt24)"
$PY - <<'PYEOF'
import torch, numpy, scipy, sys
print("python", sys.version)
print("torch", torch.__version__, "cuda runtime", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
print("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    x = torch.randn(1024, 1024, device="cuda"); print("matmul ok", float((x @ x).sum()) == float((x @ x).sum()))
PYEOF
$PY -m pip freeze > $PROJECT_ROOT/environments/pip_freeze.txt
$CONDA_EXE env export -p "$ENV_PREFIX" > $PROJECT_ROOT/environments/environment.yml || true
{ echo "gcc: $(gcc --version | head -1)"; echo "gcc-12: $(gcc-12 --version | head -1)"; echo "nvcc: $(nvcc --version | tail -1)"; nvidia-smi --query-gpu=driver_version,name,compute_cap --format=csv; } > $PROJECT_ROOT/environments/compiler_cuda_info.txt
echo "==== $(date -Is) setup_env DONE"
