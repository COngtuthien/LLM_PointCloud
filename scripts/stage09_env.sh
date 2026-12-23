# Source on the server: Stage 09 environment (isolated venv layered on the frozen lidar-pt24 env; all caches on the HDD).
export PROJECT_ROOT=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}
source $PROJECT_ROOT/scripts/env_vars.sh
export S09_PY=$PROJECT_ROOT/environments/stage09-ptv3/bin/python
export PIP_CACHE_DIR=$PROJECT_ROOT/cache/stage09/pip
export TMPDIR=$PROJECT_ROOT/cache/stage09/tmp
export XDG_CACHE_HOME=$PROJECT_ROOT/cache/stage09/xdg
export TORCH_EXTENSIONS_DIR=$PROJECT_ROOT/cache/stage09/torch_ext
export TRITON_CACHE_DIR=$PROJECT_ROOT/cache/stage09/triton
export CUMM_CACHE_DIR=$PROJECT_ROOT/cache/stage09/cumm
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS="ignore::FutureWarning"
mkdir -p $PIP_CACHE_DIR $TMPDIR $XDG_CACHE_HOME $TORCH_EXTENSIONS_DIR $TRITON_CACHE_DIR $CUMM_CACHE_DIR
