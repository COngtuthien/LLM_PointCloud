# Template: copy to scripts/env_vars.sh (git-ignored) and adapt, then `source scripts/env_vars.sh`.
# Never modifies global shell configuration; keeps all caches and temporary files under the project root.
export PROJECT_ROOT=${PROJECT_ROOT:-<REMOTE_PROJECT_ROOT>}       # absolute path of this repository on the GPU machine
export ENV_PREFIX=$PROJECT_ROOT/environments/lidar-pt24           # conda prefix environment (scripts/setup_env.sh)
export CONDA_EXE=${CONDA_EXE:-<CONDA_ROOT>/bin/conda}
# Optional storage guard (src/utils/common.py::hdd_ok): uncomment to refuse writing unless the data disk is mounted.
# export LIDAR_STORAGE_MOUNT=<STORAGE_MOUNT>
# export LIDAR_STORAGE_UUID=<STORAGE_UUID>
export CONDA_PKGS_DIRS=$PROJECT_ROOT/cache/conda_pkgs
export PIP_CACHE_DIR=$PROJECT_ROOT/cache/pip
export TORCH_HOME=$PROJECT_ROOT/cache/torch
export TORCH_EXTENSIONS_DIR=$PROJECT_ROOT/cache/torch_extensions
export XDG_CACHE_HOME=$PROJECT_ROOT/cache/xdg
export MPLCONFIGDIR=$PROJECT_ROOT/cache/matplotlib
export JUPYTER_RUNTIME_DIR=$PROJECT_ROOT/cache/jupyter_runtime
export JUPYTER_DATA_DIR=$PROJECT_ROOT/cache/jupyter_data
export IPYTHONDIR=$PROJECT_ROOT/cache/ipython
export TMPDIR=$PROJECT_ROOT/tmp
export PYTHONNOUSERSITE=1
export PYTHONPATH=$PROJECT_ROOT
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
mkdir -p $CONDA_PKGS_DIRS $PIP_CACHE_DIR $TORCH_HOME $TORCH_EXTENSIONS_DIR $XDG_CACHE_HOME $MPLCONFIGDIR $JUPYTER_RUNTIME_DIR $JUPYTER_DATA_DIR $IPYTHONDIR $TMPDIR
