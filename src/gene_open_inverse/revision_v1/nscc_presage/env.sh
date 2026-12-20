# Cluster-side locations for the PRESAGE revision run on NSCC ASPIRE2B. Sourced by submit.sh and by each job.
NSCC_HOST=aspire2b
NSCC_PROJECT=${NSCC_PROJECT:?set NSCC_PROJECT to your project id}
B=${VCDESIGN_CLUSTER_DIR:?set VCDESIGN_CLUSTER_DIR to the working directory}
# NGC PyTorch 26.09 image of the shared CellWM setup, read only.
SIF=${VCDESIGN_SIF:?set VCDESIGN_SIF to the PyTorch container image}
# H200 rate and CPU rate, ASPIRE2B_RULES.md section 12 (verified 2026-10-13), charged on walltime used.
SU_PER_GPU_HOUR=235
SU_PER_CORE_HOUR=1
