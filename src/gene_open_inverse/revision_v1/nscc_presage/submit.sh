#!/usr/bin/env bash
# Submit one PRESAGE job to ASPIRE2B and print its id and maximum charge.
#
#   submit.sh --name NAME (--ncpus N --mem 32gb | --ngpus 1) --walltime HH:MM:SS [--dry-run] -- COMMAND [ARGS...]
#
# The command runs inside the NGC container, from the run directory's code snapshot, with the presage venv
# activated when it exists. A GPU job requests GPUs only; PBS assigns the cores. The request must already be
# in the compute ledger kept with the manuscript: this script prints the maximum charge so it can be checked against it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"
NAME="" NCPUS=0 NGPUS=0 MEM="" WALLTIME="" DRY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) NAME="$2"; shift 2 ;;
    --ncpus) NCPUS="$2"; shift 2 ;;
    --ngpus) NGPUS="$2"; shift 2 ;;
    --mem) MEM="$2"; shift 2 ;;
    --walltime) WALLTIME="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --) shift; break ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$NAME" && -n "$WALLTIME" && $# -gt 0 ]] || { sed -n '2,9p' "$0" >&2; exit 2; }
[[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "--name: letters, digits, _ . - only" >&2; exit 2; }
[[ "$WALLTIME" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]] || { echo "--walltime must be HH:MM:SS" >&2; exit 2; }
if (( NGPUS > 0 && NCPUS > 0 )) || (( NGPUS == 0 && NCPUS == 0 )); then
  echo "give exactly one of --ncpus or --ngpus" >&2; exit 2
fi
IFS=: read -r wh wm ws <<< "$WALLTIME"
HOURS=$(python3 -I -c "print($((10#$wh)) + $((10#$wm))/60 + $((10#$ws))/3600)")
if (( NGPUS > 0 )); then
  SELECT="select=1:ngpus=$NGPUS"
  MAX_SU=$(python3 -I -c "print(round($NGPUS * $HOURS * $SU_PER_GPU_HOUR, 1))")
else
  [[ "$MEM" =~ ^[0-9]+gb$ ]] || { echo "--mem must look like 32gb" >&2; exit 2; }
  SELECT="select=1:ncpus=$NCPUS:mem=$MEM"
  MAX_SU=$(python3 -I -c "print(round($NCPUS * $HOURS * $SU_PER_CORE_HOUR, 1))")
fi
echo "resources: $SELECT walltime=$WALLTIME  maximum charge: $MAX_SU SU"
RUN_NAME="$(date +%Y%m%d_%H%M%S)_${NAME}"
RUN_DIR="$B/runs/$RUN_NAME"
CMD_ARGS=()
for a in "$@"; do CMD_ARGS+=("${a//\{RUN_DIR\}/$RUN_DIR}"); done
CMD_QUOTED=$(printf '%q ' "${CMD_ARGS[@]}")
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
cat > "$STAGE/run.sh" <<RUNEOF
#!/bin/bash
# Written by submit.sh; runs inside the container.
set -euo pipefail
source "\$RUN_DIR/env.sh"
if [[ -f "\$B/envs/presage/bin/activate" ]]; then
  set +u; source "\$B/envs/presage/bin/activate"; set -u
fi
cd "\$RUN_DIR/code"
echo "+ $CMD_QUOTED"
$CMD_QUOTED
RUNEOF
cp "$HERE/env.sh" "$STAGE/env.sh"
python3 -I - "$STAGE/meta.json" "$RUN_NAME" "$SELECT" "$WALLTIME" "$MAX_SU" "$HERE/.." "${CMD_ARGS[@]}" <<'PY'
import hashlib, json, sys, datetime, pathlib
out, name, select, walltime, max_su, root, *cmd = sys.argv[1:]
root = pathlib.Path(root).resolve()
files = [root / "presage_nscc.py"] + sorted((root / "nscc_presage").glob("*"))
hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
json.dump({"run_name": name, "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "select": select, "walltime": walltime, "max_su": float(max_su), "command": cmd,
           "code_sha256": hashes}, open(out, "w"), indent=2, sort_keys=True)
PY
if (( DRY == 1 )); then
  echo "[dry run] $RUN_DIR"; cat "$STAGE/run.sh"; cat "$STAGE/meta.json" | head -30; exit 0
fi
ssh -o BatchMode=yes "$NSCC_HOST" "bash -c 'mkdir -p $RUN_DIR/code/nscc_presage'"
rsync -a "$STAGE/" "$NSCC_HOST:$RUN_DIR/"
rsync -a "$HERE/../presage_nscc.py" "$NSCC_HOST:$RUN_DIR/code/"
rsync -a --exclude __pycache__ "$HERE/" "$NSCC_HOST:$RUN_DIR/code/nscc_presage/"
JOB_ID=$(ssh -o BatchMode=yes "$NSCC_HOST" "bash -c 'cd $RUN_DIR && qsub -N ${NAME:0:50} -k oed -l $SELECT -l walltime=$WALLTIME -o $RUN_DIR/pbs.log -v RUN_DIR=$RUN_DIR,NGPUS=$NGPUS $RUN_DIR/code/nscc_presage/job.pbs'")
ssh -o BatchMode=yes "$NSCC_HOST" "bash -c 'echo $JOB_ID > $RUN_DIR/job_id.txt'"
echo "submitted $JOB_ID"
echo "run dir   $RUN_DIR"
echo "watch     ssh $NSCC_HOST 'qstat -answ $JOB_ID; tail -n 20 $RUN_DIR/pbs.log'"
