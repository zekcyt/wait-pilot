set -eo pipefail
export HF_HOME=/root/hf
. /opt/venv/bin/activate
cd /workspace/wait-pilot
echo "== placebo $(date -u)"
python -m waitpilot.probes placebo --baselines runs/main/baselines.jsonl --forks runs/main/forks.jsonl
echo "== branch $(date -u)"
python -m waitpilot.cloud_generate branch --forks runs/main/forks.jsonl,runs/main/placebo.jsonl --baselines runs/main/baselines.jsonl
echo "== branch_probes $(date -u)"
python -m waitpilot.probes branch --branches runs/main/branches.jsonl --forks runs/main/forks.jsonl,runs/main/placebo.jsonl --baselines runs/main/baselines.jsonl
echo "== PHASE 2 DONE $(date -u)"
