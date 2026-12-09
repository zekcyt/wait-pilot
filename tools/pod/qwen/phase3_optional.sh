set -eo pipefail
# Qwen replication, optional phase 3: probes along branches. Only needed for "tokens after
# the first correct answer"; about a third of the main run's GPU time. Skip if short on time.
export HF_HOME=/root/hf
. /opt/venv/bin/activate
cd /workspace/wait-pilot
M=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
O=runs/qwen7b
echo "== branch_probes $(date -u)"
python -m waitpilot.probes branch --model $M --branches $O/branches.jsonl \
    --forks $O/forks.jsonl,$O/placebo.jsonl --baselines $O/baselines.jsonl --out $O/branch_probes.jsonl
echo "== PHASE 3 DONE $(date -u)"
