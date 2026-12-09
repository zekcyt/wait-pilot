set -eo pipefail
# Qwen replication, phase 2: placebo forks and branches. Four arms only (free, ban rest,
# placebo free, placebo ban rest): --window-frac 0 drops the one-token and one-sentence
# bans, which had no length effect in the pilot or the main run.
export HF_HOME=/root/hf
. /opt/venv/bin/activate
cd /workspace/wait-pilot
M=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
O=runs/qwen7b
echo "== placebo $(date -u)"
python -m waitpilot.probes placebo --model $M --baselines $O/baselines.jsonl --forks $O/forks.jsonl --out $O/placebo.jsonl
echo "== branch $(date -u)"
python -m waitpilot.cloud_generate branch --model $M --chunk 2048 --window-frac 0 \
    --forks $O/forks.jsonl,$O/placebo.jsonl --baselines $O/baselines.jsonl --out $O/branches.jsonl
echo "== PHASE 2 DONE $(date -u)"
