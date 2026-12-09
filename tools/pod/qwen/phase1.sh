set -eo pipefail
# Qwen replication, phase 1: smoke test, baselines, forks, threshold report.
# Subset: 100 confirmatory problems, 20 per level. `--limit 200 --stratify` takes the first
# 40 per level of the fixed shuffle; the first 20 per level are the pilot problems, which
# --exclude removes. (--exclude runs after --limit, so `--limit 100` would leave nothing.)
export HF_HOME=/root/hf
. /opt/venv/bin/activate
cd /workspace/wait-pilot
M=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
O=runs/qwen7b
mkdir -p $O
echo "== smoke $(date -u)"
python -m waitpilot.cloud_generate smoke --model $M --out-dir $O/smoke 2>&1 | tee $O/smoke.log
grep -q 'SMOKE TEST PASSED' $O/smoke.log || { echo 'SMOKE FAILED, stopping'; exit 1; }
echo "== baselines $(date -u)"
python -m waitpilot.cloud_generate baseline --model $M --limit 200 --stratify --seeds 0,1 \
    --exclude runs/pilot/pilot_baselines.jsonl --out $O/baselines.jsonl
n=$(wc -l < $O/baselines.jsonl)
[ "$n" -eq 200 ] || { echo "expected 200 baselines, got $n, stopping"; exit 1; }
echo "== forks $(date -u)"
python -m waitpilot.probes forks --model $M --baselines $O/baselines.jsonl --out $O/forks.jsonl
echo "== threshold $(date -u)"
python -m waitpilot.probes threshold $O/forks.jsonl 2>&1 | tee $O/threshold_report.txt
echo "== PHASE 1 DONE $(date -u)"
