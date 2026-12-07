set -eo pipefail
export HF_HOME=/root/hf
. /opt/venv/bin/activate
cd /workspace/wait-pilot
echo "== smoke $(date -u)"
python -m waitpilot.cloud_generate smoke 2>&1 | tee /workspace/smoke.log
grep -q 'SMOKE TEST PASSED' /workspace/smoke.log || { echo 'SMOKE FAILED, stopping'; exit 1; }
echo "== baselines $(date -u)"
python -m waitpilot.cloud_generate baseline --seeds 0,1 --exclude runs/pilot/pilot_baselines.jsonl
echo "== forks $(date -u)"
python -m waitpilot.probes forks --baselines runs/main/baselines.jsonl
echo "== threshold $(date -u)"
python -m waitpilot.probes threshold runs/main/forks.jsonl 2>&1 | tee runs/main/threshold_report.txt
echo "== PHASE 1 DONE $(date -u)"
