# Pod scripts for the main run

The shell scripts that ran the main run on the Runpod pod (A100 80GB, EU-RO-1), copied verbatim from `/workspace` on 2026-12-07, before the pod was terminated. The pod's logs and the sha256 of each copied file are kept with the run data, not in git.

- `setup.sh`: first-time setup on the volume (venv, model download).
- `local_setup.sh`: copies the venv and model to container disk; rerun after every pod restart.
- `phase1.sh`: smoke test, baselines, forks, threshold report.
- `phase2.sh`: placebo forks, branches, branch probes (branch chunk size 512, the default).
- `phase2b.sh`: resume of phase 2 with branch chunk size 2048 (deviation 3 in `docs/preregistration_v2.md`).
