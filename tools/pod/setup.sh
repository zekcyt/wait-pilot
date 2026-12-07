set -e
export HF_HOME=/workspace/hf UV_CACHE_DIR=/workspace/uvcache
cd /workspace/wait-pilot
(uv venv -q /workspace/venv --python 3.12 && . /workspace/venv/bin/activate && uv pip install -r requirements-cloud.txt && echo PIP_DONE) > /workspace/pip.log 2>&1 &
(/usr/bin/env python3 -m pip install -q -U huggingface_hub >/dev/null 2>&1; hf download deepseek-ai/DeepSeek-R1-Distill-Llama-8B || huggingface-cli download deepseek-ai/DeepSeek-R1-Distill-Llama-8B; echo DL_DONE) > /workspace/dl.log 2>&1 &
wait
