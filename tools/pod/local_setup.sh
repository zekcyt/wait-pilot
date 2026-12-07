set -e
# fast local copies (container disk is wiped on pod restart; rerun this script then)
export UV_CACHE_DIR=/workspace/uvcache UV_LINK_MODE=copy
cd /workspace/wait-pilot
uv venv -q /opt/venv --python 3.12
. /opt/venv/bin/activate
uv pip install -r requirements-cloud.txt
echo VENV_DONE
mkdir -p /root/hf && cp -a /workspace/hf/hub /root/hf/
echo MODEL_DONE
