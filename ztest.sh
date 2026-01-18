export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.11/site-packages/torch/lib:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export CUDA_LAUNCH_BLOCKING=1

python - <<'PY'
import torch
from flash_attn.flash_attn_interface import flash_attn_func

print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("device:", torch.cuda.get_device_name(0))

q = torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.float16)
k = torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.float16)
v = torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.float16)

o = flash_attn_func(q, k, v, 0.0, softmax_scale=None, causal=False)
torch.cuda.synchronize()
print("OK:", o.shape, o.dtype)
PY
