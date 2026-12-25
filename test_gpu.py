import json, os, torch

os.makedirs("/content/output", exist_ok=True)
info = {
    "cuda_available": torch.cuda.is_available(),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
print(info)
with open("/content/output/result.json", "w") as f:
    json.dump(info, f, indent=2)
