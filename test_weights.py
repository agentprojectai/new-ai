import os
os.makedirs("/content/output", exist_ok=True)
with open("/content/output/dummy_weights.bin", "wb") as f:
    f.seek(100 * 1024 * 1024 - 1)
    f.write(b"\0")
print("Wrote 100 MB dummy_weights.bin")
