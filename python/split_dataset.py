import os, shutil, random
from pathlib import Path
random.seed(42)

for cls in ["mask","no_mask"]:
    files = sorted(Path("dataset/raw", cls).glob("*.jpg"))
    if not files: continue
    
	random.shuffle(files)
    n = int(len(files) * 0.8)
    
	for split, chunk in [("train", files[:n]), ("val", files[n:])]:
        out = Path("dataset", split, cls); out.mkdir(parents=True, exist_ok=True)
        for f in chunk: shutil.copy2(f, out / f.name)
    
	print(f"{cls}: train={n}, val={len(files)-n}")
