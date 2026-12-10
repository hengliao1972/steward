"""Copy a generated profile with its cameras at the benchmark's official observation size (fovy unchanged)."""
import json, sys
src, dst, size, note = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
p = json.load(open(src))
cams = p["cameras"] if isinstance(p["cameras"], list) else list(p["cameras"].values())
for c in cams:
    c["width"] = c["height"] = size
    c["sizeSource"] = note
json.dump(p, open(dst, "w"), indent=1)
print(dst, [(c["id"], c["width"]) for c in cams])
