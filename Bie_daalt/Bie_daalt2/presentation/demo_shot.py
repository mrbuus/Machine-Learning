"""Demo notebook-ийн ажилласан хувилбараас эхний графикийг demo_shot.png болгон гаргана.

    python demo_shot.py ../CS308_BD2_demo_B231910012.ipynb
"""
import base64
import os
import sys

import nbformat

nb = nbformat.read(sys.argv[1], as_version=4)
png = next(o["data"]["image/png"] for c in nb.cells if c.cell_type == "code"
           for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_shot.png")
open(out, "wb").write(base64.b64decode(png))
print(out, os.path.getsize(out) // 1024, "KB")
