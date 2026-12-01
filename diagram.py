"""The article's descriptor figure, but drawn on a real slice of our cloud at true scale:
six regions centred on a sample point + the same six regions chained toward the sun."""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

import cloud
import kernels as K
from common import OUT, sun_dir

sdf, dens = cloud.bake()
nx, ny, nz = cloud.DIMS
k = nz // 2                                    # slice z = 0 (x-y plane)
sl = dens[:, :, k].float().cpu().numpy().T     # (y, x)
ext = [cloud.ORIGIN[0], cloud.ORIGIN[0] + nx * cloud.V0, cloud.ORIGIN[1], cloud.ORIGIN[1] + ny * cloud.V0]

sun = sun_dir(30, 90)                          # sun up and to the right, in the slice plane
p = np.array([-150.0, 230.0])                  # sample point (x, y), inside the cloud

fig, ax = plt.subplots(figsize=(13, 7), dpi=130)
fig.patch.set_facecolor("#0b0f12")
ax.set_facecolor("#8fa6c6")
ax.imshow(sl, origin="lower", extent=ext, cmap="Greys_r", vmin=-0.6, vmax=1.0, alpha=1.0)
ax.imshow(np.ma.masked_where(sl > 0.01, sl), origin="lower", extent=ext, cmap="Blues", alpha=0.0)

cols = plt.cm.viridis(np.linspace(0.15, 0.95, 6))
for i, r in enumerate(K.RADII):
    ax.add_patch(Circle(p, r / 2, fill=False, lw=1.6, ec="#ffcf5a", alpha=0.95))
    c = p + np.array([sun[0], sun[1]]) * K.SUN_OFFSET * r
    ax.add_patch(Rectangle(c - r / 2, r, r, fill=False, lw=1.8, ec=cols[i]))
    ax.add_patch(Circle(c, r / 2, fill=True, fc=cols[i], alpha=0.18))
ax.plot(*p, "o", color="#ffcf5a", ms=5)
end = p + np.array([sun[0], sun[1]]) * 520
ax.annotate("", xy=end, xytext=p, arrowprops=dict(arrowstyle="->", color="white", lw=1.2, ls="--"))
ax.text(*(end + [10, 10]), "toward the sun", color="white", fontsize=11)
ax.text(p[0] - 330, p[1] - 160, "6 / 12 / 24 / 48 / 96 / 192 m\nmean density around the point  [0:6)",
        color="#ffcf5a", fontsize=11)
ax.text(p[0] + 120, p[1] + 330, "the same chain, toward the sun  [6:12)\ndominant predictor",
        color="#b8f0a0", fontsize=11)
ax.set_xlim(-800, 800)
ax.set_ylim(-20, 780)
ax.set_aspect("equal")
ax.set_xlabel("x (m)", color="w"); ax.set_ylabel("height (m)", color="w")
ax.tick_params(colors="w")
ax.set_title("The 13 inputs at true scale on a slice through the cloud (z = 0). "
             "Probe k: one mip fetch of size r_k, centred at p + sun * 1.5 r_k",
             color="w", fontsize=11)
out = os.path.join(OUT, "inputs_diagram_slice.png")
plt.savefig(out, bbox_inches="tight", facecolor=fig.get_facecolor())
print(out)
