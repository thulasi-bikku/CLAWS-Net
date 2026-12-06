"""Draw the block diagrams of the manuscript (Fig. 1: overall pipeline, Fig. 2: contrastive pre-training workflow)."""
import argparse, os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import style

HERE = os.path.dirname(os.path.abspath(__file__))
FILL = {"in": "#f3ead3", "s1": "#e2f0d9", "s2": "#fbe5d6", "s3": "#dae3f3", "s4": "#fff2cc", "out": "#ededed"}
EDGE = {"in": "#bf9000", "s1": "#548235", "s2": "#c55a11", "s3": "#2f5597", "s4": "#bf9000", "out": "#404040"}


def box(ax, x, y, w, h, key, title, lines, fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=FILL[key], ec=EDGE[key], lw=1.6))
    ax.text(x + w / 2, y + h - 0.12, title, ha="center", va="top", fontsize=fs + 1, fontweight="bold")
    yy = y + h - 0.45
    for ln in lines:
        ax.text(x + 0.12, yy, ln, ha="left", va="top", fontsize=fs)
        yy -= 0.30


def arrow(ax, p, q, rad=0.0, style_="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style_, mutation_scale=14, lw=1.5, color="k", connectionstyle=f"arc3,rad={rad}"))


def fig1(out):
    fig, ax = plt.subplots(figsize=(12, 5.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 5.6); ax.axis("off")
    box(ax, 0.1, 3.1, 2.6, 2.2, "in", "Input", ["Multi-view CT volumes", "LIDC-IDRI and LUNGx", "(axial, coronal and", "sagittal planes)"])
    box(ax, 3.3, 3.1, 3.2, 2.2, "s1", "Stage 1: Pre-processing", ["Watershed–Morphology U-Net", "lung-field segmentation", "Gaussian edge enhancement", "Bilateral filtering and", "background suppression"], 9)
    box(ax, 7.1, 3.1, 4.7, 2.2, "s2", "Stage 2: Contrastive pre-training", ["Nodule-aware cropping", "SimCLR with NT-Xent loss on", "unlabelled CT patches", "Res2Net encoder initialisation"])
    box(ax, 0.1, 0.2, 3.5, 2.2, "s3", "Stage 3: Multi-view fusion", ["Triple-view Res2Net encoder", "Cross-View Transformer", "Adaptive Weighted", "Discriminative Fusion (AWDF)"])
    box(ax, 4.3, 0.2, 3.7, 2.2, "s4", "Stage 4: Dual-head classifier", ["Malignancy head (sigmoid)", "Subtype head (softmax)", "Composite loss: focal +", "contrastive margin + λ·KL"])
    box(ax, 8.7, 0.2, 3.1, 2.2, "out", "Output", ["Benign vs. malignant", "Histological subtype", "prediction"])
    arrow(ax, (2.75, 4.2), (3.25, 4.2)); arrow(ax, (6.55, 4.2), (7.05, 4.2))
    ax.plot([9.45, 9.45, 1.85], [3.05, 2.75, 2.75], color="k", lw=1.5, solid_capstyle="butt")
    arrow(ax, (1.85, 2.75), (1.85, 2.43))
    ax.text(5.65, 2.83, "pre-trained encoder weights", fontsize=9.5, style="italic", ha="center", va="bottom")
    arrow(ax, (3.65, 1.3), (4.25, 1.3)); arrow(ax, (8.05, 1.3), (8.65, 1.3))
    return fig


def fig2(out):
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")
    items = [("in", "CT slice", ["(segmented, enhanced)"]), ("s2", "Nodule-aware\ncropping", [r"$C(I,\,R_{nodule})$"]),
             ("s1", "Two random\naugmentations", ["rotation, crop, contrast"]), ("s3", "Res2Net encoder", ["+ projection head"]),
             ("s4", "Embeddings", [r"$z_i$ and $z_i^{+}$"])]
    w, h, gap, y = 2.0, 1.4, 0.45, 2.9
    for i, (k, t, ls) in enumerate(items):
        x = 0.1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=FILL[k], ec=EDGE[k], lw=1.6))
        ax.text(x + w / 2, y + h * 0.64, t, ha="center", va="center", fontsize=10, fontweight="bold", linespacing=1.2)
        ax.text(x + w / 2, y + h * 0.18, ls[0], ha="center", va="center", fontsize=9.5)
        if i < 4: arrow(ax, (x + w + 0.03, y + h / 2), (x + w + gap - 0.03, y + h / 2))
    x4 = 0.1 + 4 * (w + gap) + w / 2
    ax.add_patch(FancyBboxPatch((3.0, 0.4), 6.0, 1.5, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec="k", lw=1.6))
    ax.text(6.0, 1.45, "NT-Xent contrastive loss", ha="center", fontsize=10.5, fontweight="bold")
    ax.text(6.0, 0.95, r"attracts positive pairs ($z_i$, $z_i^{+}$) and repels", ha="center", fontsize=9.5)
    ax.text(6.0, 0.62, "negatives within the mini-batch", ha="center", fontsize=9.5)
    arrow(ax, (x4, y - 0.03), (9.05, 1.15), rad=-0.35)
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(HERE, "out")); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); style.apply()
    for name, f in (("fig1_pipeline", fig1), ("fig2_contrastive", fig2)):
        fg = f(a.out); fg.savefig(os.path.join(a.out, name + ".png"), dpi=style.DPI, bbox_inches="tight", facecolor="white")
        fg.savefig(os.path.join(a.out, name + ".pdf"), bbox_inches="tight"); plt.close(fg)
    print("diagrams written to", a.out)
