"""Generate publication-grade Model Architecture Block Diagram (300 DPI PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_PATH = Path("model_architecture_diagram.png")


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = "#DCE8F7",
    ec: str = "#4A6FA5",
    lw: float = 1.5,
    fontsize: int = 9.5,
    subsize: int = 7.8,
    bold: bool = True,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.63,
            title,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color="#1B2430",
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=subsize,
            color="#364152",
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color="#1B2430",
            zorder=4,
        )


def draw_dashed_group(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str = "",
    ec: str = "#6B7280",
    fc: str = "none",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.08,rounding_size=0.16",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.2,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(box)
    if label:
        ax.text(
            x + w / 2,
            y + h + 0.14,
            label,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#374151",
            zorder=4,
        )


def draw_prob_stack(
    ax,
    x: float,
    y: float,
    title: str,
    vals: tuple[str, str, str],
) -> None:
    draw_dashed_group(ax, x, y, 1.18, 1.55, ec="#0F766E", fc="#F0FDFA")
    colors = ("#DDD6FE", "#FDE68A", "#BAE6FD")
    labels = ("Against", "Favour", "Neutral")
    for idx, (val, col, lbl) in enumerate(zip(vals, colors, labels)):
        by = y + 1.07 - idx * 0.47
        rect = FancyBboxPatch(
            (x + 0.12, by),
            0.94,
            0.34,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=col,
            edgecolor="#475569",
            linewidth=0.9,
            zorder=3,
        )
        ax.add_patch(rect)
        ax.text(
            x + 0.59,
            by + 0.17,
            f"{lbl}: {val}",
            ha="center",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color="#1E293B",
            zorder=4,
        )
    ax.text(
        x + 0.59,
        y - 0.18,
        title,
        ha="center",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color="#0F172A",
    )


def arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#334155",
    lw: float = 1.4,
    rad: float = 0.0,
    style: str = "-|>",
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        mutation_scale=12,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=2,
    )
    ax.add_patch(arr)


def main() -> None:
    fig, ax = plt.subplots(figsize=(15.5, 8.2), dpi=300)
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 8.6)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Title
    ax.text(
        8.0,
        8.32,
        "Proposed Multi-Layer Bilingual Architecture for Indic Climate Stance Detection",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
    )

    # 1. Input & Data Preprocessing
    draw_box(
        ax, 0.25, 4.35, 1.75, 1.35,
        "Input Text",
        "Hindi (Devanagari)\n& Bengali (Indic)",
        fc="#E2E8F0", ec="#475569",
    )
    draw_box(
        ax, 2.40, 4.15, 1.95, 1.75,
        "DP",
        "Unicode NFC + Dedup\nUnion-Find Group Split\nSoft Labels (w_syn=0.45)",
        fc="#DCE8F7", ec="#3B82F6", fontsize=11, subsize=7.4,
    )
    arrow(ax, 2.00, 5.02, 2.40, 5.02)

    # 2. Layer 2: Base Transformers + Soft Ensemble (Top Branch)
    draw_dashed_group(ax, 4.85, 5.15, 5.40, 2.55, label="Layer 2: Base Bidirectional Encoders & Soft Ensemble", ec="#3B82F6", fc="#F8FAFC")
    draw_box(
        ax, 5.05, 6.55, 2.25, 0.90,
        "IndicBERTv2",
        "12L Indic Encoder (lr=3e-5)",
        fc="#DBEAFE", ec="#2563EB",
    )
    draw_box(
        ax, 5.05, 5.35, 2.25, 0.90,
        "XLM-R-Base",
        "12L Multilingual (lr=2e-5)",
        fc="#DBEAFE", ec="#2563EB",
    )
    draw_box(
        ax, 7.80, 5.85, 2.20, 1.05,
        "SE (Soft Ensemble)",
        "0.60 Indic + 0.40 XLM-R\n(Test F1: 0.7795)",
        fc="#BFDBFE", ec="#1D4ED8",
    )
    arrow(ax, 4.35, 5.35, 5.05, 7.00, rad=-0.08)
    arrow(ax, 4.35, 5.20, 5.05, 5.80)
    arrow(ax, 7.30, 7.00, 7.80, 6.52)
    arrow(ax, 7.30, 5.80, 7.80, 6.20)

    # S_m (Layer 2 probs)
    draw_prob_stack(ax, 10.65, 5.65, r"$P_{L2}$ (Soft Ens)", ("0.77", "0.79", "0.77"))
    arrow(ax, 10.00, 6.38, 10.65, 6.42)

    # 3. Layer 2+: Upgraded Transformer + Hard Negatives (Middle Branch)
    draw_dashed_group(ax, 4.85, 2.65, 5.40, 1.85, label="Layer 2+: Upgraded Encoder with Hard-Negative Mining", ec="#D97706", fc="#FFFBEB")
    draw_box(
        ax, 5.05, 3.00, 1.95, 1.15,
        "HNM",
        "518 Hard (1.75x)\n1,042 Borderline (1.35x)",
        fc="#FDE68A", ec="#D97706", fontsize=10.5, subsize=7.3,
    )
    draw_box(
        ax, 7.45, 2.95, 2.55, 1.25,
        "XLM-RoBERTa-Large",
        "QKV LoRA (r=16, 0.61%)\nBilingual + Label Smooth",
        fc="#FED7AA", ec="#C2410C",
    )
    arrow(ax, 4.35, 4.70, 5.05, 3.60, rad=0.08)
    arrow(ax, 8.90, 5.85, 6.02, 4.15, color="#B45309", rad=-0.12)  # Layer 2 errors -> HNM
    arrow(ax, 7.00, 3.58, 7.45, 3.58)

    # S_r (Layer 2+ probs)
    draw_prob_stack(ax, 10.65, 2.85, r"$P_{L2+}$ (XLM-R-L)", ("0.76", "0.76", "0.74"))
    arrow(ax, 10.00, 3.58, 10.65, 3.62)

    # 4. Reference / Comparison Layers (Bottom Box)
    draw_dashed_group(ax, 0.25, 1.15, 4.10, 2.25, label="Comparison Layers (Baseline & QLoRA LLM)", ec="#9333EA", fc="#FAF5FF")
    draw_box(
        ax, 0.45, 2.35, 3.70, 0.85,
        "Layer 1: Word2Vec + Linear SVM",
        "200d Skip-Gram + IDF Pooling (Test F1: 0.6097)",
        fc="#E0E7FF", ec="#4F46E5", fontsize=9.0, subsize=7.2,
    )
    draw_box(
        ax, 0.45, 1.32, 3.70, 0.85,
        "Layer 3: Qwen2.5-1.5B QLoRA",
        "4-bit NF4 Causal LM, 1.18% LoRA (Test F1: 0.6760)",
        fc="#FCE7F3", ec="#BE185D", fontsize=9.0, subsize=7.2,
    )
    arrow(ax, 3.35, 4.15, 2.30, 3.40, color="#6B21A8", rad=0.10)

    # 5. Final Production Ensemble Fusion (Right)
    draw_box(
        ax, 12.35, 4.25, 1.55, 1.45,
        "FPE",
        "Val-Tuned Fusion\n0.60 P_L2 + 0.40 P_L2+\n(tau = 0.00)",
        fc="#FECDD3", ec="#E11D48", fontsize=11, subsize=7.2,
    )
    arrow(ax, 11.83, 6.42, 13.12, 5.70, rad=-0.10)
    arrow(ax, 11.83, 3.62, 13.12, 4.25, rad=0.10)

    draw_prob_stack(ax, 14.40, 4.20, r"Final $S$ (F1: 0.7803)", ("0.79", "0.79", "0.77"))
    arrow(ax, 13.90, 4.98, 14.40, 4.98)

    # 6. Legend (Bottom Right)
    legend_items = [
        ("DP", "Data Preprocessing & Leakage-Free Split", "#DCE8F7", "#3B82F6"),
        ("SE", "Soft Ensemble (IndicBERTv2 + XLM-R-Base)", "#BFDBFE", "#1D4ED8"),
        ("HNM", "Hard-Negative Mining from Layer 2", "#FDE68A", "#D97706"),
        ("FPE", "Final Production Ensemble Fusion", "#FECDD3", "#E11D48"),
    ]
    lx_start = 4.85
    ly_row1 = 1.65
    ly_row2 = 0.85
    for i, (code, desc, fc, ec) in enumerate(legend_items):
        col = i % 2
        row = i // 2
        bx = lx_start + col * 5.40
        by = ly_row1 if row == 0 else ly_row2
        draw_box(ax, bx, by, 0.90, 0.55, code, fc=fc, ec=ec, fontsize=9.5)
        ax.text(
            bx + 1.05,
            by + 0.275,
            desc,
            ha="left",
            va="center",
            fontsize=8.8,
            color="#1E293B",
        )

    plt.tight_layout(pad=0.3)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved diagram to {OUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
