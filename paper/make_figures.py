"""Generate publication-quality figures for the Marulho paper directly from results/*.json."""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO, "results")
FIG_DIR = os.path.join(REPO, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Clean academic styling (Okabe-Ito colorblind-safe palette)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#D55E00"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_GRAY = "#7F7F7F"
C_DARK = "#2B2B2B"


def _load(name: str) -> dict:
    with open(os.path.join(RES_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"))
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"))
    plt.close(fig)


def make_fig1_matched_head(p1: dict) -> None:
    """Figure 1: Matched-head feature hierarchy ladder on CIFAR-100 & CIFAR-10."""
    m = p1["part1_matched_head_baselines"]
    lk = p1["part3_val_locked_protocol"]["locked_test_3seed"]

    labels = [
        "RanPAC\nRandom\n(best)",
        "Coates–Ng\n1-Layer\nZCA",
        "Marulho\n5-Stage\nUnsup",
        "Marulho\n5-Stage\nDisc",
        "Marulho\nDual TTA-6\n(3-seed)",
    ]
    c100_vals = [
        max(m["cifar100"]["ranpac_random_feat_isotropic"]["acc"], m["cifar100"]["ranpac_random_feat_supervised_agop"]["acc"]) * 100,
        max(m["cifar100"]["coates_ng_1layer_isotropic"]["acc"], m["cifar100"]["coates_ng_1layer_supervised_agop"]["acc"]) * 100,
        m["cifar100"]["marulho_5stage_unsup_agop"]["acc"] * 100,
        m["cifar100"]["marulho_5stage_disc_agop"]["acc"] * 100,
        lk["cifar100"]["dual_tta6"]["mean"] * 100,
    ]
    c10_vals = [
        max(m["cifar10"]["ranpac_random_feat_isotropic"]["acc"], m["cifar10"]["ranpac_random_feat_supervised_agop"]["acc"]) * 100,
        max(m["cifar10"]["coates_ng_1layer_isotropic"]["acc"], m["cifar10"]["coates_ng_1layer_supervised_agop"]["acc"]) * 100,
        m["cifar10"]["marulho_5stage_unsup_agop"]["acc"] * 100,
        m["cifar10"]["marulho_5stage_disc_agop"]["acc"] * 100,
        lk["cifar10"]["dual_tta6"]["mean"] * 100,
    ]
    colors = [C_GRAY, C_AMBER, C_TEAL, C_BLUE, "#004C7A"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
    for ax, vals, title, ylim, err_last in [
        (axes[0], c100_vals, "CIFAR-100 (100 classes, M=16,384)", (40, 72.5), lk["cifar100"]["dual_tta6"]["std"] * 100),
        (axes[1], c10_vals, "CIFAR-10 (10 classes, M=16,384)", (68, 90.5), lk["cifar10"]["dual_tta6"]["std"] * 100),
    ]:
        x = np.arange(len(labels))
        bars = ax.bar(x, vals, color=colors, width=0.58, edgecolor="white", linewidth=0.8)
        ax.errorbar([4], [vals[4]], yerr=[err_last], fmt="none", ecolor="black", capsize=3.5, lw=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.3)
        ax.set_ylim(*ylim)
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title(title, fontweight="bold", pad=8)
        ax.grid(axis="x", visible=False)
        for i, (b, v) in enumerate(zip(bars, vals)):
            txt = f"{v:.2f}%" if i < 4 else f"{v:.2f}%\n±{err_last:.2f}"
            ax.text(b.get_x() + b.get_width() / 2, v + (0.6 if i < 4 else 0.7), txt,
                    ha="center", va="bottom", fontsize=8.2, fontweight="bold" if i >= 2 else "normal")

        delta = vals[2] - vals[1]
        ax.annotate(
            f"+{delta:.1f} pp\nhierarchy",
            xy=(1.72, vals[2] - 0.5),
            xytext=(0.75, vals[2] + (4.2 if ylim[1] < 80 else 2.8)),
            arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
            fontsize=8.2, color=C_TEAL, fontweight="bold", ha="center",
        )

    fig.tight_layout(w_pad=2.5)
    _save(fig, "fig1_matched_head_ladder")


def make_fig2_val_locked_stl10(p1: dict) -> None:
    """Figure 2: Validation sweep stability & untouched 96x96 STL-10 generalization."""
    sw = p1["part3_val_locked_protocol"]["val_sweep_cifar100"]
    stl = p1["part3_val_locked_protocol"]["untouched_stl10_96x96"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))

    # Left panel: CIFAR-100 --split val sweep (45K/5K)
    ax = axes[0]
    sw_names = [
        "Uniform,\n$\\gamma=0.50, d=0.75$\n(Locked Winner)",
        "Deep-emph.,\n$\\gamma=0.60, d=0.75$",
        "Deep-emph.,\n$\\gamma=0.45, d=0.75$\n(Old Heuristic)",
        "Deep-emph.,\n$\\gamma=0.50, d=0.50$",
    ]
    sw_vals = [x["val_acc"] * 100 for x in sw]
    order = [0, 2, 1, 3]
    sw_vals_ord = [sw_vals[i] for i in order]
    sw_colors = [C_BLUE, C_GRAY, C_AMBER, C_GRAY]
    y = np.arange(len(sw_names))
    bars = ax.barh(y, sw_vals_ord, color=sw_colors, height=0.56, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(sw_names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(59.0, 62.5)
    ax.set_xlabel("Held-Out CIFAR-100 Val Accuracy (%) [45K/5K]")
    ax.set_title("A. Design Selection on Held-Out Validation Split", fontweight="bold", pad=8)
    ax.grid(axis="y", visible=False)
    for b, v in zip(bars, sw_vals_ord):
        ax.text(v + 0.08, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold")

    # Right panel: Untouched 96x96 STL-10
    ax = axes[1]
    stl_labels = [
        "ResNet-18\n5K Labeled\n(90-ep SGD)",
        "SoftHebb\n100K+5K\n(SGD head)",
        "Marulho\nSingle\n(5K only)",
        "Marulho\nDual\n(5K only)",
        "Marulho\nDual\n(16K+5K)",
    ]
    stl_vals = [
        stl["resnet18_from_scratch_5k"]["acc"] * 100,
        76.2,
        stl["marulho_locked_5k_only"]["single_tta6"] * 100,
        stl["marulho_locked_5k_only"]["dual_tta6"] * 100,
        stl["marulho_locked_unsup16k_plus_5k"]["dual_fused_with_disc_tta6"] * 100,
    ]
    stl_cols = [C_ORANGE, C_PURPLE, C_TEAL, C_BLUE, "#004C7A"]
    x = np.arange(len(stl_labels))
    bars = ax.bar(x, stl_vals, color=stl_cols, width=0.56, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(stl_labels, fontsize=8.2)
    ax.set_ylim(71, 82.5)
    ax.set_ylabel("STL-10 Test Accuracy (%)")
    ax.set_title("B. First-Ever Run on Untouched 96×96 STL-10", fontweight="bold", pad=8)
    ax.grid(axis="x", visible=False)
    for b, v in zip(bars, stl_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    fig.tight_layout(w_pad=2.4)
    _save(fig, "fig2_val_locked_stl10")


def make_fig3_continual_crossover(p1: dict, v_abl: dict) -> None:
    """Figure 3: Split-CIFAR-100 B10 -> B25 -> B50 crossover & Base vs Unseen breakdown."""
    p2 = p1["part2_stronger_continual"]
    bases = [10, 25, 50]
    mar_cil = [
        p2["split_cifar100_b10"]["marulho_frozen_t0_unsup_48mb"]["cil_acc"] * 100,
        p2["split_cifar100_b25"]["marulho_frozen_t0_unsup_48mb"]["cil_acc"] * 100,
        p2["split_cifar100_b50"]["marulho_frozen_t0_unsup_48mb"]["cil_acc"] * 100,
    ]
    rn_cil = [
        v_abl["part5_speech35_and_continual_showdown"]["continual_split_cifar100_showdown"]["resnet18_task0_acil_analytic"]["cil_acc"] * 100,
        p2["split_cifar100_b25"]["resnet18_sup_t0_acil"]["cil_acc"] * 100,
        p2["split_cifar100_b50"]["resnet18_sup_t0_acil"]["cil_acc"] * 100,
    ]
    ssl_cil = [
        p2["split_cifar100_b10"]["resnet18_simclr_t0_acil_48mb"]["cil_acc"] * 100,
        p2["split_cifar100_b25"]["resnet18_simclr_t0_acil_48mb"]["cil_acc"] * 100,
        p2["split_cifar100_b50"]["resnet18_simclr_t0_acil_48mb"]["cil_acc"] * 100,
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Left panel: Crossover curves
    ax = axes[0]
    ax.plot(bases, mar_cil, "-o", color=C_BLUE, lw=2.3, ms=7, label="Marulho frozen_t0 (48.0 MB, 0 backprop)")
    ax.plot(bases, rn_cil, "-s", color=C_ORANGE, lw=2.3, ms=7, label="90-ep Supervised ResNet-18 + ACIL (89.0 MB)")
    ax.plot(bases, ssl_cil, "--^", color=C_GRAY, lw=1.8, ms=6.5, label="100-ep SimCLR ResNet-18 + ACIL (48.7 MB)")
    for bx, mv, rv, sv in zip(bases, mar_cil, rn_cil, ssl_cil):
        ax.text(bx, mv + (2.3 if bx != 50 else -4.2), f"{mv:.1f}%", color=C_BLUE, ha="center", fontsize=8.5, fontweight="bold")
        rv_dy = 2.4 if bx == 50 else (3.6 if bx == 10 else -4.3)
        rv_dx = -0.2 if bx == 10 else 0.0
        ax.text(bx + rv_dx, rv + rv_dy, f"{rv:.1f}%", color=C_ORANGE, ha="center", fontsize=8.5, fontweight="bold")
        ax.text(bx, sv - 4.0, f"{sv:.1f}%", color=C_GRAY, ha="center", fontsize=8.2)
    ax.set_xticks(bases)
    ax.set_xticklabels(["B10\n(5K T0 imgs)", "B25\n(12.5K T0 imgs)", "B50\n(25K T0 imgs)"])
    ax.set_xlim(6, 54)
    ax.set_ylim(18, 76)
    ax.set_ylabel("Final 100-Class CIL Accuracy (%)")
    ax.set_title("A. Split-CIFAR-100: Base-Task Size Crossover", fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.0)

    # Right panel: B50 Base T0 vs Mean Unseen Incremental Tasks T1-T5
    ax = axes[1]
    b50_mar = p2["split_cifar100_b50"]["marulho_frozen_t0_unsup_48mb"]
    b50_rn = p2["split_cifar100_b50"]["resnet18_sup_t0_acil"]
    mar_t0 = b50_mar["per_task_cil"]["T0_0_50"] * 100
    mar_new = np.mean([b50_mar["per_task_cil"][k] for k in ("T1_50_60", "T2_60_70", "T3_70_80", "T4_80_90", "T5_90_100")]) * 100
    rn_t0 = b50_rn["per_task_cil_final"][0] * 100
    rn_new = np.mean(b50_rn["per_task_cil_final"][1:]) * 100

    cats = ["Base Task T0\n(50 seen classes)", "New Tasks T1–T5\n(50 unseen classes)", "Overall CIL\n(100 classes)"]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, [mar_t0, mar_new, b50_mar["cil_acc"] * 100], width=w, color=C_BLUE, label="Marulho frozen_t0 (48.0 MB)")
    b2 = ax.bar(x + w / 2, [rn_t0, rn_new, b50_rn["cil_acc"] * 100], width=w, color=C_ORANGE, label="Supervised ResNet-18 + ACIL (89.0 MB)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, 86)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("B. Why B50 Crosses Over: Base Fit vs. Novel Transfer", fontweight="bold", pad=8)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.tight_layout(w_pad=2.4)
    _save(fig, "fig3_continual_crossover")


def make_fig4_multidomain_scale(in1k: dict) -> None:
    """Figure 4: Live 21f03a7 A100 scaling results — ImageNet-1K, Speech-35, 4-Domain CL."""
    p1 = in1k["part1_speech35_unified_disc"]
    p2 = in1k["part2_cross_domain_showdown"]
    p3 = in1k["part3_imagenet1k_dual_jl_agop"]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6))

    # Panel A: ImageNet-1K Top-1
    ax = axes[0]
    in_labels = ["Marulho\n5% Data", "SoftHebb\n(SGD head)", "Marulho\n(3,5) Full", "Marulho\n(4,6) Full", "Marulho\nDual Full"]
    in_vals = [
        p3["in1k_5pct_val"]["top1"] * 100,
        27.3,
        p3["branch_35_full_val"]["top1"] * 100,
        p3["branch_46_full_val"]["top1"] * 100,
        p3["dual_full_val"]["top1"] * 100,
    ]
    in_cols = [C_AMBER, C_PURPLE, C_TEAL, C_BLUE, "#004C7A"]
    x = np.arange(len(in_labels))
    bars = ax.bar(x, in_vals, color=in_cols, width=0.60, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(in_labels, fontsize=7.6)
    ax.set_ylim(15, 32)
    ax.set_ylabel("Official Val Top-1 (%)")
    ax.set_title("A. ImageNet-1K (1.27M, 1-Pass)", fontweight="bold", pad=8)
    ax.grid(axis="x", visible=False)
    for b, v in zip(bars, in_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Panel B: Speech Commands-35
    ax = axes[1]
    sp_labels = ["Marulho\n1D (28s)", "Marulho\n2D (63s)", "EdgeSpike\nSNN", "Marulho\nFused", "ResNet1D\n(SGD)"]
    sp_vals = [
        p1["acc_1d_disc"] * 100,
        p1["acc_2d_disc"] * 100,
        91.4,
        p1["acc_fused_55_45"] * 100,
        94.93,
    ]
    sp_cols = [C_TEAL, C_BLUE, C_PURPLE, "#004C7A", C_ORANGE]
    x = np.arange(len(sp_labels))
    bars = ax.bar(x, sp_vals, color=sp_cols, width=0.60, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(sp_labels, fontsize=7.6)
    ax.set_ylim(85, 97.5)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("B. Speech Commands-35 (84.8K)", fontweight="bold", pad=8)
    ax.grid(axis="x", visible=False)
    for b, v in zip(bars, sp_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Panel C: Balanced 4-Domain Cross-Domain CL
    ax = axes[2]
    d4_labels = ["ResNet-18\n+ACIL\n(88 MB)", "DER++-512\n(49 MB)", "DER++-2K\n(67 MB)", "Marulho\nProg\n(47 MB)", "Marulho\nFrozen T0\n(46 MB)"]
    d4_vals = [
        p2["resnet18_task0_acil_analytic"]["cil_acc"] * 100,
        62.54,
        70.71,
        p2["marulho_progressive_48mb"]["cil_acc"] * 100,
        p2["marulho_frozen_t0_46mb"]["cil_acc"] * 100,
    ]
    d4_cols = [C_ORANGE, C_GRAY, "#555555", C_TEAL, C_BLUE]
    x = np.arange(len(d4_labels))
    bars = ax.bar(x, d4_vals, color=d4_cols, width=0.60, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(d4_labels, fontsize=7.3)
    ax.set_ylim(42, 84)
    ax.set_ylabel("4-Domain CIL Accuracy (%)")
    ax.set_title("C. 4-Domain CL (Matched 4-View)", fontweight="bold", pad=8)
    ax.grid(axis="x", visible=False)
    for b, v in zip(bars, d4_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    fig.tight_layout(w_pad=1.8)
    _save(fig, "fig4_multidomain_scale")


def main() -> None:
    p1 = _load("paper1_reviewer_controls_a100.json")
    in1k = _load("imagenet1k_dual_and_4domain_a100.json")
    v_abl = _load("vision_ablations_and_acil_a100.json")
    make_fig1_matched_head(p1)
    make_fig2_val_locked_stl10(p1)
    make_fig3_continual_crossover(p1, v_abl)
    make_fig4_multidomain_scale(in1k)
    print("Generated all 4 PDF+PNG figures in", FIG_DIR)


if __name__ == "__main__":
    main()
