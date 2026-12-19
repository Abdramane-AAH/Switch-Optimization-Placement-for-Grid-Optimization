import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def plot_scaling_benchmark():
    df = pd.read_csv(RESULTS / "scaling_benchmark.csv")
    tf = pd.read_csv(RESULTS / "granularity_tradeoff.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=220)
    c_direct = "#EF4444"
    c_pipe = "#0F766E"
    c_accent = "#2563EB"
    c_gray = "#64748B"

    # --- Panel 1: Runtime Scaling (13 -> 200 nodes) ---
    ax = axes[0]
    ax.plot(df["nodes"], df["direct_time_s"], marker="s", lw=2.3, ms=6.5,
            color=c_direct, label="Direct Benders (HiGHS, 30s cap)")
    ax.plot(df["nodes"], df["pipeline_time_s"], marker="o", lw=2.6, ms=7.0,
            color=c_pipe, label="Reduce -> CE -> Benders -> Unzip")
    ax.axhline(30.0, color=c_direct, ls=":", lw=1.2, alpha=0.65)
    ax.axvline(34, color=c_gray, ls="--", lw=1.3, alpha=0.8)
    ax.text(37, 27.6, "Rossmann et al. (2026)\nmax scale (IEEE 34)",
            fontsize=8.3, color=c_gray, va="top")

    for _, r in df.iterrows():
        if r["nodes"] in (60, 100, 150, 200):
            ax.annotate(f"{r['pipeline_time_s']:.1f}s\n(-{r['compression_pct']:.0f}%)",
                        (r["nodes"], r["pipeline_time_s"]),
                        textcoords="offset points", xytext=(0, -24),
                        ha="center", fontsize=7.6, color=c_pipe, fontweight="bold")

    ax.set_title("A. Solve Runtime vs. Feeder Size", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Physical Network Size (Buses)", fontsize=10)
    ax.set_ylabel("Wall-Clock Runtime (s)", fontsize=10)
    ax.set_ylim(0, 35.5)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.3, frameon=True)

    # --- Panel 2: True Full-Network Load Shed Avoided (%) ---
    ax = axes[1]
    x = np.arange(len(df))
    w = 0.36
    bars_d = ax.bar(x - w / 2, df["direct_avoided_pct"], width=w,
                    color=c_direct, alpha=0.82, label="Direct Benders (30s cap)")
    bars_p = ax.bar(x + w / 2, df["pipeline_avoided_pct"], width=w,
                    color=c_pipe, alpha=0.92, label="Reduced + Unzipped Plan")

    for bar in bars_p:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=8.0, color=c_pipe, fontweight="bold")
    for bar in bars_d:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=7.5, color="#B91C1C")

    ax.set_title("B. True Full-Network Load Shed Avoided ($RM_N$)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Physical Network Size (Buses)", fontsize=10)
    ax.set_ylabel("Weighted Load Shed Reduction (%)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(n)}N" for n in df["nodes"]])
    ax.set_ylim(0, max(df["pipeline_avoided_pct"].max(), df["direct_avoided_pct"].max()) + 10)
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)

    # --- Panel 3: Granularity Trade-Off (N=60, Rossmann et al. Section 5) ---
    ax = axes[2]
    ax2 = ax.twinx()

    l1 = ax.plot(tf["super_nodes"], tf["runtime_s"], marker="o", lw=2.3, ms=6.8,
                 color=c_accent, label="Total Runtime (s)")
    l2 = ax2.plot(tf["super_nodes"], tf["shed_avoided_pct"], marker="D", lw=2.3, ms=6.2,
                  color="#D97706", ls="--", label="Load Shed Avoided (%)")

    # Highlight balanced workload sweet spot
    ax.axvspan(20, 38, color="#0F766E", alpha=0.09)
    ax.text(29, 39.5, "Balanced sweet spot\n(Macro + Unzipper)",
            ha="center", va="top", fontsize=8.0, color=c_pipe, fontweight="bold")

    ax.set_title("C. Contraction Granularity Trade-Off (60N)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Contracted Graph Size (Super-Nodes)", fontsize=10)
    ax.set_ylabel("Runtime (s)", fontsize=10, color=c_accent)
    ax2.set_ylabel("Load Shed Reduction (%)", fontsize=10, color="#D97706")
    ax.tick_params(axis="y", labelcolor=c_accent)
    ax2.tick_params(axis="y", labelcolor="#D97706")
    ax.set_ylim(0, 47)
    ax2.set_ylim(28, 46)
    ax.grid(True, ls="--", alpha=0.35)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="lower left", fontsize=8.2, frameon=True)

    fig.suptitle(
        "GridOptimization: Scaling Dynamic Microgrid Resilience Beyond IEEE 34 with Open-Source HiGHS",
        fontsize=13.0, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    out = ASSETS / "scaling_benchmark.png"
    fig.savefig(out, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def plot_pipeline_contraction():
    with open(RESULTS / "pipeline_snapshot.json", "r", encoding="utf-8") as f:
        snap = json.load(f)

    nodes = {n["id"]: n for n in snap["nodes"]}
    edges = snap["edges"]
    super_nodes = {sn["id"]: sn for sn in snap["super_nodes"]}
    reduced_edges = snap["reduced_edges"]
    metrics = snap["metrics"]

    G = nx.Graph()
    for nid, n in nodes.items():
        G.add_node(nid, **n)
    for e in edges:
        G.add_edge(e["source"], e["target"], **e)

    # Stable, clean radial tree layout shared between Panel 1 and Panel 3
    pos = nx.kamada_kawai_layout(G)

    # Super-node positions = centroids of their constituent physical buses
    sn_members = {}
    for nid, n in nodes.items():
        sn_members.setdefault(n["super_node"], []).append(nid)

    sn_pos = {}
    for sn_id, members in sn_members.items():
        coords = np.array([pos[m] for m in members])
        sn_pos[sn_id] = coords.mean(axis=0)

    G_red = nx.Graph()
    for sn_id, sn in super_nodes.items():
        G_red.add_node(sn_id, **sn)
    for re in reduced_edges:
        G_red.add_edge(re["source"], re["target"])

    cmap = plt.get_cmap("tab20")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=220)

    # --- Panel 1: Physical Feeder + Cross-Entropy Cut Edges ---
    ax = axes[0]
    cut_edges = [(e["source"], e["target"]) for e in edges if e["is_cut"]]
    int_edges = [(e["source"], e["target"]) for e in edges if not e["is_cut"]]

    nx.draw_networkx_edges(G, pos, edgelist=int_edges, ax=ax, edge_color="#94A3B8", width=1.4, alpha=0.8)
    nx.draw_networkx_edges(G, pos, edgelist=cut_edges, ax=ax, edge_color="#DC2626", width=2.2, style="--", alpha=0.95)

    node_colors = [
        "#0F172A" if nodes[i]["is_root"] == 1 else cmap((nodes[i]["super_node"] - 1) % 20)
        for i in G.nodes()
    ]
    node_sizes = [
        230 if nodes[i]["is_root"] == 1 else (65 + 0.55 * nodes[i]["demand_kW"])
        for i in G.nodes()
    ]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=node_sizes,
                           edgecolors="white", linewidths=0.8)
    ax.set_title(f"1. Physical Feeder ({len(nodes)} Buses)\n+ Cross-Entropy Cut Edges ({len(cut_edges)} cuts)",
                 fontsize=10.8, fontweight="bold")
    ax.axis("off")

    legend1 = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#0F172A", markersize=9, label="Substation (Root)"),
        Line2D([0], [0], color="#DC2626", lw=2.0, ls="--", label="CE Cut Edge (Inter-Zone)"),
        Line2D([0], [0], color="#94A3B8", lw=1.6, label="Contracted Intra-Zone Line"),
    ]
    ax.legend(handles=legend1, loc="lower left", fontsize=8.0, frameon=True)

    # --- Panel 2: Contracted Super-Node Graph (Stage 1 Macro Benders) ---
    ax = axes[1]
    nx.draw_networkx_edges(G_red, sn_pos, ax=ax, edge_color="#334155", width=1.9, alpha=0.85)
    sn_colors = []
    sn_sizes = []
    for sn_id in G_red.nodes():
        sn = super_nodes[sn_id]
        if sn["is_root"]:
            sn_colors.append("#0F172A")
        elif sn["bat_kW"] > 0.1 or sn["gen_kW"] > 0.1:
            sn_colors.append("#0F766E")
        else:
            sn_colors.append("#CBD5E1")
        sn_sizes.append(160 + 55 * sn["size"])

    nx.draw_networkx_nodes(G_red, sn_pos, ax=ax, node_color=sn_colors, node_size=sn_sizes,
                           edgecolors="#1E293B", linewidths=1.1)
    labels = {sn_id: f"S{sn_id}\n({super_nodes[sn_id]['size']})" for sn_id in G_red.nodes() if super_nodes[sn_id]["size"] >= 3 or super_nodes[sn_id]["is_root"]}
    nx.draw_networkx_labels(G_red, sn_pos, labels=labels, ax=ax, font_size=6.8, font_color="white", font_weight="bold")
    ax.set_title(f"2. Contracted Macro Graph ({len(super_nodes)} Super-Nodes)\n-{metrics['compression_pct']:.0f}% Topology Reduction -> HiGHS Benders",
                 fontsize=10.8, fontweight="bold")
    ax.axis("off")

    legend2 = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#0F172A", markersize=9, label="Root Super-Node"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#0F766E", markersize=9, label="Funded Super-Node (DER)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#CBD5E1", markeredgecolor="#1E293B", markersize=9, label="Unfunded Super-Node"),
    ]
    ax.legend(handles=legend2, loc="lower left", fontsize=8.0, frameon=True)

    # --- Panel 3: Final Unzipped Physical Investment Plan ---
    ax = axes[2]
    sw_edges = [(e["source"], e["target"]) for e in edges if e["sw_src"] > 0.5 or e["sw_dst"] > 0.5]
    h_edges = [(e["source"], e["target"]) for e in edges if e["hardened"] > 0.5]
    plain_edges = [(e["source"], e["target"]) for e in edges if (e["source"], e["target"]) not in set(sw_edges + h_edges)]

    nx.draw_networkx_edges(G, pos, edgelist=plain_edges, ax=ax, edge_color="#CBD5E1", width=1.3)
    nx.draw_networkx_edges(G, pos, edgelist=sw_edges, ax=ax, edge_color="#2563EB", width=2.6)
    nx.draw_networkx_edges(G, pos, edgelist=h_edges, ax=ax, edge_color="#7C3AED", width=3.0)

    p3_colors = []
    p3_sizes = []
    for i in G.nodes():
        n = nodes[i]
        if n["is_root"] == 1:
            p3_colors.append("#0F172A")
            p3_sizes.append(230)
        elif n["bat_kW"] > 0.1 and n["gen_kW"] > 0.1:
            p3_colors.append("#0D9488")
            p3_sizes.append(170)
        elif n["bat_kW"] > 0.1:
            p3_colors.append("#16A34A")
            p3_sizes.append(150)
        elif n["gen_kW"] > 0.1:
            p3_colors.append("#EA580C")
            p3_sizes.append(150)
        elif n["pv_kW"] > 0.1:
            p3_colors.append("#EAB308")
            p3_sizes.append(115)
        else:
            p3_colors.append("#E2E8F0")
            p3_sizes.append(65)

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=p3_colors, node_size=p3_sizes,
                           edgecolors="#334155", linewidths=0.7)
    ax.set_title(
        f"3. Unzipped Physical Plan (Evaluated on Full RM_N)\n"
        f"-{metrics['shed_avoided_pct']:.1f}% Load Shed ({len(sw_edges)} Switched Lines)",
        fontsize=10.8, fontweight="bold"
    )
    ax.axis("off")

    legend3 = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#16A34A", markersize=8.5, label="Battery Installed"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#EA580C", markersize=8.5, label="Generator Installed"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#EAB308", markersize=8.5, label="Solar PV Installed"),
        Line2D([0], [0], color="#2563EB", lw=2.6, label="Switch Installed"),
        Line2D([0], [0], color="#7C3AED", lw=2.8, label="Hardened Line"),
    ]
    ax.legend(handles=legend3, loc="lower left", fontsize=7.8, frameon=True)

    fig.suptitle(
        "Three-Stage Microgrid Optimization Pipeline: Graph Contraction -> Benders -> Hierarchical Unzipper",
        fontsize=12.8, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    out = ASSETS / "graph_contraction_pipeline.png"
    fig.savefig(out, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_scaling_benchmark()
    plot_pipeline_contraction()