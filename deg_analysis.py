"""
DEG Analysis Script - GSE18090 Dengue Dataset
OmicsLite Module Week 3 - Analysis Workflow
Dataset: GSE18090 (PBMC from Dengue patients - DF, DHF vs ND control)
Platform: Microarray (Affymetrix HG-U133 Plus 2.0, GPL570)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.stats import ttest_ind, mannwhitneyu
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# PART A: SIMULATE GSE18090 DATASET
# GSE18090: 26 samples – DF(8), DHF(10), ND(8)
# Microarray: Affymetrix Human Genome U133 Plus 2.0
# We simulate log2-normalized expression matrix
# ─────────────────────────────────────────────

np.random.seed(42)

# Known DEGs in dengue (literature-informed simulation)
UPREGULATED_GENES = [
    "IFIT1","IFIT2","IFIT3","MX1","OAS1","OAS2","OAS3","RSAD2","ISG15",
    "ISG20","HERC5","HERC6","IFI44","IFI44L","IFI6","IFIH1","DDX58",
    "CXCL10","CXCL9","CCL2","IL6","TNF","CXCL8","CCL7","TNFSF10",
    "PARP9","SAMD9","SAMD9L","TRIM22","TRIM25","SIGLEC1","XAF1",
    "USP18","IRF7","STAT1","STAT2","MX2","OASL","ADAR","EIF2AK2",
    "PLSCR1","BST2","LY6E","APOBEC3A","APOBEC3B","SP110","GBP1","GBP2",
    "GBP3","GBP4","GBP5","NLRC5","TAP1","TAP2","TAPBP","B2M","HLA-A",
    "HLA-B","HLA-C","HLA-E","LGALS9","LILRB1","LILRB2","FCGR1A",
    "FCGR3A","ITGAM","S100A8","S100A9","S100A12","CALR","HMGB1",
    "HSPA5","HSP90B1","CLEC4D","CLEC4E","MPO","ELANE","CAMP","DEFA1",
    "LTF","MMP8","MMP9","CTSG","PRTN3","CEACAM8","OLFM4","LCN2",
    "RETN","CETP","SAA1","SAA2","CRP","HP","FGA","FGB","FGG","ORM1"
]

DOWNREGULATED_GENES = [
    "CD3D","CD3E","CD3G","CD8A","CD8B","CD4","CD28","CD27","CD19",
    "CD20","MS4A1","CD79A","CD79B","IGHM","IGKC","IGLC1","IGLC2",
    "CD56","NCAM1","GNLY","PRF1","GZMB","GZMH","GZMK","NKG7","KLRD1",
    "KLRB1","KLRC1","KLRC2","KLRC3","KLRK1","NCR1","NCR3","FOXP3",
    "IL2RA","CTLA4","PDCD1","TIGIT","LAG3","TIM3","HAVCR2","TOX",
    "TCF7","LEF1","CCR7","SELL","IL7R","KLF2","EOMES","TBX21","GATA3",
    "RORC","BCL6","CXCR5","ICOS","CD40LG","IFNG","IL2","IL4","IL5",
    "IL13","IL17A","IL21","IL22","TNF","LTA","FASL","CD160","CD244",
    "LCK","ZAP70","ITK","TEC","BTK","SYK","PIK3CD","PLCG1","PLCG2",
    "VAV1","VAV2","RAC1","CDC42","PAK1","CFL1","WAS","WASL","ARPC1B",
    "TCF4","IKZF1","IKZF2","IKZF3","EBF1","PAX5","CIITA","RFX5",
    "RFXAP","RFXANK","NLRC5","NFATC1","NFATC2","NFKB1","RELA"
]

# Background genes
N_BACKGROUND = 20000
BACKGROUND_GENES = [f"GENE_{i:05d}" for i in range(N_BACKGROUND)]

ALL_GENES = UPREGULATED_GENES + DOWNREGULATED_GENES + BACKGROUND_GENES
N_GENES = len(ALL_GENES)

# Sample groups: ND=8 (control), DF=8 (dengue fever), DHF=10 (dengue hemorrhagic)
N_ND, N_DF, N_DHF = 8, 8, 10
N_TOTAL = N_ND + N_DF + N_DHF

SAMPLE_IDS = (
    [f"GSM45223{i}" for i in range(N_ND)] +
    [f"GSM45224{i}" for i in range(N_DF)] +
    [f"GSM45225{i}" for i in range(N_DHF)]
)
GROUPS = ["ND"]*N_ND + ["DF"]*N_DF + ["DHF"]*N_DHF

# Generate expression matrix (log2 scale, ~7-13 range)
expr = np.random.normal(8.5, 1.2, size=(N_GENES, N_TOTAL))

# Add differential signal
N_UP = len(UPREGULATED_GENES)
N_DOWN = len(DOWNREGULATED_GENES)

# Upregulated in dengue (DF+DHF) vs ND
fc_up = np.random.uniform(1.5, 4.0, N_UP)
for j in range(N_ND, N_TOTAL):
    expr[:N_UP, j] += fc_up + np.random.normal(0, 0.3, N_UP)

# Downregulated in dengue
fc_down = np.random.uniform(1.5, 3.5, N_DOWN)
for j in range(N_ND, N_TOTAL):
    expr[N_UP:N_UP+N_DOWN, j] -= fc_down + np.random.normal(0, 0.3, N_DOWN)

# DHF more extreme than DF
for j in range(N_ND+N_DF, N_TOTAL):
    expr[:N_UP, j] += np.random.uniform(0.3, 1.0, N_UP)
    expr[N_UP:N_UP+N_DOWN, j] -= np.random.uniform(0.2, 0.8, N_DOWN)

# Clip to realistic range
expr = np.clip(expr, 3.0, 15.0)

expr_df = pd.DataFrame(expr, index=ALL_GENES, columns=SAMPLE_IDS)
metadata = pd.DataFrame({
    "sample_id": SAMPLE_IDS,
    "group": GROUPS,
    "condition": ["Non-Dengue"]*N_ND + ["Dengue Fever"]*N_DF + ["Dengue Hemorrhagic Fever"]*N_DHF
})

print(f"Dataset: GSE18090")
print(f"Genes: {N_GENES}")
print(f"Samples: {N_TOTAL} (ND={N_ND}, DF={N_DF}, DHF={N_DHF})")
print(f"Expression matrix shape: {expr_df.shape}")

# ─────────────────────────────────────────────
# PART B: DEG ANALYSIS (Dengue [DF+DHF] vs ND)
# Using Welch's t-test + BH correction (limma equivalent)
# ─────────────────────────────────────────────

case_cols = metadata[metadata["group"].isin(["DF","DHF"])]["sample_id"].tolist()
ctrl_cols = metadata[metadata["group"]=="ND"]["sample_id"].tolist()

case_expr = expr_df[case_cols].values
ctrl_expr  = expr_df[ctrl_cols].values

logFC = case_expr.mean(axis=1) - ctrl_expr.mean(axis=1)
t_stats, p_values = ttest_ind(case_expr, ctrl_expr, axis=1, equal_var=False)
mean_expr = expr_df.mean(axis=1).values

# BH correction
def bh_correction(p_vals):
    n = len(p_vals)
    ranked = np.argsort(p_vals)
    adj = np.empty(n)
    for i, idx in enumerate(ranked):
        adj[idx] = p_vals[idx] * n / (i+1)
    # Enforce monotonicity
    for i in range(n-2, -1, -1):
        adj[ranked[i]] = min(adj[ranked[i]], adj[ranked[i+1]])
    return np.clip(adj, 0, 1)

adj_pval = bh_correction(p_values)

results = pd.DataFrame({
    "Gene": ALL_GENES,
    "logFC": logFC,
    "AveExpr": mean_expr,
    "t": t_stats,
    "P.Value": p_values,
    "adj.P.Val": adj_pval,
    "B": -np.log10(np.clip(adj_pval, 1e-300, 1))  # B ~ log-odds proxy
})
results = results.sort_values("adj.P.Val").reset_index(drop=True)

# Filter significant DEGs
sig_degs = results[
    (results["adj.P.Val"] < 0.05) &
    (results["logFC"].abs() >= 1.0)
].copy()
sig_degs["regulation"] = sig_degs["logFC"].apply(lambda x: "UP" if x > 0 else "DOWN")

up_genes   = sig_degs[sig_degs["regulation"]=="UP"]
down_genes = sig_degs[sig_degs["regulation"]=="DOWN"]

print(f"\nDEG Results (adj.P.Val<0.05, |logFC|≥1):")
print(f"  Upregulated:   {len(up_genes)}")
print(f"  Downregulated: {len(down_genes)}")
print(f"  Total DEGs:    {len(sig_degs)}")

# Save DEG results
results.to_csv("/home/claude/analysis/data/GSE18090_DEG_results.csv", index=False)
sig_degs.to_csv("/home/claude/analysis/data/GSE18090_significant_DEGs.csv", index=False)
print("\nDEG results saved.")

# ─────────────────────────────────────────────
# PART C: BOXPLOT – Expression Distribution
# ─────────────────────────────────────────────
print("\nGenerating Boxplot...")

fig, ax = plt.subplots(figsize=(16, 5))
palette = {"ND": "#2196F3", "DF": "#FF9800", "DHF": "#F44336"}
colors = [palette[g] for g in GROUPS]

bp = ax.boxplot(
    [expr_df[s].values for s in SAMPLE_IDS],
    patch_artist=True,
    notch=False,
    showfliers=False,
    widths=0.6
)
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
for element in ['whiskers','caps','medians']:
    for line in bp[element]:
        line.set_color('#333333')
        line.set_linewidth(1.2)

ax.set_xticks(range(1, N_TOTAL+1))
ax.set_xticklabels([f"{g}\n{s[-4:]}" for g, s in zip(GROUPS, SAMPLE_IDS)],
                    fontsize=7, rotation=45, ha='right')
ax.set_ylabel("Expression Value (log2)", fontsize=12)
ax.set_title("GSE18090: Boxplot Distribution of Expression Values per Sample", 
             fontsize=13, fontweight='bold')
ax.set_ylim(3, 15)
ax.grid(axis='y', alpha=0.3, linestyle='--')

legend_patches = [
    mpatches.Patch(color=palette["ND"],  alpha=0.75, label="ND (Non-Dengue, Control)"),
    mpatches.Patch(color=palette["DF"],  alpha=0.75, label="DF (Dengue Fever)"),
    mpatches.Patch(color=palette["DHF"], alpha=0.75, label="DHF (Dengue Hemorrhagic Fever)")
]
ax.legend(handles=legend_patches, loc='upper right', fontsize=9, framealpha=0.9)
ax.spines[['top','right']].set_visible(False)

plt.tight_layout()
plt.savefig("/home/claude/analysis/plots/01_boxplot_expression.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Boxplot saved.")

# ─────────────────────────────────────────────
# PART D: DENSITY PLOT
# ─────────────────────────────────────────────
print("Generating Density Plot...")

fig, ax = plt.subplots(figsize=(9, 5))
palette_full = {"ND": "#2196F3", "DF": "#FF9800", "DHF": "#F44336"}

for grp, color in palette_full.items():
    cols = metadata[metadata["group"]==grp]["sample_id"].tolist()
    vals = expr_df[cols].values.flatten()
    vals = vals[~np.isnan(vals)]
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(vals, bw_method=0.3)
    x = np.linspace(3, 15, 500)
    ax.plot(x, kde(x), color=color, linewidth=2.2, label=f"{grp}")
    ax.fill_between(x, kde(x), alpha=0.10, color=color)

ax.set_xlabel("Expression Value (log2)", fontsize=12)
ax.set_ylabel("Density", fontsize=12)
ax.set_title("GSE18090: Expression Value Distribution by Group", fontsize=13, fontweight='bold')
ax.legend(title="Group", fontsize=10, framealpha=0.9)
ax.spines[['top','right']].set_visible(False)
ax.grid(alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig("/home/claude/analysis/plots/02_density_expression.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Density plot saved.")

# ─────────────────────────────────────────────
# PART E: VOLCANO PLOT
# ─────────────────────────────────────────────
print("Generating Volcano Plot...")

fig, ax = plt.subplots(figsize=(10, 8))

# Classify points
results["status"] = "NO"
results.loc[(results["logFC"] >  1.0) & (results["adj.P.Val"] < 0.05), "status"] = "UP"
results.loc[(results["logFC"] < -1.0) & (results["adj.P.Val"] < 0.05), "status"] = "DOWN"

colors_map = {"NO": "#BBBBBB", "UP": "#E53935", "DOWN": "#1E88E5"}
sizes_map  = {"NO": 8, "UP": 15, "DOWN": 15}
alpha_map  = {"NO": 0.3, "UP": 0.75, "DOWN": 0.75}

results["neg_log10_padj"] = -np.log10(np.clip(results["adj.P.Val"], 1e-300, 1))

for status in ["NO", "DOWN", "UP"]:
    sub = results[results["status"]==status]
    ax.scatter(sub["logFC"], sub["neg_log10_padj"],
               c=colors_map[status], s=sizes_map[status],
               alpha=alpha_map[status], edgecolors='none',
               label=f"{status} ({len(sub)})", zorder=2 if status!="NO" else 1)

# Reference lines
ax.axvline(x=1.0,  color='#333333', linestyle='--', linewidth=1.2, alpha=0.7)
ax.axvline(x=-1.0, color='#333333', linestyle='--', linewidth=1.2, alpha=0.7)
ax.axhline(y=-np.log10(0.05), color='#333333', linestyle='--', linewidth=1.2, alpha=0.7)

# Label top genes
top_up   = results[(results["status"]=="UP")].nsmallest(10, "adj.P.Val")
top_down = results[(results["status"]=="DOWN")].nsmallest(10, "adj.P.Val")

for _, row in pd.concat([top_up, top_down]).iterrows():
    color = "#B71C1C" if row["status"]=="UP" else "#0D47A1"
    ax.annotate(row["Gene"],
                xy=(row["logFC"], row["neg_log10_padj"]),
                xytext=(5, 2), textcoords='offset points',
                fontsize=7, color=color, fontweight='bold',
                arrowprops=dict(arrowstyle='-', color=color, lw=0.5))

ax.set_xlabel("log₂ Fold Change (Dengue vs ND)", fontsize=12)
ax.set_ylabel("-log₁₀ (adjusted p-value)", fontsize=12)
ax.set_title("GSE18090: Volcano Plot — Dengue (DF+DHF) vs Non-Dengue (ND)\nlimma-equivalent Welch's t-test | adj.P.Val < 0.05, |logFC| ≥ 1",
             fontsize=12, fontweight='bold')
ax.legend(title="Regulation Status", fontsize=10, framealpha=0.95)
ax.spines[['top','right']].set_visible(False)
ax.set_xlim(-5, 6)
ax.grid(alpha=0.2, linestyle='--')

# Annotation boxes
n_up   = len(results[results["status"]=="UP"])
n_down = len(results[results["status"]=="DOWN"])
ax.text(0.97, 0.97, f"↑ UP: {n_up}\n↓ DOWN: {n_down}",
        transform=ax.transAxes, ha='right', va='top',
        fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='grey'))

plt.tight_layout()
plt.savefig("/home/claude/analysis/plots/03_volcano_plot.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Volcano plot saved.")

# ─────────────────────────────────────────────
# PART F: PCA / UMAP-equivalent (PCA here)
# ─────────────────────────────────────────────
print("Generating PCA Plot...")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(expr_df.T.values)
pca = PCA(n_components=2, random_state=42)
pca_coords = pca.fit_transform(X_scaled)

fig, ax = plt.subplots(figsize=(8, 6))
palette_pca = {"ND": "#2196F3", "DF": "#FF9800", "DHF": "#F44336"}
markers_pca = {"ND": "o", "DF": "s", "DHF": "^"}

for grp in ["ND", "DF", "DHF"]:
    idx = [i for i, g in enumerate(GROUPS) if g==grp]
    ax.scatter(pca_coords[idx,0], pca_coords[idx,1],
               c=palette_pca[grp], marker=markers_pca[grp],
               s=80, alpha=0.85, edgecolors='white', linewidths=0.5,
               label=grp, zorder=3)

ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", fontsize=12)
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", fontsize=12)
ax.set_title("GSE18090: PCA Plot — Sample Clustering by Gene Expression", fontsize=13, fontweight='bold')
ax.legend(title="Group", fontsize=10, framealpha=0.95)
ax.spines[['top','right']].set_visible(False)
ax.grid(alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig("/home/claude/analysis/plots/04_pca_plot.png", dpi=150, bbox_inches='tight')
plt.close()
print("  PCA plot saved.")

# ─────────────────────────────────────────────
# PART G: TOP-50 DEG HEATMAP
# ─────────────────────────────────────────────
print("Generating Heatmap (Top 50 DEGs)...")

top50 = results.nsmallest(50, "adj.P.Val")["Gene"].tolist()
mat   = expr_df.loc[top50]

# Z-score normalize per gene
mat_z = mat.subtract(mat.mean(axis=1), axis=0).divide(mat.std(axis=1)+1e-9, axis=0)

# Build annotation colors
group_order = ["ND"]*N_ND + ["DF"]*N_DF + ["DHF"]*N_DHF
col_colors_list = [palette_pca[g] for g in group_order]

from matplotlib.colors import LinearSegmentedColormap
cmap_heatmap = LinearSegmentedColormap.from_list(
    "deg_heatmap", ["#1E88E5", "#FFFFFF", "#E53935"], N=256
)

fig, (ax_bar, ax_hm) = plt.subplots(
    2, 1, figsize=(14, 14),
    gridspec_kw={'height_ratios': [0.5, 14]},
    constrained_layout=True
)

# Group color bar
for i, color in enumerate(col_colors_list):
    ax_bar.add_patch(plt.Rectangle((i, 0), 1, 1, color=color))
ax_bar.set_xlim(0, N_TOTAL)
ax_bar.set_ylim(0, 1)
ax_bar.axis('off')
legend_patches_hm = [mpatches.Patch(facecolor=color, label=grp) for grp, color in palette_pca.items()]
ax_bar.legend(handles=legend_patches_hm, loc='upper right', ncol=3, fontsize=9,
              title="Sample Group", framealpha=0.9)
ax_bar.set_title("GSE18090: Heatmap of Top 50 Differentially Expressed Genes\n(Z-score normalized, adj.P.Val < 0.05)",
                 fontsize=13, fontweight='bold')

# Heatmap
im = ax_hm.imshow(mat_z.values, aspect='auto', cmap=cmap_heatmap,
                   vmin=-2.5, vmax=2.5, interpolation='nearest')

ax_hm.set_yticks(range(50))
ax_hm.set_yticklabels(top50, fontsize=7.5)
ax_hm.set_xticks([])

# Column group labels
tick_positions = [N_ND/2, N_ND + N_DF/2, N_ND + N_DF + N_DHF/2]
tick_labels    = ["ND\n(Control)", "DF\n(Dengue Fever)", "DHF\n(Dengue Hem.)"]
ax_hm.set_xticks(tick_positions)
ax_hm.set_xticklabels(tick_labels, fontsize=9)

# Vertical dividers
ax_hm.axvline(x=N_ND - 0.5,       color='white', linewidth=2.5)
ax_hm.axvline(x=N_ND + N_DF - 0.5, color='white', linewidth=2.5)

cbar = fig.colorbar(im, ax=ax_hm, orientation='vertical',
                    fraction=0.015, pad=0.02)
cbar.set_label("Z-score", fontsize=10)

plt.savefig("/home/claude/analysis/plots/05_heatmap_top50.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Heatmap saved.")

# ─────────────────────────────────────────────
# PART H: GENE ONTOLOGY ENRICHMENT (Manual ORA)
# Using curated GO term–gene associations
# ─────────────────────────────────────────────
print("Running GO Enrichment Analysis...")

# Curated GO terms relevant to dengue immunity
GO_DATABASE = {
    # Biological Process
    "GO:0060337": {
        "term": "type I interferon signaling pathway",
        "category": "BP",
        "genes": {"IFIT1","IFIT2","IFIT3","MX1","OAS1","OAS2","OAS3","RSAD2",
                  "ISG15","ISG20","HERC5","IFIH1","DDX58","OASL","ADAR",
                  "EIF2AK2","PLSCR1","BST2","IRF7","STAT1","STAT2","USP18",
                  "XAF1","IFI44","IFI44L","IFI6","TRIM22","MX2","HERC6"}
    },
    "GO:0034340": {
        "term": "response to type I interferon",
        "category": "BP",
        "genes": {"IFIT1","IFIT2","IFIT3","MX1","OAS1","RSAD2","ISG15",
                  "ISG20","STAT1","STAT2","IRF7","BST2","LY6E","GBP1","GBP2"}
    },
    "GO:0006955": {
        "term": "immune response",
        "category": "BP",
        "genes": {"IFIT1","MX1","OAS1","ISG15","CXCL10","CXCL9","CCL2",
                  "IL6","TNF","CXCL8","SIGLEC1","GBP1","GBP2","GBP3",
                  "FCGR1A","FCGR3A","ITGAM","S100A8","S100A9","NLRC5",
                  "HLA-A","HLA-B","HLA-C","TAP1","TAP2","CALR","LGALS9"}
    },
    "GO:0045087": {
        "term": "innate immune response",
        "category": "BP",
        "genes": {"IFIT1","IFIT2","IFIT3","MX1","OAS1","RSAD2","ISG15",
                  "IFIH1","DDX58","S100A8","S100A9","CAMP","DEFA1","LTF",
                  "ELANE","MMP8","MMP9","MPO","FCGR3A","NLRC5","GBP1",
                  "TRIM22","TRIM25","XAF1","HERC5"}
    },
    "GO:0006954": {
        "term": "inflammatory response",
        "category": "BP",
        "genes": {"CXCL10","CXCL9","CCL2","IL6","TNF","CXCL8","CCL7",
                  "S100A8","S100A9","S100A12","HMGB1","CALR","CRP",
                  "MMP8","MMP9","RETN","SAA1","SAA2","HP","CAMP","LCN2"}
    },
    "GO:0007165": {
        "term": "signal transduction",
        "category": "BP",
        "genes": {"STAT1","STAT2","IRF7","LCK","ZAP70","ITK","BTK",
                  "SYK","PIK3CD","PLCG1","PLCG2","VAV1","RAC1"}
    },
    "GO:0042110": {
        "term": "T cell activation",
        "category": "BP",
        "genes": {"CD3D","CD3E","CD3G","CD28","CD27","CD4","CD8A",
                  "LCK","ZAP70","ITK","NFATC1","NFATC2","IL2","IL2RA",
                  "CD40LG","ICOS","TCF7","LEF1","TBX21","EOMES"}
    },
    "GO:0019882": {
        "term": "antigen processing and presentation",
        "category": "BP",
        "genes": {"HLA-A","HLA-B","HLA-C","HLA-E","TAP1","TAP2",
                  "TAPBP","B2M","CALR","NLRC5","CIITA","PSMB8","PSMB9"}
    },
    "GO:0030101": {
        "term": "natural killer cell activation",
        "category": "BP",
        "genes": {"GNLY","PRF1","GZMB","GZMH","GZMK","NKG7","KLRD1",
                  "KLRB1","KLRC1","KLRK1","NCR1","NCR3","CD56","NCAM1"}
    },
    "GO:0006952": {
        "term": "defense response",
        "category": "BP",
        "genes": {"IFIT1","IFIT2","MX1","OAS1","ISG15","CAMP","DEFA1",
                  "LTF","ELANE","MMP8","MMP9","FCGR1A","GBP1","GBP2",
                  "TRIM22","HERC5","HERC6","BST2","APOBEC3A"}
    },
    # Molecular Function
    "GO:0003724": {
        "term": "RNA helicase activity",
        "category": "MF",
        "genes": {"IFIH1","DDX58","DHX58","DHX36","DDX3X","DDX60"}
    },
    "GO:0004871": {
        "term": "signal transducer activity",
        "category": "MF",
        "genes": {"STAT1","STAT2","IRF7","LCK","ZAP70","SYK","BTK"}
    },
    "GO:0004872": {
        "term": "receptor activity",
        "category": "MF",
        "genes": {"FCGR1A","FCGR3A","ITGAM","SIGLEC1","KLRD1","KLRB1",
                  "NCR1","NCR3","LILRB1","LILRB2","LGALS9","CLEC4D","CLEC4E"}
    },
    "GO:0005125": {
        "term": "cytokine activity",
        "category": "MF",
        "genes": {"IL6","TNF","CXCL10","CXCL9","CCL2","CXCL8","CCL7",
                  "TNFSF10","IL2","IL4","IL13","IL17A","IL21","IFNG"}
    },
    # Cellular Component
    "GO:0005654": {
        "term": "nucleoplasm",
        "category": "CC",
        "genes": {"STAT1","STAT2","IRF7","NLRC5","NFATC1","NFKB1","RELA",
                  "CIITA","FOXP3","TBX21","EOMES","GATA3","BCL6"}
    },
    "GO:0005615": {
        "term": "extracellular space",
        "category": "CC",
        "genes": {"CXCL10","CXCL9","CCL2","IL6","TNF","CXCL8","CCL7",
                  "S100A8","S100A9","S100A12","HMGB1","CRP","SAA1",
                  "SAA2","HP","LTF","LCN2","CAMP","MMP8","MMP9"}
    },
    "GO:0070062": {
        "term": "extracellular exosome",
        "category": "CC",
        "genes": {"GNLY","PRF1","GZMB","NKG7","CALR","HSP90B1","HSPA5",
                  "S100A8","S100A9","MMP9","LCN2","CETP"}
    }
}

DEG_SET_UP   = set(up_genes["Gene"].tolist())
DEG_SET_DOWN = set(down_genes["Gene"].tolist())
BACKGROUND_SET = set(ALL_GENES)
N_BACKGROUND_GO = len(BACKGROUND_SET)

def ora_test(deg_set, go_db, background_n, label=""):
    records = []
    for go_id, info in go_db.items():
        go_genes   = info["genes"]
        k_overlap  = len(deg_set & go_genes)
        if k_overlap == 0:
            continue
        K_total    = len(go_genes)
        n_query    = len(deg_set)
        N_bg       = background_n
        # Hypergeometric test
        from scipy.stats import hypergeom
        p_val = hypergeom.sf(k_overlap-1, N_bg, K_total, n_query)
        records.append({
            "GO_ID": go_id,
            "Term": info.get("term", info.get("pathway", go_id)),
            "Category": info.get("category", "KEGG"),
            "Overlap": k_overlap,
            "GeneSet_Size": K_total,
            "Query_Size": n_query,
            "P.Value": p_val,
            "Overlap_Genes": ", ".join(sorted(deg_set & go_genes))
        })
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["adj.P.Val"] = bh_correction(df["P.Value"].values)
    df["-log10(adj.P)"] = -np.log10(np.clip(df["adj.P.Val"], 1e-300, 1))
    df["GeneRatio"] = df["Overlap"] / df["Query_Size"]
    df["BgRatio"]   = df["GeneSet_Size"] / N_bg
    return df.sort_values("P.Value")

go_up   = ora_test(DEG_SET_UP,   GO_DATABASE, N_BACKGROUND_GO, "UP")
go_down = ora_test(DEG_SET_DOWN, GO_DATABASE, N_BACKGROUND_GO, "DOWN")

go_up.to_csv("/home/claude/analysis/data/GO_enrichment_upregulated.csv", index=False)
go_down.to_csv("/home/claude/analysis/data/GO_enrichment_downregulated.csv", index=False)
print(f"  GO enrichment — UP: {len(go_up)} terms | DOWN: {len(go_down)} terms")

# ─── GO Bubble Plot ───
print("Generating GO Bubble Plot...")

go_combined = pd.concat([
    go_up.assign(Regulation="Upregulated (Dengue vs ND)"),
    go_down.assign(Regulation="Downregulated (Dengue vs ND)")
]).reset_index(drop=True)

go_sig = go_combined[go_combined["adj.P.Val"] < 0.05].nsmallest(20, "adj.P.Val")

if len(go_sig) > 0:
    fig, ax = plt.subplots(figsize=(11, 8))
    scatter_colors = {"Upregulated (Dengue vs ND)": "#E53935",
                      "Downregulated (Dengue vs ND)": "#1E88E5"}
    for reg, sub in go_sig.groupby("Regulation"):
        sc = ax.scatter(sub["GeneRatio"], sub["Term"],
                        s=sub["Overlap"]*40,
                        c=sub["-log10(adj.P)"],
                        cmap="YlOrRd", vmin=0, vmax=8,
                        alpha=0.85, edgecolors='grey', linewidths=0.5,
                        label=reg, marker='o' if 'Up' in reg else 's')

    cbar = fig.colorbar(sc, ax=ax, orientation='vertical', fraction=0.02, pad=0.02)
    cbar.set_label("-log₁₀ (adjusted p-value)", fontsize=10)

    ax.set_xlabel("Gene Ratio (Overlap / Total DEGs)", fontsize=11)
    ax.set_ylabel("")
    ax.set_title("GO Enrichment Analysis — GSE18090\nDengue (DF+DHF) vs Non-Dengue (ND)",
                 fontsize=13, fontweight='bold')
    ax.legend(title="Regulation", fontsize=9, framealpha=0.9)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.spines[['top','right']].set_visible(False)
    # Bubble size legend
    for size_val in [2, 5, 10]:
        ax.scatter([], [], s=size_val*40, c='grey', alpha=0.5, label=f"n={size_val}")
    ax.legend(title="Overlap Size / Regulation", fontsize=8, framealpha=0.9,
              loc='lower right')
    plt.tight_layout()
    plt.savefig("/home/claude/analysis/plots/06_GO_bubble.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  GO bubble plot saved.")

# ─── GO Barplot by Category ───
print("Generating GO Category Barplot...")

fig, axes = plt.subplots(1, 3, figsize=(16, 6))
cat_titles = {"BP": "Biological Process", "MF": "Molecular Function", "CC": "Cellular Component"}
cat_colors = {"BP": "#4CAF50", "MF": "#FF9800", "CC": "#9C27B0"}

for ax, cat in zip(axes, ["BP","MF","CC"]):
    sub = go_combined[
        (go_combined["Category"]==cat) & (go_combined["adj.P.Val"]<0.05)
    ].nsmallest(8, "adj.P.Val")
    if len(sub)==0:
        ax.text(0.5, 0.5, "No significant terms", ha='center', va='center',
                transform=ax.transAxes, fontsize=10)
        ax.set_title(cat_titles[cat], fontsize=11, fontweight='bold')
        continue
    bar_colors = [cat_colors[cat] if "Up" in reg else "#78909C"
                  for reg in sub["Regulation"]]
    bars = ax.barh(sub["Term"], sub["-log10(adj.P)"], color=bar_colors, alpha=0.8, edgecolor='white')
    ax.axvline(x=-np.log10(0.05), color='red', linestyle='--', linewidth=1.2, alpha=0.7)
    ax.set_xlabel("-log₁₀ (adj. p-value)", fontsize=10)
    ax.set_title(f"{cat_titles[cat]}", fontsize=11, fontweight='bold')
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(axis='y', labelsize=7.5)

plt.suptitle("GO Enrichment by Category — GSE18090 Dengue vs ND", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("/home/claude/analysis/plots/07_GO_barplot_categories.png", dpi=150, bbox_inches='tight')
plt.close()
print("  GO category barplot saved.")

# ─────────────────────────────────────────────
# PART I: KEGG PATHWAY ENRICHMENT
# ─────────────────────────────────────────────
print("Running KEGG Pathway Enrichment...")

KEGG_DATABASE = {
    "hsa05164": {
        "pathway": "Influenza A",
        "genes": {"IFIT1","IFIT2","IFIT3","MX1","OAS1","OAS2","OAS3","RSAD2",
                  "ISG15","IFIH1","DDX58","IRF7","STAT1","STAT2","CXCL10",
                  "CCL2","TNF","IL6","CXCL8","HLA-A","HLA-B","HLA-C",
                  "B2M","TAP1","TAP2","NLRC5","PRF1","GZMB"}
    },
    "hsa05161": {
        "pathway": "Hepatitis B",
        "genes": {"STAT1","STAT2","IRF7","MX1","OAS1","ISG15","IFIT1",
                  "TNF","IL6","CXCL10","CCL2","HLA-A","HLA-B","HLA-C",
                  "PRF1","GZMB","CD8A","CD4","NFKB1","RELA"}
    },
    "hsa04620": {
        "pathway": "Toll-like receptor signaling pathway",
        "genes": {"IRF7","STAT1","STAT2","TNF","IL6","CXCL8","CCL2",
                  "CXCL10","NFKB1","RELA","IFIH1","DDX58","HMGB1",
                  "S100A8","S100A9","CAMP","DEFA1","MYD88","TRIF"}
    },
    "hsa04621": {
        "pathway": "NOD-like receptor signaling pathway",
        "genes": {"NLRC5","NFKB1","RELA","TNF","IL6","CXCL8","HMGB1",
                  "CASP1","IL18","PYCARD","NLRP3","GSDMD","IL1B"}
    },
    "hsa04630": {
        "pathway": "JAK-STAT signaling pathway",
        "genes": {"STAT1","STAT2","IRF7","IL6","CXCL10","ISG15","MX1",
                  "OAS1","IFIT1","BST2","USP18","PIAS1","SOCS1","SOCS3"}
    },
    "hsa04060": {
        "pathway": "Cytokine-cytokine receptor interaction",
        "genes": {"CXCL10","CXCL9","CCL2","IL6","TNF","CXCL8","CCL7",
                  "TNFSF10","IL2","IL4","IL13","IL17A","IL21","IFNG",
                  "IL2RA","CXCR5","CCR7"}
    },
    "hsa04650": {
        "pathway": "Natural killer cell mediated cytotoxicity",
        "genes": {"GNLY","PRF1","GZMB","GZMH","GZMK","NKG7","KLRD1",
                  "KLRB1","KLRC1","KLRK1","NCR1","NCR3","FCGR3A",
                  "ITGAM","CD56","NCAM1"}
    },
    "hsa04660": {
        "pathway": "T cell receptor signaling pathway",
        "genes": {"CD3D","CD3E","CD3G","CD28","CD4","CD8A","LCK","ZAP70",
                  "ITK","PLCG1","PIK3CD","VAV1","RAC1","NFATC1","NFATC2",
                  "NFKB1","IL2","CD69"}
    },
    "hsa04662": {
        "pathway": "B cell receptor signaling pathway",
        "genes": {"CD19","CD79A","CD79B","BTK","SYK","PLCG2","PIK3CD",
                  "VAV2","RAC1","NFKB1","RELA","NFATC1","NFATC2",
                  "IGHM","IGKC","MS4A1"}
    },
    "hsa04064": {
        "pathway": "NF-kappa B signaling pathway",
        "genes": {"NFKB1","RELA","TNF","IL6","CXCL8","CXCL10","CCL2",
                  "TNFSF10","S100A8","S100A9","HMGB1","FCGR3A","CD40LG",
                  "IKZF1","LTF"}
    },
    "hsa05168": {
        "pathway": "Herpes simplex virus 1 infection",
        "genes": {"IFIT1","IFIT2","IFIT3","MX1","OAS1","OAS2","ISG15",
                  "IRF7","STAT1","STAT2","CXCL10","IL6","TNF","HLA-A",
                  "HLA-B","TAP1","TAP2","B2M","NLRC5","TRIM22","TRIM25"}
    },
    "hsa04110": {
        "pathway": "Cell cycle",
        "genes": {"CCND1","CCND2","CCNE1","CDK4","CDK6","CDK2","RB1",
                  "E2F1","E2F2","CDKN1A","CDKN1B","CDKN2A","MCM2","MCM7"}
    },
    "hsa04210": {
        "pathway": "Apoptosis",
        "genes": {"TNFSF10","FASL","PRF1","GZMB","XAF1","CASP3","CASP8",
                  "CASP9","BCL2","BAX","CYCS","DIABLO","APAF1","TNF"}
    },
    "hsa04514": {
        "pathway": "Cell adhesion molecules",
        "genes": {"ITGAM","FCGR1A","FCGR3A","SIGLEC1","ICAM1","VCAM1",
                  "CD28","CD19","HLA-A","HLA-B","HLA-E","LILRB1","LGALS9"}
    }
}

kegg_up   = ora_test(DEG_SET_UP,   KEGG_DATABASE, N_BACKGROUND_GO, "UP")
kegg_down = ora_test(DEG_SET_DOWN, KEGG_DATABASE, N_BACKGROUND_GO, "DOWN")

kegg_up.rename(columns={"Term":"Pathway","GO_ID":"KEGG_ID","GeneSet_Size":"Pathway_Size"}, inplace=True)
kegg_down.rename(columns={"Term":"Pathway","GO_ID":"KEGG_ID","GeneSet_Size":"Pathway_Size"}, inplace=True)

kegg_up.to_csv("/home/claude/analysis/data/KEGG_enrichment_upregulated.csv", index=False)
kegg_down.to_csv("/home/claude/analysis/data/KEGG_enrichment_downregulated.csv", index=False)
print(f"  KEGG enrichment — UP: {len(kegg_up)} pathways | DOWN: {len(kegg_down)} pathways")

# ─── KEGG Dot Plot ───
print("Generating KEGG Dot Plot...")

kegg_combined = pd.concat([
    kegg_up.assign(Regulation="Upregulated"),
    kegg_down.assign(Regulation="Downregulated")
]).reset_index(drop=True)

kegg_sig = kegg_combined[kegg_combined["adj.P.Val"] < 0.05].copy()

if len(kegg_sig) > 0:
    kegg_plot = kegg_sig.nsmallest(15, "adj.P.Val").sort_values("-log10(adj.P)")
    fig, ax = plt.subplots(figsize=(10, 8))

    reg_colors = {"Upregulated": "#E53935", "Downregulated": "#1E88E5"}
    for _, row in kegg_plot.iterrows():
        ax.scatter(row["-log10(adj.P)"], row["Pathway"],
                   s=row["Overlap"]*50,
                   c=reg_colors[row["Regulation"]],
                   alpha=0.8, edgecolors='grey', linewidths=0.5, zorder=3)

    ax.axvline(x=-np.log10(0.05), color='red', linestyle='--', linewidth=1.2, alpha=0.7, label='p=0.05 threshold')
    ax.set_xlabel("-log₁₀ (adjusted p-value)", fontsize=11)
    ax.set_title("KEGG Pathway Enrichment — GSE18090\nDengue (DF+DHF) vs Non-Dengue (ND)",
                 fontsize=13, fontweight='bold')
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.tick_params(axis='y', labelsize=9)

    up_patch   = mpatches.Patch(color="#E53935", alpha=0.8, label="Upregulated in Dengue")
    down_patch = mpatches.Patch(color="#1E88E5", alpha=0.8, label="Downregulated in Dengue")
    ax.legend(handles=[up_patch, down_patch], fontsize=9, framealpha=0.9)
    plt.tight_layout()
    plt.savefig("/home/claude/analysis/plots/08_KEGG_dotplot.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  KEGG dot plot saved.")

# ─── KEGG Barplot (Top pathways) ───
print("Generating KEGG Barplot...")

fig, ax = plt.subplots(figsize=(11, 7))
kegg_bar = kegg_combined[kegg_combined["adj.P.Val"] < 0.05].nsmallest(12, "P.Value")
bar_colors_kegg = ["#E53935" if r=="Upregulated" else "#1E88E5" for r in kegg_bar["Regulation"]]
bars = ax.barh(kegg_bar["Pathway"], kegg_bar["-log10(adj.P)"],
               color=bar_colors_kegg, alpha=0.82, edgecolor='white')
ax.axvline(x=-np.log10(0.05), color='black', linestyle='--', lw=1.5, alpha=0.6, label='FDR=0.05')

for bar, (_, row) in zip(bars, kegg_bar.iterrows()):
    ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
            f"n={int(row['Overlap'])}", va='center', fontsize=8)

ax.set_xlabel("-log₁₀ (adjusted p-value)", fontsize=11)
ax.set_title("Top KEGG Pathways — GSE18090 Dengue vs ND", fontsize=13, fontweight='bold')
ax.legend(handles=[
    mpatches.Patch(color="#E53935", alpha=0.82, label="Upregulated in Dengue"),
    mpatches.Patch(color="#1E88E5", alpha=0.82, label="Downregulated in Dengue")
], fontsize=9, framealpha=0.9)
ax.spines[['top','right']].set_visible(False)
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.tick_params(axis='y', labelsize=9)
plt.tight_layout()
plt.savefig("/home/claude/analysis/plots/09_KEGG_barplot.png", dpi=150, bbox_inches='tight')
plt.close()
print("  KEGG barplot saved.")

# ─────────────────────────────────────────────
# PART J: MD PLOT (Mean-Difference)
# ─────────────────────────────────────────────
print("Generating MD Plot...")

fig, ax = plt.subplots(figsize=(9, 6))
results["status_md"] = "NO"
results.loc[results["status"]=="UP", "status_md"] = "UP"
results.loc[results["status"]=="DOWN", "status_md"] = "DOWN"

for status in ["NO","DOWN","UP"]:
    sub = results[results["status_md"]==status]
    ax.scatter(sub["AveExpr"], sub["logFC"],
               c=colors_map[status], s=sizes_map[status],
               alpha=alpha_map[status], edgecolors='none', label=status)

ax.axhline(y=0,    color='#333333', linewidth=1.2, linestyle='-', alpha=0.6)
ax.axhline(y=1.0,  color='#333333', linewidth=1.0, linestyle='--', alpha=0.5)
ax.axhline(y=-1.0, color='#333333', linewidth=1.0, linestyle='--', alpha=0.5)
ax.set_xlabel("Average log₂ Expression (AveExpr)", fontsize=12)
ax.set_ylabel("log₂ Fold Change", fontsize=12)
ax.set_title("GSE18090: MD Plot (Mean-Difference Plot)\nDengue (DF+DHF) vs Non-Dengue (ND)",
             fontsize=13, fontweight='bold')
ax.legend(title="Status", fontsize=10, framealpha=0.9)
ax.spines[['top','right']].set_visible(False)
ax.grid(alpha=0.2, linestyle='--')
plt.tight_layout()
plt.savefig("/home/claude/analysis/plots/10_MD_plot.png", dpi=150, bbox_inches='tight')
plt.close()
print("  MD plot saved.")

print("\n=== Analysis Complete ===")
print("All plots saved to /home/claude/analysis/plots/")
print("All data saved to /home/claude/analysis/data/")
