# ============================================================
# DEG Analysis Script — GSE18090 (Dengue vs Non-Dengue)
# OmicsLite Module Week 3 — R Workflow
# ============================================================
# Dataset : GSE18090
# Platform : GPL570 (Affymetrix HG-U133 Plus 2.0)
# Comparison: Dengue (DF+DHF) vs Non-Dengue (ND)
# Method   : limma (Linear Models for Microarray Data)
# ============================================================

# ── PART A: PENGANTAR KONSEP ──────────────────────────────
# Analisis ekspresi gen bertujuan membandingkan tingkat
# ekspresi gen antara dua kondisi biologis:
# Kasus (DF+DHF) vs Kontrol (ND non-dengue)
# Menggunakan pendekatan statistik limma yang merupakan
# standar emas untuk data microarray.

# ── PART B: PERSIAPAN LINGKUNGAN KERJA ───────────────────

# 1. Install BiocManager (manajer paket Bioconductor)
if (!require("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager")
}

# 2. Install paket Bioconductor
# GEOquery : mengambil data dari database GEO
# limma    : analisis statistik ekspresi gen diferensial
BiocManager::install(c("GEOquery", "limma"), ask = FALSE, update = FALSE)

# 3. Install annotation package untuk Affymetrix HG-U133 Plus 2.0
# GPL570 = hgu133plus2.db
BiocManager::install("hgu133plus2.db", ask = FALSE, update = FALSE)

# 4. Install paket CRAN untuk visualisasi dan manipulasi data
# pheatmap : heatmap ekspresi gen
# ggplot2  : grafik volcano plot
# dplyr    : manipulasi tabel data
# clusterProfiler: enrichment analysis (GO + KEGG)
install.packages(c("pheatmap", "ggplot2", "dplyr"))

# clusterProfiler untuk GO/KEGG enrichment
BiocManager::install(c("clusterProfiler", "org.Hs.eg.db", "enrichplot",
                       "DOSE"), ask = FALSE, update = FALSE)

# umap: plot UMAP untuk visualisasi dimensi rendah
if (!requireNamespace("umap", quietly = TRUE)) {
  install.packages("umap")
}

# 5. Memanggil library
library(GEOquery)
library(limma)
library(pheatmap)
library(ggplot2)
library(dplyr)
library(hgu133plus2.db)
library(AnnotationDbi)
library(umap)
library(clusterProfiler)
library(org.Hs.eg.db)
library(enrichplot)


# ── PART C: PENGAMBILAN DATA DARI GEO ────────────────────
# GEO (Gene Expression Omnibus) adalah database publik NCBI
# getGEO(): mengunduh dataset berdasarkan ID GEO
# GSEMatrix = TRUE  -> data dalam format ExpressionSet
# AnnotGPL  = TRUE  -> anotasi gen (Gene Symbol) ikut diunduh

gset <- getGEO("GSE18090", GSEMatrix = TRUE, AnnotGPL = TRUE)[[1]]

# ExpressionSet berisi:
# - exprs()  : matriks ekspresi gen
# - pData()  : metadata sampel
# - fData()  : metadata fitur (probe / gen)


# ── PART D: PRE-PROCESSING DATA EKSPRESI ─────────────────
# exprs(): mengambil matriks ekspresi gen
# Baris  = probe / gen | Kolom = sampel
ex <- exprs(gset)

# Mengapa perlu log2 transformasi?
# Data microarray mentah memiliki rentang nilai sangat besar.
# Log2 digunakan untuk:
# 1. Menstabilkan varians antar sampel
# 2. Mendekati asumsi model linear limma
# 3. Memudahkan interpretasi log fold change

# Cek apakah data perlu log2 transform
qx <- as.numeric(quantile(ex, c(0, 0.25, 0.5, 0.75, 0.99, 1), na.rm = TRUE))

# LogTransform = TRUE jika data belum dalam skala log
LogTransform <- (qx[5] > 100) || (qx[6] - qx[1] > 50 && qx[2] > 0)

if (LogTransform) {
  ex[ex <= 0] <- NA     # Nilai <= 0 tidak boleh di-log
  ex <- log2(ex)
}


# ── PART E: DEFINISI KELOMPOK SAMPEL ─────────────────────
# pData(): metadata sampel
# Untuk GSE18090: kolom "characteristics_ch1" berisi info
# jenis pasien: DF, DHF, atau ND

group_info <- pData(gset)[["characteristics_ch1"]]

# Simplifikasi label grup
# DF dan DHF digabung sebagai "Dengue" untuk perbandingan utama
groups <- ifelse(grepl("DHF|DF", group_info, ignore.case = TRUE),
                 "Dengue", "ND")

# factor(): mengubah data kategorik menjadi faktor R
gset$group <- factor(groups, levels = c("ND", "Dengue"))

nama_grup <- levels(gset$group)
print(paste("Grup yang dianalisis:", paste(nama_grup, collapse = " vs ")))
# Harusnya: "ND" dan "Dengue"


# ── PART F: DESIGN MATRIX (KERANGKA STATISTIK) ───────────
# model.matrix(): membuat matriks desain untuk model linear
# ~0 berarti TANPA intercept (best practice limma)

design <- model.matrix(~0 + gset$group)
colnames(design) <- levels(gset$group)

# Menentukan perbandingan biologis: Dengue vs ND (kontrol)
contrast_formula <- "Dengue - ND"
print(paste("Kontras yang dianalisis:", contrast_formula))


# ── PART G: ANALISIS DIFFERENTIAL EXPRESSION (LIMMA) ─────
# lmFit()    : membangun model linear untuk setiap probe/gen
# eBayes()   : empirical Bayes untuk stabilisasi estimasi varians
# topTable() : mengambil hasil akhir DEG yang terurut

# 1. Fit linear model
fit <- lmFit(ex, design)

# 2. Definisi kontras
contrast_matrix <- makeContrasts(
  contrasts = contrast_formula,
  levels    = design
)

# 3. Terapkan kontras ke model
fit2 <- contrasts.fit(fit, contrast_matrix)

# 4. Empirical Bayes moderation
fit2 <- eBayes(fit2)

# 5. Ekstrak hasil DEG
# adjust = "fdr"  -> koreksi Benjamini-Hochberg
# p.value = 0.05  -> threshold signifikansi
# number  = Inf   -> ambil semua gen
topTableResults <- topTable(
  fit2,
  adjust  = "fdr",
  sort.by = "B",
  number  = Inf,
  p.value = 0.05
)

head(topTableResults)
cat(sprintf("\nTotal significant DEGs (adj.P<0.05): %d\n", nrow(topTableResults)))


# ── PART H: ANOTASI NAMA GEN ─────────────────────────────
# Pada Affymetrix microarray, unit analisis awal = PROBE ID
# Anotasi ulang diperlukan menggunakan hgu133plus2.db

probe_ids <- rownames(topTableResults)

gene_annotation <- AnnotationDbi::select(
  hgu133plus2.db,
  keys    = probe_ids,
  columns = c("SYMBOL", "GENENAME", "ENTREZID"),
  keytype = "PROBEID"
)

# Merge anotasi dengan hasil limma
topTableResults$PROBEID <- rownames(topTableResults)
topTableResults <- merge(
  topTableResults,
  gene_annotation,
  by     = "PROBEID",
  all.x  = TRUE
)

# Hapus duplikat (ambil probe paling signifikan per gen)
topTableResults <- topTableResults %>%
  group_by(SYMBOL) %>%
  slice_min(adj.P.Val, n = 1, with_ties = FALSE) %>%
  ungroup()

cat("\nSample anotasi gen:\n")
head(topTableResults[, c("PROBEID", "SYMBOL", "GENENAME", "logFC", "adj.P.Val")])


# ── PART I.1: BOXPLOT DISTRIBUSI NILAI EKSPRESI ──────────
# Digunakan untuk:
# - Mengecek distribusi nilai ekspresi antar sampel
# - Melihat apakah ada batch effect
# - Mengevaluasi apakah normalisasi sudah wajar

group_colors <- as.numeric(gset$group)

png("plots/01_boxplot_expression.png", width = 1600, height = 500, res = 120)
boxplot(
  ex,
  col     = group_colors,
  las     = 2,
  outline = FALSE,
  main    = "GSE18090: Boxplot Distribusi Nilai Ekspresi per Sampel",
  ylab    = "Expression Value (log2)"
)
legend("topright",
       legend = levels(gset$group),
       fill   = unique(group_colors),
       cex    = 0.8)
dev.off()


# ── PART I.2: DENSITY PLOT ───────────────────────────────
# Menampilkan sebaran global nilai ekspresi gen per grup

expr_long <- data.frame(
  Expression = as.vector(ex),
  Group      = rep(gset$group, each = nrow(ex))
)

png("plots/02_density_expression.png", width = 900, height = 500, res = 120)
ggplot(expr_long, aes(x = Expression, color = Group)) +
  geom_density(linewidth = 1.2) +
  theme_minimal() +
  labs(
    title = "GSE18090: Distribusi Nilai Ekspresi Gen (Dengue vs ND)",
    x     = "Expression Value (log2)",
    y     = "Density"
  ) +
  scale_color_manual(values = c("ND" = "#2196F3", "Dengue" = "#E53935"))
dev.off()


# ── PART I.3: UMAP PLOT ──────────────────────────────────
# Mereduksi ribuan gen menjadi 2 dimensi
# Melihat pemisahan sampel secara global

# Hilangkan baris dengan NA sebelum UMAP
ex_clean    <- na.omit(ex)
umap_input  <- t(ex_clean)   # UMAP bekerja pada baris = sampel
umap_result <- umap(umap_input)

umap_df <- data.frame(
  UMAP1 = umap_result$layout[, 1],
  UMAP2 = umap_result$layout[, 2],
  Group = gset$group
)

png("plots/04_pca_umap.png", width = 800, height = 600, res = 120)
ggplot(umap_df, aes(x = UMAP1, y = UMAP2, color = Group)) +
  geom_point(size = 3, alpha = 0.85) +
  theme_minimal() +
  labs(
    title = "GSE18090: UMAP Plot — Dengue vs ND",
    x     = "UMAP 1",
    y     = "UMAP 2"
  ) +
  scale_color_manual(values = c("ND" = "#2196F3", "Dengue" = "#E53935"))
dev.off()


# ── PART J.1: VOLCANO PLOT ───────────────────────────────
# Menggabungkan Log Fold Change dan Signifikansi statistik

volcano_data <- data.frame(
  logFC     = topTableResults$logFC,
  adj.P.Val = topTableResults$adj.P.Val,
  Gene      = topTableResults$SYMBOL
)

# Klasifikasi status gen
volcano_data$status <- "NO"
volcano_data$status[volcano_data$logFC >  1 & volcano_data$adj.P.Val < 0.05] <- "UP"
volcano_data$status[volcano_data$logFC < -1 & volcano_data$adj.P.Val < 0.05] <- "DOWN"

png("plots/03_volcano_plot.png", width = 1000, height = 800, res = 120)
ggplot(volcano_data, aes(x = logFC, y = -log10(adj.P.Val), color = status)) +
  geom_point(alpha = 0.6, size = 1.5) +
  scale_color_manual(values = c("DOWN" = "#1E88E5", "NO" = "#AAAAAA", "UP" = "#E53935")) +
  geom_vline(xintercept = c(-1, 1), linetype = "dashed", color = "#333333") +
  geom_hline(yintercept = -log10(0.05), linetype = "dashed", color = "#333333") +
  theme_minimal() +
  labs(
    title    = "GSE18090: Volcano Plot DEG — Dengue (DF+DHF) vs ND",
    x        = "log2 Fold Change",
    y        = "-log10 (adjusted p-value)",
    color    = "Regulation"
  )
dev.off()


# ── PART J.2: HEATMAP (TOP 50 DEGs) ─────────────────────
# Melihat pola ekspresi gen antar sampel

# Pilih 50 gen paling signifikan
top50 <- topTableResults %>%
  arrange(adj.P.Val) %>%
  head(50)

mat_heatmap <- ex[top50$PROBEID, ]

# Label menggunakan Gene Symbol (fallback ke Probe ID)
gene_label <- ifelse(
  is.na(top50$SYMBOL) | top50$SYMBOL == "",
  top50$PROBEID,
  top50$SYMBOL
)
rownames(mat_heatmap) <- gene_label

# Pembersihan data: hapus baris NA dan varians nol
mat_heatmap  <- mat_heatmap[rowSums(is.na(mat_heatmap)) == 0, ]
gene_variance <- apply(mat_heatmap, 1, var)
mat_heatmap  <- mat_heatmap[gene_variance > 0, ]

# Anotasi kolom berdasarkan grup sampel
annotation_col <- data.frame(Group = gset$group)
rownames(annotation_col) <- colnames(mat_heatmap)

ann_colors <- list(Group = c("ND" = "#2196F3", "Dengue" = "#E53935"))

png("plots/05_heatmap_top50.png", width = 1400, height = 1200, res = 120)
pheatmap(
  mat_heatmap,
  scale                   = "row",
  annotation_col          = annotation_col,
  annotation_colors       = ann_colors,
  show_colnames           = FALSE,
  show_rownames           = TRUE,
  fontsize_row            = 8,
  clustering_distance_rows = "euclidean",
  clustering_distance_cols = "euclidean",
  clustering_method       = "complete",
  color                   = colorRampPalette(c("#1E88E5","white","#E53935"))(100),
  main                    = "Top 50 Differentially Expressed Genes — GSE18090"
)
dev.off()


# ── PART K: ENRICHMENT ANALYSIS (GO + KEGG) ──────────────
# Menggunakan clusterProfiler untuk ORA (Over-Representation)

# Pisahkan gen UP dan DOWN berdasarkan regulasi
sig_up   <- topTableResults %>% filter(logFC >  1, adj.P.Val < 0.05)
sig_down <- topTableResults %>% filter(logFC < -1, adj.P.Val < 0.05)

# Konversi Gene Symbol ke Entrez ID
convert_to_entrez <- function(symbols) {
  ids <- bitr(symbols, fromType = "SYMBOL", toType = "ENTREZID",
              OrgDb = org.Hs.eg.db)
  ids$ENTREZID
}

up_entrez   <- convert_to_entrez(sig_up$SYMBOL)
down_entrez <- convert_to_entrez(sig_down$SYMBOL)

# Background universe
all_entrez <- convert_to_entrez(
  topTableResults$SYMBOL[!is.na(topTableResults$SYMBOL)]
)

# ── GO Enrichment ──
go_up <- enrichGO(
  gene          = up_entrez,
  universe      = all_entrez,
  OrgDb         = org.Hs.eg.db,
  ont           = "ALL",     # BP + CC + MF
  pAdjustMethod = "BH",
  pvalueCutoff  = 0.05,
  qvalueCutoff  = 0.2,
  readable      = TRUE
)

go_down <- enrichGO(
  gene          = down_entrez,
  universe      = all_entrez,
  OrgDb         = org.Hs.eg.db,
  ont           = "ALL",
  pAdjustMethod = "BH",
  pvalueCutoff  = 0.05,
  qvalueCutoff  = 0.2,
  readable      = TRUE
)

# GO Bubble / Dot Plot
png("plots/06_GO_dotplot_up.png", width = 1000, height = 800, res = 120)
dotplot(go_up, showCategory = 15, title = "GO Enrichment — Upregulated in Dengue")
dev.off()

png("plots/07_GO_dotplot_down.png", width = 1000, height = 800, res = 120)
dotplot(go_down, showCategory = 15, title = "GO Enrichment — Downregulated in Dengue")
dev.off()

# ── KEGG Enrichment ──
kegg_up <- enrichKEGG(
  gene          = up_entrez,
  universe      = all_entrez,
  organism      = "hsa",
  pAdjustMethod = "BH",
  pvalueCutoff  = 0.05,
  qvalueCutoff  = 0.2
)

kegg_down <- enrichKEGG(
  gene          = down_entrez,
  universe      = all_entrez,
  organism      = "hsa",
  pAdjustMethod = "BH",
  pvalueCutoff  = 0.05,
  qvalueCutoff  = 0.2
)

# KEGG Dot Plot
png("plots/08_KEGG_dotplot_up.png", width = 1000, height = 700, res = 120)
dotplot(kegg_up, showCategory = 12, title = "KEGG Pathways — Upregulated in Dengue")
dev.off()

png("plots/09_KEGG_dotplot_down.png", width = 1000, height = 700, res = 120)
dotplot(kegg_down, showCategory = 12, title = "KEGG Pathways — Downregulated in Dengue")
dev.off()


# ── PART K: MENYIMPAN HASIL ──────────────────────────────
# write.csv(): menyimpan hasil analisis ke file CSV

write.csv(topTableResults, "data/GSE18090_DEG_results_limma.csv",
          row.names = FALSE)

write.csv(as.data.frame(go_up),   "data/GO_enrichment_upregulated.csv",   row.names = FALSE)
write.csv(as.data.frame(go_down), "data/GO_enrichment_downregulated.csv", row.names = FALSE)
write.csv(as.data.frame(kegg_up),   "data/KEGG_enrichment_upregulated.csv",   row.names = FALSE)
write.csv(as.data.frame(kegg_down), "data/KEGG_enrichment_downregulated.csv", row.names = FALSE)

message("\n=== Analisis selesai. File hasil telah disimpan. ===")
message(sprintf("Upregulated DEGs  : %d", nrow(sig_up)))
message(sprintf("Downregulated DEGs: %d", nrow(sig_down)))
