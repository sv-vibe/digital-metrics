# Rezultāti un pārskati

[English](./outputs.md) · [Русский](./outputs.ru.md) · **Latviešu**

Pēc vērtēšanas vārdnīcā `ev.metrics` katrai klasei atbilst objekts `Metrics`. Salīdziniet pareizos atradumus (TP), kļūdainos atradumus (FP) un neatrastos objektus (FN). Izveidojiet Excel pārskatus un pārbaudiet kļūdas konkrētos attēlos.

```python
# Excel dashboards + optional confusion-matrix image
summary_df, detail_df = ev.get_dashboards(
    save_to_excel=True,
    path="/path/to/output/",
    save_confusion_matrix=True,
)

# Confidence-interval bar chart
fig, ax = ev.plot_confidence_intervals(
    metric="precision",         # or "recall"
    confidence_level=0.95,
    save_path="/path/to/ci_plot.png",
)
```

```python
# Top-k prediction/GT pairs confused between two classes
audit_df = ev.get_topk_confusions(main_class="car", k=20)

# DataFrames annotated with match type for visualisation.
# gt_df:    predict_type in {"TP", "FN"}
# preds_df: predict_type in {"TP", "FP"}
gt_vis, pred_vis = ev.get_dfs_visualization()

# apply_thresholds=True folds the per-class best_confidences in (like
# slice_by_conf): predictions below their class threshold become "filtered",
# and a GT detected only by such a filtered prediction turns "FN".
gt_vis, pred_vis = ev.get_dfs_visualization(apply_thresholds=True)
```

[Visas tēmas](README.lv.md)
