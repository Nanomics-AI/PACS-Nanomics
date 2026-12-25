# PACS 2.3 Lean — DYF matched-support refinement

本次保留 2.3 Lean Refine Maintenance 的演算法候選，不把未超過原有模型的研究候選放進預設模型。HELP、QC、Study transfer、repeat technical latent 及無錨定 Covariate-GMF 都保留。未增加 precursor graph 或 material-level prediction。

## 改動
- `core/study_transfer.py`：遇到已觀測配對的非有限校正結果即拒絕，不允許捨棄該配對；對相同順序的 validation pair/protein mask 寫入 SHA-256，比較時檢查完整 material、scope、fold、pair count 和 support signature。舊檔只有雙方皆無 signature 時可以按原規則比較。不同輸入或蛋白順序不能混用。
- `core/repeat_latent.py`：與已接受的 transfer 比較時，使用相同的完整 matched gate，而不是僅比較跨板材料平均 RMSE。
- `core/joint_gmf.py`：同一次 callback 只計算一次 objective，技術及收斂 trace 使用相同值。
- `tools/benchmark_joint_policies.py`：在同一程式中依序跑 2.0–2.3 的 policy switches，保留失敗紀錄與 input SHA-256、技術矩陣、heldout 指標。這是 policy comparison，不是四個歷史原版程式的逐位元 replay。

## 完整 DYF 在本地運行
如果你已有準備好的 protein.csv、help.csv、metadata.csv、input_settings.json，直接用下面的指令。
否則可使用原始 pg_matrix.tsv、HELP xlsx 及本套件 QA_DYF/DYF69_metadata.csv（先確認確為同一批 DYF、同材料與固定 HELP spike；勿套用到另一隊列）。如果蛋白表包含 HELP feature，依實驗真實清單使用 --exclude-protein-ids；不可猜測。

```bash
python tools/prepare_repository_data.py --protein /path/to/pg_matrix.tsv --help-report /path/to/Accurate_Quantification_Report_v4_HELPsTest_filtered.xlsx --metadata QA_DYF/DYF69_metadata.csv --role-map QA_DYF/DYF69_role_map.json --sample-id-column run_id --plate-column plate --group-column role --condition-column biological_group --protein-scale linear --help-spike-mode fixed --min-scan-points 8 --output /path/to/DYF_prepared
python tools/benchmark_joint_policies.py --input /path/to/DYF_prepared --output /path/to/DYF_same_input --mode joint-imputation
```

有 HELP/QC 的 2.3 最大候選路徑：`python run_pacs.py --input DYF_prepared --profile routine-qc --mode joint-normalization --routine-joint-update fingerprint --output DYF23`。若用 guarded 就是 2.0 型選擇策略。不要只依據版本名稱推斷候選已執行。

無 HELP/QC 的路徑維持 `--profile covariate-gmf`，輸入依原 `START_2_3_ZH.md`。

## 本輪驗證範圍
完整 6,675 蛋白/69 runs 的獨立技術 benchmark 在 GitHub connector 數值環境進行；Python 容器未取得完整原始數值，不能把它當成 PACS 完整端到端 CLI 結果。圖表是 raw repeat-only OOF 診斷（QC 不變、沒有 HELP 校正或 imputation）；sample summary 從四位小數輸出人工轉錄。完整真實矩陣的 biological truth、native missing truth 未知。QA_DYF/PROVENANCE.json 提供來源 blob SHA 及驗證範圍。

Python 實際 DYF8 技術模組 69x8 offsets 和 normalized_observed 與舊版比較完全一致；固定 rank GMF prediction/trace 完全一致；兩組人工遮蔽固定 rank imputation prediction 逐格一致。19 個指定測試通過；較大的合併回歸命令中斷，未宣稱全套通過。新的四政策批次工具已通過語法與 help 檢查，尚未跑完四政策 CLI。此為研究維護版本而非正式科學驗收版。
