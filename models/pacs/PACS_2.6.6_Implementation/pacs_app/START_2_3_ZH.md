# PACS 2.3 Covariate-GMF & HELP Fingerprint — 研究候選版

本版保留 2.0/2.1/2.2 既有 HELP+QC 路徑；新增無 HELP 且無 QC 的 covariate-GMF，以及可選 fingerprint 技術校正與 material-GMF 插補候選。**不是正式科學驗收版。**

## A. 有 HELP + QC（原格式不變）

```bash
python run_pacs.py --input DYF --mode joint-normalization --routine-joint-update help-guided --output DYF_22
python run_pacs.py --input DYF --mode joint-normalization --routine-joint-update fingerprint --output DYF_23
python run_pacs.py --input DYF --mode joint-imputation --routine-joint-update fingerprint --output DYF_23_imp
```

fingerprint 是研究候選，在 2.2 結果之上比較，不會強制替換。以 QC reference 建立 HELP 中心，從訓練 Study 同材料對比學習 HELP peptide pattern 的 2/5/8 個方向；每個蛋白 ridge response，跨材料巢狀留出驗收。若原先 2.2 已接受校正，需有同 folds/觀測數的 matched prior 證據才能更換。新候選僅修改已確認重複的 Study materials；單次測量者沿用原流程。保留 Study transfer、repeat latent、hybrid、HELP-guided 與 matched ablation。fingerprint 不等於所有 latent 都由 HELP 解釋。

MAR 模式另提供 material-GMF predictor：在已校正矩陣中擬合有 shrinkage 的同材料偏差，未觀測材料/蛋白回到共同蛋白基線，不使用疾病分組；只改變缺失值預測，不動實測強度。兩種遮蔽驗收不支持就保留原 predictor。最後 tightened gate 比較 plain predictor 和 repeat blend 中較佳者，且 material predictor 的 conditional SD 不輸出未校準數值。

## B. 無 HELP 且無 QC

使用 `templates/covariate_gmf/`。必須明確設定 `help_file: null`；不可把應提供的 HELP 檔案丟失誤當作無內標。metadata 僅有 Study rows；至少提供唯一 `run_id`；未提供 `material_id` 時每個 run 視為獨立材料。僅真正同材料重複使用相同 ID。蛋白矩陣與 metadata 的 ID 完全一致；明確宣告 linear/log2 與方向。

```bash
python run_pacs.py --input cohort_noanchors --profile covariate-gmf --mode joint-normalization --output result_joint
python run_pacs.py --input cohort_noanchors --profile covariate-gmf --mode joint-imputation --output result_imp
python tools/verify_deployment.py --input cohort_noanchors --profile covariate-gmf --output result_verify
```

也可省略 `--profile`，auto 依 `help_file:null` 選新路徑；無 `--mode` 時 routine 或 covariate-GMF 預設 joint-normalization，full-calibration 維持原預設。anchored routine 預設 guarded，fingerprint 需顯式開啟。

- technical_covariates: 如 plate、batch、instrument；numeric_covariates 是上述或 biological_covariates 中的連續型欄位。無技術資訊時設定 []。
- biological_covariates: 應保留的已知生物 covariates；無則 []。若將下游疾病標籤用於插補，可能影響差異分析/預測；必須依研究設計決定，不可將全隊列的結局資訊用於外部預測。
- 無 HELP/QC 的模型為 Gaussian covariate GMF（MAR）：蛋白基線 + technical X + biological X + optional feature covariates + low-rank latent。已確認重複材料以 penalized material deviation 表示。只扣除通過設計可識別性與逐蛋白 partial F / BH q<=0.10 篩選的 technical X。該篩選是研究規則，並非因果證據或通用 FDR 保證。完全混雜時不扣除；沒有技術 covariates 時 observed normalization 等於 raw，latent 用於預測，不任意去除。
- outputs: primary/normalized_observed.csv, technical_offsets.csv, fixed_normalized_observed.csv, heldout.csv, tuning.csv, technical_protein_support.csv, covariate_gmf_audit.json, sample/plate intensity plots, Study PCA, latent/convergence, study_material_summary.csv（有重複才有）。插補模式另有 study_imputed.csv、normalized_imputed.csv、imputation_mask.csv。此路徑目前以 CSV 與診斷圖為主，尚未接入原版 Excel/PDF/HTML 全報告匯出，也不輸出未校準的 conditional SD。
- 新路徑尚未支援 HELP-only 或 QC-only 的專門 profile，也未整合 calibrated MNAR。禁止自動把缺失錨定輸入偽造成 QC/HELP。

## C. QA / 限制

`QA_2_3/`：真值測試、fingerprint 模組測試、完整 DYF 的獨立 plate regression、DYF 8 蛋白真實子集的有/無錨定執行、矩陣一致性、單元測試及歷史探索結果。`dyf_noanchor_verify` 是階層式基線修正之前的歷史失敗效能（雖能運行）；最終新路徑結果為 `dyf_noanchor_hierarchical`。`balanced_joint`、`balanced_imp` 是修正之前的單次測量 CLI 記錄；`truth_metrics.csv` 為修正後真值比較。anchored material imputation CLI 的結果在最後收緊 gate 前執行；`anchored_integrity.json` 包含最終 gate 對同一 holdout 記錄的重新評估，仍拒絕該候選；最後四項單元測試涵蓋此 gate。

完整 DYF 6675 蛋白的 connector-side benchmark 不等於整合 Python 全流程；完整蘇創/ABC、全蛋白組大隊列壓測、跨隊列 frozen reference、非重複 Study 的新 HELP 遷移及真實 MNAR 仍未充分驗收。不能證明新版普遍優於 2.2 或 omicsGMF；有錨定與無錨定目前為兩條 solver 路徑，尚非單一聯合 likelihood。PACS 的 HELP/QC 錨定路徑未把 plate 從 T0 遷移至同一 solver，以保持既有比較基準。
