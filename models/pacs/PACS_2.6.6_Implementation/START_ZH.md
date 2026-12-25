# PACS 2.6.6 Anchored Implementation RC

**研發部署基準版（research use only），不是已達成全部科學效能要求的正式科學放行版。**
主流程仍是原 2.0-derived HELP+QC Anchored ModuleGMF（guarded）；保留已驗證的 repeat-assisted imputation 與技術驗收回退。新增 QC–Study pooled response 候選，但真實 DYF 子集未達額外採用門檻，故不是預設。原始 2.0 源碼包含在 `baselines/PACS_2.0`，不以簡化模型代替。

## 1. 安裝
- Python 3.10–3.13（建議 3.11 或 3.12）。Windows 執行 `install_windows.bat`；Linux/macOS 執行 `bash install_linux_mac.sh`。會建立 `.venv` 並安裝 `wheels` 內的唯一 PACS wheel 和相依套件，需要可取得 Python 相依套件的網路或內部套件庫。
- Windows 執行 `run_pacs_windows.bat --version`；Linux/macOS `./run_pacs.sh --version`。
- 可用 `.venv` 的 Python `-m pip install` wheel 直接整合到既有 Python 環境；不需要另外下載之前的補丁。
- 本輪 wheel 在 Linux 使用既有科學計算依賴安裝並實際運行。乾淨環境下載相依套件及 Windows/macOS 實機仍未驗證。

## 2. 主流程（有 HELP + QC）
資料夾應包含 `protein.csv`、`help.csv`、`metadata.csv`、`input_settings.json`；完整範本在 `pacs_app/templates/`。明確指定 linear 或 log2、固定或已知可變 HELP 加樣量。`material_id` 表示真正相同的原始生物樣本，不能把所有患者或同疾病患者設為同一 ID。疾病標籤不是豐度預測變數；可用於診斷及必要的 confounding 檢查。

Windows（Linux/macOS 將 `run_pacs_windows.bat` 替換為 `./run_pacs.sh`）：

```bat
run_pacs_windows.bat --input DYF --check
run_pacs_windows.bat --input DYF --mode joint-normalization --output DYF_norm
run_pacs_windows.bat --input DYF --mode joint-imputation --output DYF_imp
```

- `normalization-only`：僅執行基礎 HELP/QC calibration，不執行 GMF；不一定與 joint 模式的 offsets 一樣。
- `joint-normalization`：執行經驗收的技術校正、Study transfer 和 GMF，不填補缺失位置。
- `joint-imputation`：相同 joint 技術校正，另輸出可識別的 Study 缺失值預測；保留已觀測值，不將原始缺失位置強制全填。
- `--routine-joint-update pooled`：可選研究候選，增加 QC–Study pooled direct response；預設仍為 guarded。`routine_independent_qc_policy` 等研究設定亦不強制開啟。
- 獨立 MNAR 校準需要額外的校準資料及 `detection_design`；沒有獨立校準時使用 MAR。尚未證明完全耦合的 Joint MNAR 能改善整體效能。

## 3. 由本機 GitHub clone 一次執行真實資料對照
原始 repository：https://github.com/HS-DE/PACS-97-HELPs/tree/main 。請在具備授權的本機 clone 中確認資料及實驗設計。此工具不修改 repo，不使用 ABC 或 NYD88。DYF 的原始生物樣本對應已固定；蘇創 QC 與 LM-QC 分別運行，未確認的 Study 技術重複不被假設為同源。先核對 DIA-NN intensity scale、固定 HELP 加樣量及 HELP 來源蛋白排除清單（必要時傳入 `--exclude-protein-ids`）。

```bat
run_validation_windows.bat --repo "D:\PACS-97-HELPs" --dataset both --protein-scale linear --help-spike-mode fixed --mode joint-imputation --output "D:\PACS_validation"
```

Linux/macOS：

```bash
./run_validation.sh --repo /path/to/PACS-97-HELPs --dataset both --protein-scale linear --help-spike-mode fixed --mode joint-imputation --output /path/to/PACS_validation
```

這是完整原始 2.0 vs 現行版本的實際 pipeline 對照。使用 `--dataset dyf` 或 `--dataset suchuang` 分開執行；對同一份已準備好的資料也可使用 `--input DYF` 取代 `--repo`。若 Excel 有不只一張符合條件的 sheet，請分開指定 `--metadata-sheet`、`--help-sheet`。輸出必須是不存在的新資料夾且不在輸入/原始 repo 內。

可額外加入 `--masked-seeds 1`（或 3），進行三種相同人工遮蔽的完整 2.0 與新版重跑；每個 seed 會增加六次 joint-imputation。僅適用 MAR 的同遮蔽效能比較，人工遮蔽 RMSE 不代表 native missing 真值。預測覆蓋不足時保留 NA RMSE，不以只計算成功位置美化結果。`--new-policy pooled` 可選擇新候選。跨版本工具移除版本專有研究設定，以兩版共同輸入和各自預設參數作對照，並記錄移除的設定；原始輸入不被修改。

目前在 Python 容器完成的全 pipeline 對照為 DYF8 及量化 DYF48 子集。完整原始精度 DYF/蘇創檔案未傳入 Python 容器；此前全量結果是獨立 numerical component ablation。此本機命令是供團隊執行完整原始隊列驗證，不代表完整隊列已驗收通過。

## 4. 工程整合契約
- 每次分析指定唯一的新 `--output` 資料夾。以 subprocess 呼叫 CLI，避免把不同 solver 的同名 Python 模組放到同一 interpreter。
- 退出碼 0 + `run_status.json` status=complete：軟體完成；不是科學放行證明。退出碼 1：錯誤，2：只完成部分分析（例如 GMF 失敗後保留 normalization），3：`--strict-validation` 科學證據不足或未通過，結果仍保存。沒有完整輸出不要當成成功。
- `Prepared_Inputs/input_manifest.json`：輸入摘要及 hash。`primary/technical_offsets.csv`：每個 run/protein 扣除的 log2 技術量。`primary/normalized_observed.csv`：實測 log2 豐度減 offsets；保留原始缺失。Anchored `joint-imputation` 的 `primary/study_imputed.csv`：實測校正值與可識別的 Study 插補；`conditional_measurement_sd.csv` 是模型條件量測 SD，不是已校準的真實豐度信賴區間，repeat blend 位置不提供此 SD。`primary/prediction_policy.json`：實際採用的 predictor；`primary/audit.json`：模型與回退紀錄。
- `primary/heldout.csv`：內部人工遮蔽；`primary/QC_crossfit_heldout_pairs.csv`：兩 QC 都留出之檢查；`release_manifest.json`、`release_precheck.json`：科學驗收狀態。客戶資料的完整 biological recovery/off-target/混合擾動需要另行獨立審核。
- `run_validation` 的 `comparison/normalization_comparison.csv` 分 QC/Study 及板內/板間；CV 按原始生物樣本內蛋白觀測值計算並對生物樣本取中位，pair RMSE 對原始生物樣本等權平均。若無已確認的 Study repeat，不報患者間 CV 為 technical CV。所有觀測 support 一致才比較。`comparison` 另含 sample box plot、within-sample box plot、QC/Study PCA、GMF latent comparison 及（若指定）外層遮蔽 CSV。
- 未經獨立真值證據，不將全部 PCA variance 歸類為 technical variation，也不以強制對齊所有患者分布作優化目標。

## 5. 無 HELP/QC 相容模式
只有 HELP 或只有 QC：使用 Unified 相容路徑；兩者皆無：使用 `pacs_app/templates/covariate_gmf/input_settings.json`，`help_file:null`，metadata 僅含 Study；`plate` 等明確技術 covariates 可參與校正。`biological_covariates` 只做混雜保護檢查，不作預測特徵。不要混用 Unified 專用 `unified_validation`、`help_scale` 等設定至 Covariate-GMF 模板。這些是獨立相容功能，不是有 HELP+QC 主模型的效能比較。Frozen reference (`--fit-reference`/`--apply-reference`) 仍為研究功能。

## 6. 驗證範圍
`validation/VERIFICATION_266.json`、`validation/pooled_component/summary.csv`、`validation/DYF8_actual_comparison/`、`validation/DYF48_actual_comparison/`、`validation/external_DYF8_summary.csv` 有本輪驗證資料和對照圖。歷史固定 rank 改善、全量組件消融結果另列在 validation 根目錄，不與本輪自適應比較混為一談。

**未達科學放行**：真實 Study normalization 未全面優於 2.0；singleton matrix effect、低豐度定量、完全耦合 joint MAR/MNAR、完整 DYF/蘇創 Python pipeline 及獨立真值四項跨隊列驗收仍未完成。工程可 implement，研究結果仍須審核，不適用臨床診斷或未驗證的正式放行。
