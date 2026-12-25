# PACS 1.2：真實數據的 detection calibration 輸入製備

## 原理與適用條件

原版的 6 個 synthetic_* 檔案是測試資料，不是實驗標準或真實校正模型。正式數據不得使用這些檔案。完整 PACS 1.2 保留原本獨立校正與 joint GMF，另增加輸入製備工具。它從使用者的獨立量測參考及常規 DIA 結果建立三組配對檔案，而不估造未知 reference。

`source`：用代表性校正材料建立初始 detection probability。`target`：用目前 kit / acquisition / matrix 條件下的獨立材料進行偵測閾值調整。`validation`：使用未參與上述擬合的 donor/material 評估偵測模型更新（屬於選模驗證，而非最終盲測）。三組不同 donor、material、run ID。這些角色與 normalization 的 source calibration / adaptation / gate donor 角色不同，不可任意將病人 HC/S 群組當作這些角色。資料是否真正獨立需要實驗人員確認。

每組需要：
1. `reference`：相同起始生物材料的獨立較深度/高覆蓋測量、或經獨立驗證的預期原始尺度強度。高 loading 或不同 LC 方法的原始強度不一定可直接比較，必須先證明量測尺度轉移。參考矩陣是 proxy，不是同一 acquisition 未檢出強度的真值。
2. `assay`：常規 DIA workflow 下的實測原始蛋白質強度，不得使用已經 impute 或 normalized 的矩陣。保留所有在指定 feature universe 內的蛋白欄，即使某個蛋白全部未檢出也應明確留空（需確認不是輸出過濾造成的缺失）。
3. `pairs`：真實 run 之間的配對表。`material_id` 定義相同生物來源及時間點；不能用另一個病人或另一時間點替代。

## 真實實驗示例（設計建議，非已完成數據）

對一份 donor plasma digest 分裝：A 用常規 DIA；B、C 用獨立深度量測或經獨立線性校正的參考量測。將 B、C 的 log2 intensities 轉至 A 預期原始測量尺度後取中位數，作為 A 的 reference proxy。A 未檢出時標記 1，檢出時標記 0。若 B、C 也沒檢出某蛋白，不得用 A、其他 donor、HELP 或 GMF 插補值填 reference。

已知 loading 80/100/120% 可以提供有用校正資料，但只有在蛋白量測 response 的線性與尺度轉移獲得支持時，才可用較高 loading 預測較低 loading 的強度。例如 120% 到 80% 的理想線性位移 log2(80/120)=-0.585；不是對所有蛋白保證成立。HELP Spike 80/100/120% 主要學習加標量反應，不能單獨生成所有內源蛋白的 reference。若單一 run-level offset 不足以處理 RT/蛋白特異性差異，請先用獨立校正資料建立蛋白層級轉換並輸入已在 assay 尺度的 reference，pairs offset 設 0；本工具不會自行估計該轉換。

## 文件與格式

`templates/` 有 base_config、detection_design、pairs 樣板。空白樣板不是實驗數據，必須填寫。參考與 assay 支援 CSV/TSV；第一欄是 ID，orientation 指定 run-by-protein 或 protein-by-run；scale 指定 linear（正值轉 log2，0/空白=缺失）或 log2（空白=缺失，0 是合法數字）。只支援已整理出的強度矩陣，不是 DIA-NN long report 的蛋白彙總工具。先從 DIA-NN 匯出未插補的同一分析層級 pg_matrix 或相等矩陣。蛋白 ID 必須和主模型輸入完全一致；不將不同蛋白組自動合併。至少 9 assay runs、3 independent donors 每組（工程下限，不是統計效能保證）；現行 core 要求所有保留蛋白在 reference 具完整有限數值，且有檢出和未檢出的例子。若不足，補測或在明確記錄的同一 feature universe 重新分析（影響覆蓋率），不要造值。

`pairs` 欄位：assay_run_id, reference_run_id, material_id, donor_id, reference_to_assay_log2_offset。可用多列匹配同一 assay run 的獨立 reference replicate；不得重複相同 pair。offset 由實驗/獨立 bridge 決定，0 只在相同 raw scale 或已完成外部換算時使用。三組 `reference_scale_evidence` 必須寫明實際校正根據。軟體檢查形式而非證明實驗真實性。

## 一次執行（完整校正模型）

從 PACS/ 目錄執行：

```
python -m pip install -r requirements.lock.txt
python pacs.py --config my_base_config.json --detection-design my_detection_design.json --mode joint-imputation --output results
```

base_config 不要再填六份 detection paths。主蛋白、HELP、metadata、feature-covariates、modules 及獨立 technical donor groups 仍是既有 core 的輸入要求。完整的 source/target technical calibration（至少六個 source materials、三組各五個 disjoint target materials、within/cross plate contrasts）是另一項要求；本次未取消。

程式輸出 `Detection_Inputs/source-ref.csv`, `source-missing.csv`, `target-ref.csv`, `target-missing.csv`, `validation-ref.csv`, `validation-missing.csv`；附三份 donor groups、pairs audit、hash manifest 以及 resolved_config.json。Source detection model 的 CV 以 donor 分組。數字型 assay ID 全部加上 run: 前綴以避免 CSV 讀取時丟失前導零；原始 ID 保留於 pairs audit。這些不是新造的實驗數據。使用已建好的六份矩陣也可沿用原 config（建議另附 donor group CSV）；standalone 製備命令：

```
python prepare_detection.py --protein protein_log2.csv --design my_detection_design.json --output detection_inputs
```

使用 `--mode joint-normalization` 保留 joint learning 而不輸出 imputed matrix。若沒有 detection reference，可選 `--mode normalization-only`，不執行 GMF，或者明確加 `--detection-mode mar --mode joint-imputation` / `--mode joint-normalization`，不使用 MNAR likelihood；MAR-only 的自然低豐度缺失估計可能有偏差，不能宣稱與 full mixed calibrated model 等效。既有完整技術校正輸入依然需要。不得因資料不足而偷偷切換模型。

## QC 與限制

真實分析要確認 reference raw-scale 可比較性、loading response、HELP 添加時間、mapping、donor independence、蛋白/肽段 ID、缺失是否來自搜尋/FDR/輸出過濾、每個蛋白的 detection support。輸入檢查通過不表示 reference 真實可靠。由於 reference proxy 有測量噪音和選擇偏差，對 missingness 的估計仍需獨立真實資料驗證。精確辨識 MNAR/MCAR-like dropout 不可能僅靠一般 observed intensity matrix 保證。PACS 1.2 為研究部署版本，沒有新的臨床或大隊列效能主張。
