# Unified 輸入設定示例

將相應 JSON 複製為實際資料目錄的 `input_settings.json`，並按資料調整 scale、orientation、欄名。metadata.csv 的 run_id 必須與 intensity matrix 完全相同。role 只能 study / calibration / qc；同一原始生物樣本的技術重複共享 material_id，不同生物樣本不可共享。無生物分組時將 biological_covariates 設成 []。沒有 HELP 時明確設定 help_file:null；HELP-only 沒有技術重複時不估計 HELP correction，因為其技術反應無獨立證據。plate 與 biological group 完全混雜時，無錨定模型不扣除 plate。若有獨立 evaluation 資料，請保留在模型以外。