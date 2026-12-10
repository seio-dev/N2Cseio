# novel2comic

> **本機開發與編排（Antigravity CPU） × Colab 純算圖（GPU） × Google Drive 狀態與資產庫**

將繁體中文小說章節轉換為具角色一致性的漫畫頁：所有拆鏡、Schema 驗證、斷點管理與繁中排版皆在本機 CPU 完成，唯有圖像生成丟進 Colab GPU，並透過內容雜湊斷點續傳與結束自動 `runtime.unassign()` 將 GPU 計算單元浪費降至最低。

---

## 1. 系統架構與分工

```text
[本機 Antigravity (CPU)]                     [Google Drive (資產與狀態)]                  [Colab Pro L4 / A100 (GPU)]
  Stage 1: 小說 → storyboard.json ──────────►  projects/ch01/storyboard.json
                                               hf_cache/ (HF 權重快取)  ◄──────────────►  Stage 2: 角色定妝照 anchors/
  人工審核定妝照並 lock (--lock-all) ───────►  storyboard.json (locked: true)
                                               manifest.json + panels/  ◄──────────────►  Stage 3: 一致性批次算圖 + 斷點續傳
  Stage 4: Pillow 拼格 + 繁中氣泡上字 ◄──────  pages/page_001.png + PDF                   finally: runtime.unassign()
```

### 程式碼與資料分離

- **Git 儲存庫（本專案）**：僅存放程式碼、設定檔、提示詞與薄殼 Notebook。
  ```text
  novel2comic/
  ├── configs/
  │   ├── project.yaml                # 模型、VRAM 門檻、Colab 逾時、排版與字型設定
  │   └── prompts/
  │       ├── stage1_storyboard.md    # 拆鏡系統提示詞
  │       └── style_guidelines.md     # 畫風與角色定妝提示詞守則
  ├── src/
  │   ├── config.py                   # 設定載入與本機 / Drive 工作區路徑解析
  │   ├── schemas.py                  # Pydantic v2 分鏡與 manifest 資料模型
  │   ├── stage1_script.py            # 小說章節 → storyboard.json（支援 --mock / Gemini / OpenAI）
  │   ├── stage2_anchors.py           # 角色定妝照生成、單角換種重抽與 --lock 鎖定
  │   ├── stage3_render.py            # 角色一致性算圖引擎（FLUX.1-Kontext / Qwen-Image-Edit）
  │   ├── stage4_compose.py           # Pillow 漫畫拼格、對話氣泡與繁體中文上字 + PDF
  │   └── utils/
  │       ├── checkpoint.py           # SHA-256 內容指紋冪等比對與 fsync 原子寫入
  │       ├── prompt_builder.py       # 全域畫風 + 角色外貌 + 安全負向詞組裝
  │       └── ref_stitcher.py         # 多角色定妝照等高水平拼接（multi_char_edit）
  ├── notebooks/
  │   └── colab_runner.ipynb          # 三格薄殼啟動器（掛載 Drive → git pull → CLI → 自動釋放）
  ├── examples/
  │   └── novel_ch01.txt              # 範例小說章節
  └── tests/
      └── test_pipeline_mock.py       # 本機零 GPU 端到端整合與斷點冪等測試
  ```

- **Google Drive 工作區**（本機開發時預設為 `./workspace/`，Colab 自動偵測 `/content/drive/MyDrive/novel2comic_workspace/`）：
  ```text
  novel2comic_workspace/
  ├── hf_cache/                       # Hugging Face 模型快取
  └── projects/ch01/
      ├── novel_ch01.txt              # 原始小說章節
      ├── storyboard.json             # 驗證通過的分鏡腳本
      ├── manifest.json               # SHA-256 斷點續傳帳本
      ├── anchors/                    # 人工確認過的角色定妝照
      ├── panels/                     # 單格分鏡圖（p001_01.png ...）
      └── pages/                      # 最終漫畫頁（page_001.png ...）與 PDF
  ```

---

## 2. 本機零 GPU 快速驗證（Mock Mode）

安裝本機 CPU 依賴：

```bash
pip install -r requirements-local.txt
```

跑完整條四階段假圖管線（不需 API Key 與 GPU）：

```bash
# Stage 1: 小說 → 分鏡 JSON（透過 Pydantic v2 驗證）
python -m src.stage1_script --project ch01 --novel examples/novel_ch01.txt --mock

# Stage 2: 產出角色定妝照並鎖定（人工審核關卡）
python -m src.stage2_anchors --project ch01 --mock --lock-all

# Stage 3: 批次分鏡算圖（含 SHA-256 斷點續傳）
python -m src.stage3_render --project ch01 --mock

# Stage 4: 漫畫拼格、繁體中文上字與 PDF 輸出
python -m src.stage4_compose --project ch01
```

執行自動化測試：

```bash
pytest -v
```

---

## 3. 正式製作流程（本機 + Colab GPU）

1. **本機 Stage 1 拆鏡**：
   設定 `GEMINI_API_KEY`（或修改 `configs/project.yaml` 切換 `openai` 並設定 `OPENAI_API_KEY`），執行：
   ```bash
   python -m src.stage1_script --project ch01 --novel path/to/novel_ch01.txt
   ```
   若人工微調了 `storyboard.json`，隨時可用 `--validate-only` 驗證格式：
   ```bash
   python -m src.stage1_script --project ch01 --validate-only
   ```
2. **Colab Stage 2 角色定妝**：
   開啟 `notebooks/colab_runner.ipynb`，設定 `STAGE = "anchors"` 跑出所有角色定妝照。
   不滿意單一角色時，傳入 `EXTRA_ARGS = "--character su_yan --seed 9912 --force"` 單獨重抽；確認定案後在本機或 Colab 鎖定：
   ```bash
   python -m src.stage2_anchors --project ch01 --lock-all
   ```
3. **Colab Stage 3 批次算圖（斷點續傳）**：
   設定 `STAGE = "render"`、`MAX_MINUTES = 90` 執行。
   - 已完成且指紋未變的格數會自動跳過。
   - 若修改單一分鏡的提示詞或換掉某角色的定妝照，重跑只會精準重算受影響的格數。
   - 單格例外會記錄在 `manifest.json` 並繼續處理其他格，事後可傳 `EXTRA_ARGS = "--retry-failed"` 補算。
   - 無論正常完成或達時間上限，`finally` 都會自動呼叫 `runtime.unassign()` 停機省點數。
4. **本機 Stage 4 排版與改台詞**：
   直接修改 `storyboard.json` 內的 `dialogues` 並重跑 `python -m src.stage4_compose --project ch01`，數秒內即完成重新上字與 PDF 匯出，完全不需重新算圖。
