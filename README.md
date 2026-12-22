# Relation-Guided Outfit Diagnosis and Repair via Swap-Localized Relation Learning

**MIS583 深度學習期末專題 第八組**

挑選穿搭時，常常會覺得整套搭配不太協調，卻說不上是哪一件單品出了問題。為了解決這個困擾，本組以 VICTOR 為基礎，讓模型學習單品替換前後的搭配關係變化，幫助使用者找出不協調的單品、推薦更合適的替換選項，並說明推薦理由。


<details>
<summary><strong>查看示範（穿搭診斷、替換推薦與改善說明）</strong></summary>

![穿搭對照圖，上排為原始穿搭，下排為替換裙子後的穿搭](results/demo.png)

### 穿搭改善建議

**原本單品：** 黃色與粉紅色棕櫚樹印花 A 字裙

**推薦替換：** 黑底配米白色與淡粉色花卉圖案的 A 字裙

#### 原始穿搭分析

原始穿搭中，黃色與粉紅色棕櫚樹圖案的 A 字裙與淺藍色寬鬆襯衫搭配，色彩鮮明，但圖案帶有濃厚的熱帶風格，與米色流蘇包及棕色粗跟鞋的中性調性略有衝突，整體風格較為跳脫。

#### 替換推薦理由

換成黑底配米白色與淡粉色花卉圖案的 A 字裙後，深色裙底襯托出淺藍色襯衫，米白色花朵也與米色包款相呼應。淡粉色花卉保留了原本穿搭的柔美感，讓整體造型更顯優雅。

#### 預測改善情況

| 指標 | 替換前 | 替換後 | 變化量 |
|---|---:|---:|---:|
| 整體相容性 ↑ | 0.2843 | **0.5950** | +0.3107 |
| 目標單品不相容風險 ↓ | 0.7677 | **0.1954** | −0.5723 |
| 目標單品平均局部關係 ↑ | 0.2404 | **0.7064** | +0.4660 |

![替換前後模型預測分數比較](results/demo_scores.svg)

#### 詳細搭配關係

**與包款的搭配（S1）**

- **模型預測：** 搭配關係可能改善（+0.5663）
- **視覺觀察：** 米色流蘇包與黑色花卉裙的搭配，因色系與圖案風格更協調，流蘇的柔軟垂墜感與裙擺的輕盈光澤形成視覺對應，提升整體穿搭的柔美度。

**與高跟鞋的搭配（S2）**

- **模型預測：** 搭配關係可能改善（+0.1901）
- **視覺觀察：** 棕色粗跟鞋與黑色花卉裙的搭配，因顏色與材質更統一，鞋身的皮革質感與裙面的光澤形成視覺呼應，強化整體造型的穩重感。

**與上衣的搭配（S3）**

- **模型預測：** 搭配關係可能改善（+0.6413）
- **視覺觀察：** 淺藍色襯衫與黑色花卉裙的搭配，因色系與剪裁更協調，襯衫的寬鬆剪裁與裙擺的 A 字散開造型形成視覺平衡，使整體造型更顯優雅。

> 以上為模型預測及可用的視覺分析，不代表客觀審美判斷，實際搭配效果仍取決於個人偏好。

</details>

## 方法

1. **穿搭診斷（Outfit Diagnosis）**  
   將 FLIP 的影像與文字特徵串接後輸入 Transformer，同時預測整體協調度（Compatibility）與各單品的不協調機率（MID）。

2. **單品關係學習（Pairwise Relation Learning）**  
   Pairwise Relation Network 對每對單品評分，並透過 Relation-Gated Residual Fusion 控制關係資訊對單品表示的影響。訓練時，比較單件替換前後的關係變化，讓涉及替換位置的關係比其他關係下降更多。

3. **替換推薦（Outfit Repair）**  
   逐一將同類別候選放回穿搭並重新編碼。PL-CMR 綜合整體協調度（C）、單品不協調程度（M）與成對關係（R）進行排序。

4. **推薦說明（Recommendation Explanation）**  
   使用 Qwen3-VL-4B-Instruct 抽取視覺屬性，再結合商品類別、替換前後圖片及模型分數的變化方向生成說明。語言模型不參與診斷或候選排序。

## 測試結果

使用 Polyvore Outfits 的 disjoint 切分，清理跨集合重複的商品後建立 MISFITs。測試集共 59,070 筆穿搭，其中 12,735 筆只替換一件。兩筆的原商品仍在穿搭中，排除後共有 12,733 筆可排序案例，每筆最多 20 個候選。

### 穿搭診斷

| 診斷指標 | M0-E2E | PL-T7 |
|---|---:|---:|
| Compatibility MSE ↓ | 0.1156 | **0.1145** |
| Compatibility ROC-AUC ↑ | 0.8551 | **0.8553** |
| MID AP ↑ | 0.6633 | **0.6755** |
| MID F1（固定門檻 0.5）↑ | **0.5354** | 0.4987 |
| MID F1（驗證集選定門檻）↑ | 0.6746 | **0.6793** |
| 單件替換定位 Top-1 ↑ | 35.35% | **45.08%** |

最明顯的改善出現在單件定位，正確率提升 **9.73 個百分點**。整體協調度的 AUC 變化很小。MID 在固定門檻下的 F1 下降，使用驗證集選出的門檻後才略高於基準。

### 替換推薦

| 找回原單品的 Recall@1 | M0-CM | PL-CMR |
|---|---:|---:|
| Oracle（已知替換位置） | 19.91% | **22.95%** |
| End-to-End（各模型自行定位） | 7.41% | **11.52%** |
| Shared-M0（共用基準模型定位） | 7.41% | **8.46%** |

端到端結果提升 **4.12 個百分點**。固定使用 M0 的定位結果時，提升縮小至 1.05 個百分點，顯示定位能力對最終表現很重要。評估以找回資料集中的原單品為準，其他合理搭配也可能被計為錯誤。

[完整測試結果（21 項指標）](results/test_metrics.csv)

> 數值取自原始實驗輸出，差值以未四捨五入的數值計算。

## 原始實驗紀錄
本專案的模型訓練、測試與示範皆於 Google Colab 上完成。為方便查看完整的實驗流程與執行結果，我們保留了原始 Notebook，並另外將程式整理為模組化的 Python 版本，方便閱讀與實作。
[查看原始 Google Colab Notebook](colab_version.ipynb)

若僅想查看實驗流程、訓練紀錄及視覺化結果，可直接閱讀上述 Notebook，無須重新執行程式。

## 在本機執行

### 環境設定

建議使用 Python 3.12、Git 與支援 CUDA 的 NVIDIA GPU。原實驗使用 Tesla T4。以下指令從專案根目錄執行。

```bash
python -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt

python -c "import torch; print(torch.cuda.is_available())"
```

最後一行應顯示 `True`。如需特定 CUDA 版本，請依 [PyTorch 安裝說明](https://pytorch.org/get-started/locally/) 選擇相容的 torch 和 torchvision。

首次執行會下載 VICTOR、Polyvore 與模型，請預留磁碟空間。若 Hugging Face 要求驗證，請透過環境變數 `HF_TOKEN` 提供讀取權限。

### 執行順序

> [!IMPORTANT]
> 本專案未附訓練好的模型權重。首次執行時，請依序完成 01 和 02，以建立模型權重、商品特徵及實驗紀錄。完成後即可執行 04 查看示範。03 為選擇性的說明生成實驗。

| 順序 | 執行指令 | 工作內容 |
|---|---|---|
| 01 | `python 01_training.py` | 資料前處理、模型訓練、消融實驗與選模 |
| 02 | `python 02_repair_and_test.py` | 替換推薦、正式測試與統計分析 |
| 03（選用） | `python 03_explanation_v83.py` | 說明生成與證據消融實驗 |
| 04 | `python 04_demo_v83.py` | 穿搭診斷、替換推薦與說明展示 |

```bash
# 01. 資料前處理與模型訓練
python 01_training.py

# 02. 替換推薦與正式測試
python 02_repair_and_test.py

# 03. 說明生成實驗（選用）
python 03_explanation_v83.py

# 04. 系統展示
python 04_demo_v83.py
```

### 使用自己的穿搭圖片

將 2 至 19 張單品圖片放在同一個資料夾，每張圖片包含一件單品。支援 JPG、JPEG、PNG 與 WebP 格式。

```bash
python 04_demo_v83.py --images ./my_outfit
```

程式會依檔名排序，逐件詢問英文類別及描述，並輸出替換前後的對照圖 `comparison.png` 與推薦說明 JSON。

### 執行至指定步驟

四個入口都支援 `--list` 查看執行步驟，以及 `--until` 從頭執行到指定步驟。

```bash
# 查看所有訓練步驟
python 01_training.py --list

# 建立 MISFITs
python 01_training.py --until misfits

# 完成 FLIP 特徵擷取
python 01_training.py --until features

# 完成消融實驗
python 01_training.py --until ablation

# 建立說明案例
python 02_repair_and_test.py --until cases

# 抽取視覺屬性
python 03_explanation_v83.py --until attributes

# 完成穿搭診斷
python 04_demo_v83.py --until diagnosis
```

FLIP 和 M0 會在訓練完成後寫入 `completed`。再次執行時，若相同設定的完成標記、最佳權重與歷史紀錄都存在，就會跳過該次訓練。單階段模型會檢查完整輪數及最佳、最終權重。

M0 與單階段模型預設 batch size 都是 512。GPU 記憶體不足時，可在 `config.py` 將 `M0_BATCH_SIZE` 或 `E2E_BATCH_SIZE` 調低至 256。批次大小可能影響訓練結果。

## 專案結構

各入口檔依序呼叫對應資料夾中的模組。每個模組透過 `run(state)` 讀取前一步的資料，並將後續需要的結果寫回 `state`。不同入口之間則透過儲存的檔案傳遞資料。

<details>
<summary><strong>01｜模型訓練（training/）</strong></summary>

| 工作內容 | 執行模組 |
|---|---|
| 清理資料與建立 MISFITs | `clean_data` → `images` → `misfits` |
| 訓練 FLIP 並擷取特徵 | `flip` → `features` |
| 參考模型與單階段消融 | `baseline` → `relations` → `single_stage` → `predictions` → `errors` → `ablation` |
| Optuna 與驗證集選模 | `search` → `extension` → `curves` → `validation` → `thresholds` → `selection` |

[查看 training/](training/)

</details>

<details>
<summary><strong>02｜替換推薦與正式測試（evaluation/）</strong></summary>

| 工作內容 | 執行模組 |
|---|---|
| 驗證集候選、排序與說明案例 | `candidates` → `ranking` → `recovery` → `cases` |
| 正式測試與診斷 | `test_setup` → `inference` → `diagnosis` |
| 替換推薦與統計分析 | `test_candidates` → `scoring` → `metrics` → `bootstrap` → `report` |

[查看 evaluation/](evaluation/)

</details>

<details>
<summary><strong>03｜說明生成實驗（explanation/）</strong></summary>

| 工作內容 | 執行模組 |
|---|---|
| 載入案例、抽取屬性與生成說明 | `setup` → `attributes` → `generation` |
| 比較證據條件與生成可靠度 | `ablation` → `reliability` |

[查看 explanation/](explanation/)

</details>

<details>
<summary><strong>04｜系統展示（demo/）</strong></summary>

| 工作內容 | 執行模組 |
|---|---|
| 準備模型、商品目錄與穿搭 | `setup` → `catalog` → `outfit` |
| 診斷、替換與圖文說明 | `diagnosis` → `repair` → `explanation` |

[查看 demo/](demo/)

</details>

### 共用程式與檔案

| 檔案或資料夾 | 用途 |
|---|---|
| [config.py](config.py) | 路徑、主要超參數與實驗紀錄 |
| [workflow.py](workflow.py) | 執行流程與步驟控制 |
| [mis583_runtime.py](mis583_runtime.py) | VICTOR 版本管理與環境初始化 |
| [models_src/](models_src/) | 關係網路、閘門融合、局部損失與批次取樣器 |
| [prompts/](prompts/) | 視覺屬性抽取與推薦說明提示詞 |
| [results/](results/) | 原始實驗結果與示範圖片 |
| [requirements.txt](requirements.txt) | Python 套件依賴 |

### 實驗輸出

資料、快取、模型權重及新實驗結果預設儲存於 `artifacts/`。若要變更儲存位置，請在所有階段使用相同的 `OUTFIT_ROOT`。

```bash
export OUTFIT_ROOT="$HOME/outfit_runs/group08"
```

01 和 02 完成後會分別產生 `01_training.json` 與 `02_repair_and_test.json`，後續程式會依據這些紀錄取得 Run ID、選定模型與各自的最佳輪次。

訓練過程會保留最佳及最終權重，以及 Optuna 第 12 輪延長訓練所需的狀態。目前未提供批次中斷續訓功能。

## 實驗重現注意事項

- 本專案保留原實驗的資料筆數與資料分割檢查。
- Optuna 共執行 10 個 trials，其中 Trial 7 與 Trial 9 延長訓練至 20 個 epochs。若兩組皆未通過驗證集選模條件，程式將停止。
- 測試候選集合依驗證集抽樣規則重建，尚未逐筆比對原始候選集合。
- 本版本重新建立訓練與驗證所需的單件替換索引，將原穿搭及其單件替換樣本安排於同一批次。由於原版未附分組檔，無法確認分組順序與原實驗完全相同。
- 模組化版本已檢查 Python 語法、執行入口、步驟間的資料傳遞及小型配對範例，尚未在 GPU 上完整重跑。

## 資料與參考實作

- [Polyvore Outfits Dataset](https://huggingface.co/datasets/mvasil/polyvore-outfits)
- [VICTOR: Visual Incompatibility Detection with Transformers and Fashion-specific Contrastive Pre-training](https://doi.org/10.1016/j.jvcir.2022.103741)
- [VICTOR & FLIP Official Implementation](https://github.com/stevejpapad/Visual-InCompatibility-Transformer/tree/5a8a765c5e304c13b20b2992dd52a6aa9a26e59b)
- [OpenAI CLIP](https://github.com/openai/CLIP)
- [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)