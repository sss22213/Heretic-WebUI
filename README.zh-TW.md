# Heretic WebUI

[English](README.md) | 繁體中文

以 [p-e-w/heretic](https://github.com/p-e-w/heretic) 為核心的模型 abliteration WebUI。介面可建立任務、調整常用參數、串流執行日誌、取消處理，並將模型與 checkpoint 保存在主機上。

## 系統需求

- Linux 與 Docker Engine 24+
- Docker Compose v2
- NVIDIA GPU、驅動程式與 NVIDIA Container Toolkit
- 足夠的 VRAM、RAM 與磁碟空間。模型合併所需 RAM 可能顯著高於 4-bit 分析階段。

## 啟動

`upstream-heretic/` 直接保存 Heretic source snapshot，不使用 Git submodule；一般 `git clone` 即可取得完整專案。

若要改在租用的 GPU 上執行，見 [RunPod 部署指南](docs/runpod.md)。

```bash
cp .env.example .env
# 私有或 gated 模型才需要在 .env 填入 HF_TOKEN
# 若主機使用者不是 1000:1000，請一併修改 PUID/PGID
docker compose up --build -d
```

開啟 <http://localhost:8000>。查看服務日誌：

```bash
docker compose logs -f webui
```

## 匯入 Ollama

「匯入 Ollama」頁面會列出 `outputs` 中權重完整的合併模型。一般架構可透過 Ollama API 直接上傳 Safetensors；Gemma 4 Unified 與 Qwen3.5/3.6 系列等 Ollama 無法可靠匯入的架構，會自動在 WebUI Container 內使用 llama.cpp 轉成 BF16 GGUF，再依選項量化為 2-bit `Q2_K`、3-bit `Q3_K_M`、4-bit `Q4_K_M`、6-bit `Q6_K` 或 8-bit `Q8_0`，最後以相同的 blob API 傳送。若手動強制選擇 Safetensors，而該組合已知會產生無法載入的模型（例如 Ollama 0.31.2 搭配 Qwen3.5/3.6），會在上傳前直接拒絕並說明原因。Ollama 可以位於另一個 Container，兩邊不需要共享模型 volume。

預設連線到 `http://host.docker.internal:11434`。請讓 Ollama Container 對主機發布 `11434` port，或在 `.env` 將 `OLLAMA_BASE_URL` 改成兩個 Container 都能解析的同一 Docker network 位址，例如：

```dotenv
OLLAMA_BASE_URL=http://ollama:11434
```

也可以在匯入頁面針對單次任務修改 API 位址。WebUI 會計算每個檔案的 SHA-256，略過 Ollama 已有的 blobs，並以串流方式傳輸大型權重；可選擇自動判斷、強制直接匯入 Safetensors，或強制轉換 GGUF。

GGUF 產物暫存在 `outputs/.gguf/<output-name>/`。轉換先寫入 `.partial`，成功後才原子改名；服務中斷後不會沿用不完整檔案。量化完成後預設刪除大型 BF16 中間檔，也可以在頁面勾選保留，方便日後產生不同量化。轉換尖峰空間約為原始模型大小加上量化輸出大小；開始前會先檢查可用磁碟空間。

Qwen3.5/3.6 VL 等多模態 output 會以純文字方式轉換：轉換器會略過視覺塔張量，產出的 Ollama 模型不支援影像輸入。若 `config.json` 宣告了多 token 預測層（`mtp_num_hidden_layers`），轉換會自動加上 `--no-mtp` — Heretic 經 Transformers 讀寫後會遺失 `mtp.*` 權重，若 GGUF 仍宣告該層將無法載入。

Docker image 在建置時會從 llama.cpp 編譯 `llama-quantize` 並安裝轉換器依賴。預設固定在已確認支援 `Gemma4UnifiedForConditionalGeneration`、`Qwen3_5ForConditionalGeneration` 與 `Qwen4MoeForConditionalGeneration` 的 commit `fac2b1567e5ad734819fb2d30287d7e64721255d`（tag `b13016`）。這個版本新轉出的 GGUF 需要較新的 Ollama 才載得進去：Qwen3.5 系列（含 3.6／3.8）需要 0.40.18 以上，Qwen4 需要 0.40.21 以上；Ollama 版本不足時，匯入會在開始轉換前就停下來說明（先前已轉好的 GGUF 不受影響）。Qwen4 另外需要原始 repo 的 `tokenizer-compat/` 資料夾在 output 內，合併時以 Hugging Face model ID 當基底就會一併帶入；也可用 build argument 指定其他 llama.cpp branch、tag 或 commit：

```bash
docker compose build --build-arg LLAMA_CPP_REF=master webui
docker compose up -d webui
```

Gemma 4 需要 Transformers 5。映像不會直接安裝 llama.cpp 的通用 requirements，因為其 CPU PyTorch、Transformers 4 與 NumPy 1 pins 會破壞 Heretic 的 CUDA 環境；`requirements-gguf.txt` 只補上 converter 尚缺的 tokenizer/protobuf 套件，其餘沿用 Heretic 環境。

`llama-quantize` 使用 CPU OpenMP 執行量化，因此 runtime image 也會安裝 `libgomp1`。若從未包含此套件的舊 image 更新，必須重新 build，單純 restart Container 不會安裝新的系統套件。

匯入時可直接編輯 Modelfile。支援 `FROM .`、`PARAMETER`、`TEMPLATE`、`SYSTEM`、`LICENSE`、`MESSAGE`、`RENDERER` 與 `PARSER`；後端會先驗證語法，再轉成 Ollama 新版 `/api/create` 的對應欄位。完整 output 的來源已由模型選單決定，因此 `FROM` 必須保持為 `.`，且不支援 `ADAPTER`。

`RENDERER` 與 `PARSER` 用來指定 Ollama 內建的對話模板與回應解析器（例如 `RENDERER qwen3.5` 搭配 `PARSER qwen3.5`）。較新的架構在匯入 GGUF 時 Ollama 不會自動指派 renderer，若未使用這兩個指令（或自行撰寫 `TEMPLATE`），模型會退回預設的 `{{ .Prompt }}` 模板；使用原生 renderer 也能讓思考型模型的 `<think>` 內容被正確解析。

建立任務時也可以在 WebUI 的「HF Hub Token」欄位填入 read token。若有填入，該任務會用此 Token 下載 private 或 gated 模型，並以 `0600` 權限保存到 `/data/hf_token`；因為 `/data` 對應主機的 `./data`，容器重啟或重建後仍可沿用。Token 不會出現在任務紀錄、TOML 或日誌中。再次輸入可取代已保存的 Token；留空時依序使用已保存的 Token、容器的 `HF_TOKEN`，否則匿名下載。

## LoRA 管理

「LoRA 管理」頁面可以直接輸入 Hugging Face repository ID 下載 Safetensors 或 GGUF adapter。私有與 gated repository 會沿用上述 HF Token；下載先放在隱藏的 `.partial` 目錄，驗證含有完整 adapter 後才加入模型庫。若 GGUF repository 提供多個量化檔，建議指定單一檔名，避免全部下載。

匯入時需指定 Ollama 內已有、且與 adapter 訓練時相同的基底模型。若 `adapter_config.json` 含有 `base_model_name_or_path`，介面會自動帶入供確認。WebUI 會把 adapter 上傳至 Ollama blob API，再以 `/api/create` 的 `from` 與 `adapters` 建立新模型。Ollama 官方目前支援 Llama、Mistral 與部分 Gemma Safetensors adapter，也可使用 GGUF adapter；基底模型不符或不同量化方式的 QLoRA 可能產生不正常結果。

Ollama 的 adapter 轉換器只支援少數架構（Llama、Mistral、Gemma 系列），其他 Safetensors adapter 匯入時會回報 `unsupported architecture`。此時可改用「合併為完整模型」表單：以 PEFT 在 CPU 上將 LoRA 合併進本機基底 output，產生新的完整模型寫入 `./outputs`，再走一般的「模型與 Ollama」流程匯入（含 GGUF 轉換）。介面會自動比對 adapter 的 `base_model_name_or_path` 與本機 outputs、帶入建議基底，並在 adapter 需要合併時顯示提示；基底欄位也可直接輸入 `/models` 內的本機模型路徑，或 Hugging Face model ID（`org/repo`）：合併時會先把基底下載至 HF 快取（支援續傳、使用已儲存的 token）再進行合併；找不到相符的本機 output 時，介面會自動帶入 adapter 記錄的 HF 基底。Ollama 模型（GGUF）無法作為合併基底，輸入 Ollama 標籤會顯示說明錯誤。合併期間約需相當於基底模型大小的 RAM 與磁碟空間。基底模型的權重大到可用 RAM 載不下時，合併會改成只改寫 adapter 影響到的張量、其餘權重檔原樣複製，不論模型多大都只需要幾 GB 的 RAM。附有 `expert_ablation.safetensors` 的 adapter（低 VRAM MoE 模式的輸出）一律用這種方式合併，並把 routed experts 的消融一併寫進權重檔；覆寫 `lora_alpha` 時這部分的強度會同比例調整。

刪除 LoRA 只會移除 `/data/loras/<name>` 的本機 adapter，不會自動刪除已建立的 Ollama 模型。正在下載或匯入的 LoRA 會拒絕刪除。

## 跑分評測（LM Evaluation Harness）

「跑分評測」頁面以 EleutherAI 的 [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) 對模型執行標準評測，提供兩種後端：

- **本機 Safetensors（Transformers）**：把 `./outputs` 內權重完整的 output、`/models` 內的本機模型，或 Hugging Face model ID（會下載至共用快取）載入 GPU 評測。支援所有 lm-eval 任務，包含選擇題（loglikelihood）類型。
- **Ollama 模型（GGUF，經 API）**：透過 Ollama 的 OpenAI 相容 API（`local-chat-completions`）直接評測已部署的模型，分數反映實際使用的量化 GGUF 版本。頁面會列出 Ollama 內可用的模型，開始前也會先確認模型存在。由於該 API 不提供 logprobs，此模式只支援生成式任務（例如 `gsm8k`、`gsm8k_cot`、`minerva_math`、`bbh_cot_fewshot`、`mgsm_native_cot_zh`、`drop`、`triviaqa`、`nq_open`）；`hellaswag`、`mmlu` 等選擇題任務請改用 Safetensors 後端。此模式會自動中和任務定義的 completion 式停止字串（如 gsm8k 的 `Question:`）— Ollama 會把停止字串套用在原始 token 流上，推理模型的思考內容會誤觸而在給出答案前被切斷。

常用任務（`hellaswag`、`arc_easy`、`arc_challenge`、`winogrande`、`piqa`、`mmlu`、`gsm8k`、`truthfulqa_mc2`）可直接勾選，也可手動輸入任何 lm-eval 任務名稱。可調選項：

- **載入量化**：預設 `bitsandbytes 4-bit`，可讓大型模型放進有限 VRAM；`BF16` 約需 2×參數量的 VRAM。兩者分數會略有差異，比較模型時請使用相同設定。
- **Few-shot 數**：留空使用各任務預設值。
- **題數上限（每任務）**：快速比較時可限制題數；正式分數請留空跑完整資料集。
- **Batch size**：`0` 代表由 lm-eval 自動偵測。
- **最大生成 tokens**：覆寫各任務的預設生成額度（`--gen_kwargs max_gen_toks`）。推理（thinking）模型必填 — 任務預設額度（多為 256 tokens）會被思考內容整個佔滿，最終答案為空而得 0 分，建議設 2048 以上。
- **保存每題輸出**：加上 `--log_samples`，把每題的模型回應寫入 results 目錄旁，方便逐題檢查。

評測與 Heretic 任務共用 GPU，同一時間只能執行其中一項。評測資料集會從 Hugging Face 下載並快取於 `/data/huggingface`。

每次評測會即時串流日誌，完整的 lm-eval 結果 JSON 保存在 `data/evals/<run-id>/results/`。評測紀錄清單顯示各任務的主要指標（省略 stderr 與 alias），並可逐筆刪除；服務重啟時中斷的評測會標記為失敗。

## Heretic 版本管理

「Heretic 版本」頁面會顯示 Active Slot 與 commit，並可手動檢查官方 `origin/master`、更新至最新版，以及用「退回上一個版本」按鈕切回更新前的 Slot。每次成功更新只保留一個 rollback point。

版本存放在 `/data/heretic_slots/A` 與 `/data/heretic_slots/B`。更新時只會重建 Inactive Slot：checkout 官方 commit、依檔名順序套用 `patches/heretic/*.patch`、執行 Python compile 與 import smoke test；全部成功後才以原子寫入 `heretic_version.json` 的方式切換 Active Slot。任何步驟失敗都不會修改現行 Slot。

新任務會將建立當下的 slot 與 commit 寫入任務 metadata，執行期間固定從該 Slot 的 `src` 載入 Heretic。master channel 會拿 Active Slot 的 `pyproject.toml` 與 `uv.lock` 跟 image 內建的 `upstream-heretic/` snapshot 比對；兩者不同時，介面會要求重新建置以安裝相符依賴，image 一致後提示會自動消失（ara channel 的依賴宣告自成一套，仍沿用與上一個 Slot 比對的方式）：

```bash
docker compose up --build -d
```

版本切換會在有 Heretic 任務執行時拒絕操作。系統不會排程檢查或自動更新，只有使用者按下按鈕並確認後才會連線與切換版本。

本專案對 Heretic 的修改以 patch 形式放在 `patches/heretic/`，套用在每個上游 commit 之上：

| Patch | 用途 |
|---|---|
| `0001-gemma4-offload-save.patch` | 合併匯出 offload 到 CPU 或磁碟的 Gemma 4 Unified 模型時，改用目前 Transformers 的格式儲存，避免匯出時查找失敗。 |
| `0002-evaluate-without-thinking.patch` | 新增 `disable_thinking` 設定：擷取方向、評分，以及自動偵測 Chain-of-Thought response prefix 時，都以 `enable_thinking=False` 套用 chat template。 |
| `0003-keep-invocation-automation-keys.patch` | 從既有 checkpoint 繼續時（例如重新匯出 Pareto front 上的其他 trial），`trial_index`、`checkpoint_action`、`model_action`、`export_strategy`、`max_shard_size` 以這次執行的值為準，不會被 checkpoint 內存的值蓋掉。 |
| `0004-trust-remote-code-setting.patch` | 補回 Heretic 2.x 拿掉的 `trust_remote_code` 設定（2.x 改成在終端機互動詢問，沒有終端機的任務無法回答）。任務表單開啟「信任模型 repo 的自訂程式碼」時，tokenizer、processor 與模型載入都會執行 repo 內附的程式碼；此設定不會存進 checkpoint 或 `reproduce.json`。 |
| `0005-low-vram-moe-loading.patch` | 新增 `low_vram_moe` 設定，給 routed experts 以三維張量融合存放的 MoE 模型（Qwen4 系列）使用。bitsandbytes 無法量化這種張量，所以這類模型需要遠超過消費級顯卡的 VRAM。開啟後 experts 在載入時壓成 4-bit，forward 時只還原當下 token 實際被分派到的 experts，模型自己排除在裝置配置之外的參數（Qwen4 的逐層 n-gram 查表）則留在系統 RAM。這樣載入的模型 Heretic 會拒絕合併，請改匯出 adapter。 |
| `0006-ablate-packed-routed-experts.patch` | 讓 Abliteration 連 0005 壓成 4-bit 的 routed experts 一起消融。PEFT 包不了三維融合張量，所以改成在 experts 的輸出上移除拒絕方向（數學上等同把每個 expert 的 `down_proj` 換成 `W − w·v·vᵀ·W`，不做 row normalization），權重強度是獨立的 `mlp.experts.down_proj` 搜尋參數。這部分不在 LoRA 內，匯出 adapter 時另存成 `expert_ablation.safetensors`，由 WebUI 的合併寫回權重檔。 |
| `0007-ablate-thinking-direction.patch` | 新增 Abliteration 設定 `thinking_direction`。以 `enable_thinking=True`、不加 response prefix 的 chat template 再量一次殘差方向，每層的方向正交化後當成一個投影一起消融（`W − w·Vᵀ·V·W`，`V` 的每一列是一個方向）：LoRA adapter 多一個 rank，壓成 4-bit 的 routed experts 也同步，`expert_ablation.safetensors` 改為每個方向存一列。已落在其他方向張成空間內的方向不會重複加入。 |
| `0008-fixed-direction-scope-and-seed-trials.patch` | 新增 Abliteration 設定 `direction_scope`（`search`、`global`、`per layer`）：固定範圍後它就不再是 study 的搜尋參數，選 `per layer` 時 direction index 也不再取樣。新增設定 `seed_trials`：新的 study 在開始取樣前先評估的參數組，透過 Optuna 的 enqueue 進行，所以計入 trial 數，也會被取樣器拿來學習；續跑時已排入但尚未執行的 trial 不會被算成已執行。 |

這些 patch 以 Heretic 2.x（上游 `a14b8543537b50ce8db4db7eaae4eb295d5d5142`）為基準，無法套用到更舊的 commit。每個 patch 都必須成功套用，或被判定為上游已包含（記錄為 `included_upstream`），更新才算成功；若無法套用則候選 Slot 驗證失敗，Active Slot 保持不變。patch 檔案變更後，必須先更新 Active Slot 才能建立新任務。

停止服務不會刪除模型、checkpoint 或任務紀錄。中斷中的任務不會自動接回原程序；服務恢復後可在任務紀錄中重試：

```bash
docker compose down
```

若任務因模型載入或匯出錯誤而失敗，可在任務紀錄中按「重試任務」。重試會沿用同一份 config 與 checkpoint；已完成的最佳化 trials 不需重新計算。

## 儲存目錄

| 主機路徑 | 容器路徑 | 用途 |
|---|---|---|
| `./data` | `/data` | Hugging Face cache、下載的 LoRA、checkpoint、任務、日誌與評測結果 |
| `./data/heretic_slots` | `/data/heretic_slots` | Heretic A/B source slots |
| `./data/heretic_upstream` | `/data/heretic_upstream` | 執行時從官方來源建立的 Git cache |
| `./outputs` | `/outputs` | Heretic 完成的模型或輸出 adapter |
| `./models` | `/models` | 唯讀本機來源模型 |
| `./upstream-heretic` | `/app/upstream-heretic` | 直接 vendored 的 Heretic source snapshot |

`./outputs/.gguf` 位於同一個持久化 outputs volume，存放已完成的 GGUF 與轉換中間檔。

WebUI 提供繁體中文、簡體中文、英文與日文。語言選擇同時保存於瀏覽器及 `/data/settings.json`，因此重新整理頁面或重啟 Container 後仍會沿用。

「模型與 Ollama」頁面的模型庫可以手動刪除已完成輸出。刪除前會顯示二次確認，並同時清理該 output 的 Safetensors 與 `outputs/.gguf/<output-name>`；正在執行 Heretic 或 Ollama 匯入的模型會拒絕刪除。刪除後原任務仍保留為完成狀態，並記錄其 output 已被移除。

若要處理本機模型，放入 `./models`，再於 WebUI 使用 `/models/<資料夾>`。單一 GPU 工作站一次只允許一個執行中任務。

## 選項說明

- `bnb_4bit`：降低載入與分析所需 VRAM；完整模型匯出仍可能需要大量系統 RAM。
- `低 VRAM MoE 模式`：讓 Qwen4 系列能在單張顯卡上跑。routed experts 以 4-bit 放在 GPU，模型的 n-gram 查表（Qwen4-35B-A3B 約 42 GB）放在系統 RAM，VRAM 需求從約 70 GB 降到約 20–25 GB。可搭配任一種載入量化，必須選 `adapter` 匯出，且只支援一般任務（master channel）。routed experts 也會一起消融（上游 Heretic 在這類模型上只改注意力輸出與 shared expert）；這部分 LoRA 存不了，會另存在 adapter 目錄的 `expert_ablation.safetensors`，所以匯出的 adapter 必須經「合併為完整模型」才是完整結果，不能單獨當 LoRA 使用。
- `同時消融開思考時的拒絕方向`：給有思考開關的模型用。這類模型直接回答與先思考時，可能沿不同的方向拒絕，只消融前者，後者仍在。開啟後會在開思考的格式下再量一次拒絕方向，每層的兩個方向用同一組權重一起消融。量測只讀提示結尾的內部狀態，不會生成思考內容：整個任務多花不到一分鐘，評分方式與最大回應 tokens 都不變。以 Qwen4-35B-A3B 實測：兩組方向的餘弦相似度平均只有 0.34；拿只消融一個方向的 400-trial 搜尋最佳權重（拒答 27/100、KL 0.069），改成每層兩個方向一起消融後是 7/100、KL 0.119。只支援一般任務（master channel）；沒有思考開關的模型不需要開啟。
- `方向範圍`：每個 trial 可以用哪一種拒絕方向消融。`由搜尋決定` 是 Heretic 原本的行為：每個 trial 自己在「所有層共用一個方向」（`全域方向`）與「每層用自己的方向」（`每層各自的方向`）之間選。最佳化器可能在隨機取樣階段後就放棄其中一種，之後再也不拿好的權重去試；固定範圍可以讓所有 trial 都花在那一種上。實例：開啟「同時消融開思考時的拒絕方向」的 Qwen4-35B-A3B 400-trial 搜尋，放任搜尋時只試了 31 次每層方向（全在前 100 個 trial 內），最後停在拒答 14/100（KL 0.119）；而把先前搜尋到的權重改用每層各自的兩個方向，同樣的 KL 下是 7/100。只支援一般任務（master channel）。
- `起始 trial 來源`：選一個同模型的既有任務，新的搜尋從它的結果起跑。新任務會先用自己的設定與方向範圍，評估那個任務最好的 8 個 trial（在拒答數與 KL 上都沒有被其他 trial 贏過的那些，拒答少的優先），最佳化器再從這些結果往下找，不必從隨機取樣重來。這些 trial 計入任務的 trial 數。參數會存在新任務裡，之後刪掉來源任務也不影響。只支援一般任務（master channel）。
- `merge`：輸出可直接由 Transformers 載入的完整模型。
- `adapter`：只輸出 abliteration LoRA，磁碟與合併 RAM 需求較低。
- `Trials`：Heretic 的 Optuna 最佳化次數。上游預設為 200。
- `Batch size = 0`：由 Heretic 自動測試硬體後決定。

## 開發與測試

後端是 FastAPI，正式執行固定使用單一 worker，因為任務狀態與子程序由該 worker 管理。

```bash
python -m pip install -r requirements-web.txt pytest
python -m pytest -q tests/
```

請在 repository 根目錄以 `python -m` 執行，`app` package 才能被 import；並明確指定 `tests/`：`upstream-heretic/tests/` 是 Heretic 自己的測試，需要 PyTorch 與完整的 Heretic 依賴。

API 文件位於 <http://localhost:8000/api/docs>。

## 上游與授權

本專案以 [p-e-w/heretic](https://github.com/p-e-w/heretic) 為上游來源，`upstream-heretic/` 直接保存其 source snapshot，不是 Git submodule。目前整合的是上游 commit [`a14b8543537b50ce8db4db7eaae4eb295d5d5142`](https://github.com/p-e-w/heretic/commit/a14b8543537b50ce8db4db7eaae4eb295d5d5142)（Heretic 2.x）的原始內容，不含本專案的 patch。Image 以 `pip install -e` 安裝這份 snapshot，因此它的 `pyproject.toml` 決定所有 Slot 可用的 Python 依賴；任務本身執行的是 Active Slot 的程式碼。若要把 master Slot 更新到依賴有變動的上游 commit，請先同步這份 snapshot 並重建 image。手動 A/B 更新器會在執行時從同一官方 repository clone 至 `/data/heretic_upstream`。Heretic 與本 WebUI 依 AGPL-3.0-or-later 授權；上游著作權與完整授權文字見 `upstream-heretic/LICENSE`。

此工具會改變模型行為。請自行確認來源模型授權、資料集條款與實際用途符合所在地法律及部署政策。
