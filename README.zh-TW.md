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

量化類型要配合匯入路徑，因為兩條路徑由不同的程式量化：

| 匯入路徑 | 由誰量化 | 類型 |
| --- | --- | --- |
| GGUF | WebUI Container 內的 llama.cpp | `Q2_K`、`Q3_K_M`、`Q4_K_M`、`Q6_K`、`Q8_0` |
| Safetensors | Ollama 自己 | `int4`、`nvfp4`、`mxfp4`（4-bit），`int8`、`mxfp8`（8-bit） |

Ollama 從 0.34.1 起不再把 Safetensors 轉成 GGUF，Safetensors 路徑只接受第二列的類型：Ollama 0.40.21 在這條路徑收到 `Q4_K_M` 會回 `unsupported quantize type`，而且是所有檔案都上傳完之後才回。所以 WebUI 會在轉換或上傳之前就拒絕不相符的組合：GGUF 路徑搭配 Ollama 的類型，或 Ollama 0.34.1 以上的 Safetensors 路徑搭配 `Q` 系列（更舊的 Ollama 則照選擇送出）。表單會顯示這次匯入走哪一條路徑；確定是 GGUF 路徑時，Ollama 的類型無法選取。

走 Safetensors 路徑匯入的模型在 Ollama 裡仍是 Safetensors 格式，由 Ollama 的 MLX 引擎執行；視覺模型的影像編碼器也由它從同一份權重讀取，所以這條路徑沒有 projector 可附加，表單會把該選項關閉。匯入完成只代表 Ollama 接受並量化了權重，使用前請先實際試過：在 Ollama 0.40.21 搭配 NVIDIA GPU 上，合併後的 `meta-models/Muse-Glimmer-1.5-30B` 以 `nvfp4` 匯入，7 分鐘建立完成、也能載入（24 GB），但不論有沒有套用 chat template，生成的都只是雜訊。

預設連線到 `http://host.docker.internal:11434`。請讓 Ollama Container 對主機發布 `11434` port，或在 `.env` 將 `OLLAMA_BASE_URL` 改成兩個 Container 都能解析的同一 Docker network 位址，例如：

```dotenv
OLLAMA_BASE_URL=http://ollama:11434
```

也可以在匯入頁面針對單次任務修改 API 位址。WebUI 會計算每個檔案的 SHA-256，略過 Ollama 已有的 blobs，並以串流方式傳輸大型權重；可選擇自動判斷、強制直接匯入 Safetensors，或強制轉換 GGUF。

模型來源選「從 Hugging Face 下載並匯入」時，WebUI 會先取得 repo 的檔案清單，再提供兩種路徑：

- **下載 Safetensors 自行轉換**：repo 根目錄要有 `model.safetensors` 或 `model.safetensors.index.json`，下載後存入 `./outputs`，之後可重複匯入不同量化。根目錄沒有的 repo 會在下載前就被拒絕，訊息會說明 repo 裡有什麼（可直接選用的現成 GGUF，或只放在子資料夾、不支援匯入的 Safetensors）。
- **現成 GGUF**：列出 repo 內所有 `.gguf`（含子資料夾），選定的檔案不轉換、不量化，直接上傳至 Ollama。分片的 GGUF（`<名稱>-00001-of-0000N.gguf` 一組）列為一個選項並顯示總大小與分片數；匯入時會下載全部分片，用 llama.cpp 的 `llama-gguf-split --merge` 合併成單一檔再上傳。分片與合併檔會同時存在一段時間，開始前會先確認約有兩倍檔案大小的可用空間。合併先寫入 `.partial`，成功後才改名；合併成功後刪除分片，失敗時保留分片讓重試不必重新下載（SHA-256 仍與 repo 清單相符的分片才會沿用）。所有分片都從取得清單當下的那個 commit 下載，下載期間 repo 被重新上傳，也不會把兩次上傳的分片混在一起。合併檔放在 `outputs/.gguf/<org>--<repo>/.merged/<分片組>/`，與 repo 本身的檔案分開（分片組旁若有同名的單一檔 `X.gguf`，兩者互不影響），旁邊附一份記錄來源分片（路徑、大小、SHA-256）的檔案。保留的合併檔只有在這份記錄與 repo 目前列出的分片組完全相符時才會沿用；不符時（例如作者重新上傳了這組分片）會刪除並重新下載合併。清單上缺分片的組不能選。

視覺 projector（`mmproj`）與 LoRA adapter 依檔名標示、排在模型之後；檔名可能判斷錯，所以仍可選取，但會顯示警告。上傳前 WebUI 會讀取 GGUF header（分片組讀第一個分片，在下載其餘分片之前），`general.type` 宣告為 adapter 或 projector（或只是分片組中單獨一片）的檔案會被拒絕並刪除已下載的檔案。瀏覽器送來的檔名只有在符合伺服器重新取得的 repo 清單時才會使用，所有路徑都限制在 `outputs/.gguf/<org>--<repo>/` 之內。下載的 GGUF 在匯入後會刪除，勾選「保留下載的 GGUF」則保留。

合併需要 `llama-gguf-split`，加入這個工具之前建置的 image 沒有它：此時頁面會把分片組標示為需重建 image，伺服器也會拒絕匯入，重建 image（`docker compose up --build -d`）後即可使用。目前不支援把 repo 內的 `mmproj` 檔一併附加到匯入的模型。

GGUF 產物暫存在 `outputs/.gguf/<output-name>/`。轉換先寫入 `.partial`，成功後才原子改名；服務中斷後不會沿用不完整檔案。量化完成後預設刪除大型 BF16 中間檔，也可以在頁面勾選保留，方便日後產生不同量化。轉換尖峰空間約為原始模型大小加上量化輸出大小；開始前會先檢查可用磁碟空間。

Qwen3.5/3.6 VL 等多模態 output 會以純文字方式轉換：轉換器會略過視覺塔張量，產出的 Ollama 模型不支援影像輸入。若 `config.json` 宣告了多 token 預測層（`mtp_num_hidden_layers`），除非勾選「帶入原始 MTP head」（見下方），轉換會自動加上 `--no-mtp` — 經 Transformers 讀寫後存下的模型會遺失 `mtp.*` 權重，若 GGUF 仍宣告該層將無法載入。

#### 帶入原始 MTP head

Qwen4 附有多 token 預測（MTP）head：31 個 `mtp.*` 張量，Ollama（0.40.21 以上）用它預先草擬幾個 token，再一次驗證。它只讓生成變快，有沒有它輸出都一樣。勾選「帶入原始 MTP head」後，轉換會保留這個 head，GGUF 會像 Ollama 官方的 `qwen4` 模型一樣多一層 `blk.N.*` 並帶有 `nextn_predict_layers`，Modelfile 也會加上 `PARAMETER draft_num_predict 4`（模型內嵌的 head 要設定這個參數 Ollama 才會草擬；你自己寫的值，包括 `0`，會照原值使用）。這個選項預設關閉，關閉時一切照舊。

- **何時可用**：只限 config 宣告了 MTP 層的 `Qwen4MoeForConditionalGeneration` 模型，而且只適用由 WebUI 自行轉換的 GGUF 路徑（本地 output，或從 Hugging Face 下載的 Safetensors），現成的 repo GGUF 不適用。不適用時表單會停用這個選項並說明原因。
- **head 從哪裡來**：模型自己的 Safetensors 若已含 `mtp.*` 張量（以「LoRA 管理 → 合併」直接改寫權重檔合併的 output 會保留它們，有附上它們的 repo 也是），就直接使用。否則從基底模型取用：WebUI 先查建出這個 output 的 LoRA 合併紀錄或匯出合併模型的 Heretic 任務紀錄，再查模型卡的 `base_model`。Hugging Face 上的基底優先讀本機快取，缺少時只下載存放 `mtp.*` 的分片（使用已儲存的 HF Token）。`mtp.*` 張量會逐位元組複製到 `outputs/.gguf/<output>/` 下轉換用暫存視圖裡的一個額外 Safetensors 檔，原始 output 永遠不會被修改。找不到基底、基底沒有 `mtp.*` 張量，或基底的架構及決定 head 形狀的 config 值與此模型不同時，匯入會在開始轉換前就停下來說明。
- **檔案**：含 head 的 GGUF 命名為 `<output>-MTP-BF16.gguf` 與 `<output>-MTP-<量化>.gguf`，因此不會被沒勾選的匯入沿用，反之亦然；刪除 output 時一併刪除。
- **修改過的模型**：head 是對原始模型訓練的，在 abliterate 或微調過的模型上，草擬被接受的比例可能比原始模型低，加速幅度也會小一些。
- **確認是否生效**：模型載入時 Ollama 的伺服器日誌會出現 `adding speculative implementation 'draft-mtp'`，每次回覆後會出現 `draft acceptance = …`；若出現 `no implementations specified for speculative decoding`，代表此模型沒有啟用草擬。

Docker image 在建置時會從 llama.cpp 編譯 `llama-quantize` 與 `llama-gguf-split` 並安裝轉換器依賴。預設固定在 commit `22089e2be17c78565b3a63f3d3a2285ff008f83e`（tag `b13494`，也就是 Ollama 0.40.25 內建的 llama.cpp）。這是第一個能轉出 Muse Glimmer 1.5（帶 `use_ij_pos_encoding` 的 `MuseGlimmerForConditionalGeneration`）視覺 projector 的版本：1.5 有自己的 projector 類型 `muse-glimmer-1.5`，先前固定的版本（`b13016`）寫出的是 1.0 的類型。這個 projector 另外以 f32 轉出（`<名稱>-mmproj-F32.gguf`，30B 模型約 7.2 GiB），其他模型的都是 f16：Ollama 0.40.25 內建的 llama.cpp 在權重是 f16 時會以半精度執行這個視覺編碼器，算出的影像嵌入不是有限值，模型對每張圖都只回同一個重複的 token（`prediction aborted, token repeat limit reached`），之後連純文字也失敗，要重新載入才恢復（llama.cpp #35195，`b13514` 起修正）。在 Ollama 0.40.25 搭配 RTX 5090 上，f16 的 projector 每張圖都失敗，f32 的則能正確讀圖，不論圖放在使用者訊息或附在工具結果上。這類模型先前匯入留下的 f16 projector，會在轉出 f32 的之後移除。與先前的版本相比，轉換器對 `Qwen4MoeForConditionalGeneration`、`Qwen3_5ForConditionalGeneration` 與 Muse Glimmer 1.5 文字模型描述的張量與 metadata 完全相同（各以一個模型 `--dry-run` 比對）。`Gemma4UnifiedForConditionalGeneration`，以及 GGUF 格式在這段期間變動過的 `Qwen3_5MoeForConditionalGeneration`，還沒有用這個版本轉換過。這個版本新轉出的 GGUF 需要較新的 Ollama 才載得進去：Qwen3.5 系列的 dense 模型（含 3.6／3.8）需要 0.40.18 以上，它的 MoE 模型需要 0.40.25 以上，Qwen4 需要 0.40.21 以上，Muse Glimmer 1.5 的 projector 需要 0.40.25 以上；Ollama 版本不足時，匯入會在開始轉換前就停下來說明（先前已轉好的 GGUF 不受影響）。先前轉好的視覺 projector 是例外：只有由 image 內同一版 llama.cpp 轉出的才會沿用（image 會記錄自己的版本，每個 projector 旁的 `mmproj.source.json` 記錄它是哪一版轉出的），否則重新轉換，約需一兩分鐘。Qwen4 另外需要原始 repo 的 `tokenizer-compat/` 資料夾在 output 內，合併時以 Hugging Face model ID 當基底就會一併帶入；也可用 build argument 指定其他 llama.cpp branch、tag 或 commit：

```bash
docker compose build --build-arg LLAMA_CPP_REF=master webui
docker compose up -d webui
```

Gemma 4 需要 Transformers 5。映像不會直接安裝 llama.cpp 的通用 requirements，因為其 CPU PyTorch、Transformers 4 與 NumPy 1 pins 會破壞 Heretic 的 CUDA 環境；`requirements-gguf.txt` 只補上 converter 尚缺的 tokenizer/protobuf 套件，其餘沿用 Heretic 環境。

`llama-quantize` 使用 CPU OpenMP 執行量化，因此 runtime image 也會安裝 `libgomp1`。若從未包含此套件的舊 image 更新，必須重新 build，單純 restart Container 不會安裝新的系統套件。

匯入時可直接編輯 Modelfile。支援 `FROM .`、`PARAMETER`、`TEMPLATE`、`SYSTEM`、`LICENSE`、`MESSAGE`、`RENDERER` 與 `PARSER`；後端會先驗證語法，再轉成 Ollama 新版 `/api/create` 的對應欄位。完整 output 的來源已由模型選單決定，因此 `FROM` 必須保持為 `.`，且不支援 `ADAPTER`。

`RENDERER` 與 `PARSER` 用來指定 Ollama 內建的對話模板與回應解析器（例如 `RENDERER qwen3.5` 搭配 `PARSER qwen3.5`）。較新的架構在匯入 GGUF 時 Ollama 不會自動指派 renderer，若未使用這兩個指令（或自行撰寫 `TEMPLATE`），模型會退回預設的 `{{ .Prompt }}` 模板；使用原生 renderer 也能讓思考型模型的 `<think>` 內容被正確解析。

建立任務時也可以在 WebUI 的「HF Hub Token」欄位填入 read token。若有填入，該任務會用此 Token 下載 private 或 gated 模型，並以 `0600` 權限保存到 `/data/hf_token`；因為 `/data` 對應主機的 `./data`，容器重啟或重建後仍可沿用。Token 不會出現在任務紀錄、TOML 或日誌中。再次輸入可取代已保存的 Token；留空時依序使用已保存的 Token、容器的 `HF_TOKEN`，否則匿名下載。

### 編輯已完成模型的系統提示詞

在「模型與 Ollama」選擇模型旁的「編輯系統提示詞」。可直接修改文字，或用「清空」移除預設提示詞。儲存前請確認模型名稱。

- **已儲存模型**的「儲存變更」會直接更新這份模型的對話模板，權重維持原樣。Muse 1.5 保留日期與推理規則，Qwen4 同步更新原生編碼器與相容模板。支援能辨識預設提示詞位置的模板。若模型使用中、模板無法辨識或已被其他人變更，系統會停止儲存。
- 可用「帶入上一版」檢查之前的提示詞，再按「儲存變更」還原。上一版存於模型目錄下的 `.heretic-previous-prompt.json`。勾選自動帶入後，下次匯入 Ollama 時會填入 `SYSTEM`。舊的 GGUF 會在下次匯入時重新轉換，請預留轉換空間。已發布的 Ollama 模型不會自動更新。
- **Ollama 上的模型**只編輯 `SYSTEM`，不會移除模板與內建指令。輸入新模型名稱並按「另存為獨立模型」，保留原模型並寫入獨立的 GGUF 權重。適用範圍及空間需求同下方的獨立複製。

### 複製獨立模型

在「模型與 Ollama」選擇「複製模型」，輸入新名稱並按「開始複製」。畫面會先估算額外空間，再由伺服器檢查可用容量。一次可複製一個模型。關閉分頁後任務仍會執行，回到本頁即可查看進度。

- **已儲存模型**會把完整 Safetensors 權重、分片、分詞器、提示詞和設定逐檔寫到新資料夾。原資料夾會保留。副本不含外部的 `outputs/.gguf` 快取和任務紀錄。若來源含符號連結或分片指向外部，任務會停止。
- **Ollama 上的模型**支援預設伺服器 `OLLAMA_BASE_URL`，需透過 `OLLAMA_MODELS_DIR` 掛載該伺服器的模型目錄，可唯讀。每份 GGUF 主權重與視覺權重都會加入新的中繼資料識別碼，保留張量數值和量化精度。系統會上傳新權重並驗證檔案與來源分開。無法確認來源或權重格式時會停止。開始上傳後就無法取消。

每個副本約需再占用一份模型的容量。WebUI 會在本機副本內放置隱藏標記 `.heretic-independent-copy`。日後從「本地 output 模型」匯入這份副本時，WebUI 會使用 GGUF，為每次匯入的主模型和視覺權重建立獨立檔案。原模型的匯入選項保持不變。

### Ollama 上的模型

「模型與 Ollama」頁面在「已儲存模型」與匯入表單之間，列出頁面上「Ollama API 位址」那台 Ollama 的全部模型（欄位留空時用伺服器預設的 `OLLAMA_BASE_URL`）：名稱、大小、參數量、量化、模型家族、修改時間，以及是否已載入（含 VRAM 用量與上下文長度），另外顯示 Ollama 版本、模型數與總大小。按「詳細資料」才向 Ollama 的 `/api/show` 查詢：架構、上下文長度、能力、參數、系統提示詞、模板與授權（長文字只顯示前 4,000 字元）、父模型與基底模型。清單在開啟頁面、按「重新整理」、重新命名或刪除後、Ollama 匯入完成後，以及修改位址欄位時載入，不會在背景輪詢。

「刪除」會先跳出確認視窗，列出模型名稱與大小，確認後呼叫 Ollama 的 `DELETE /api/delete`。模型名稱必須與當下重新取得的清單中某一筆完全相同；WebUI 任務正在建立或使用的模型會被拒絕刪除：Ollama 匯入任務正在建立的模型、GGUF（Ollama）評測正在使用的模型，以及 LoRA 匯入任務正在建立或作為基底的模型。任務以模型名稱比對（包含 Ollama 隱含的 `:latest` 與預設 namespace），不論任務使用哪個 Ollama 位址。

「重新命名」會跳出視窗，列出目前的名稱，下方的欄位預先填好這個名稱。Ollama 沒有改名的 API，所以伺服器會先拿目前的名稱比對當下重新取得的清單，再把模型複製成新名稱（`/api/copy`，只是另一份指向同一批 blob 的 manifest，不佔額外磁碟空間），最後刪除舊名稱。輸入時視窗就會檢查新名稱：最多三段，以 `/` 分隔（`主機/namespace/模型`），`:` 之後是 tag；每段與 tag 最長 80 字元，只能用英文字母、數字、`_`、`.`、`-`，不能以 `.` 或 `-` 開頭；不能和目前的名稱相同，也不能是清單上已有的模型。比對方式與 Ollama 相同：不分大小寫，沒有 tag 視為 `:latest`，Ollama 也會把沒有 tag 的名稱列為 `<名稱>:latest`。重新命名絕不會覆寫既有的模型；WebUI 任務正在使用目前或新的名稱時會拒絕。已載入記憶體的模型會以舊名稱繼續載入，直到 Ollama 把它卸載為止；WebUI 其他地方提到舊名稱的紀錄（匯入紀錄、推送到 ollama.com 的紀錄）不會跟著改寫。複製成功但舊名稱沒有刪掉，或無法確認是否刪掉時，兩個名稱可能同時存在：面板會在清單上方顯示伺服器的說明，直到按「知道了」為止，不要的名稱可以直接刪除。複製已送出卻沒有得到確認時，舊名稱不會變動，新名稱則可能已經建立，也可能沒有。

面板對 Ollama 的每次呼叫都有整體的硬性時限，Ollama 變慢、停止或連不到都不會讓 WebUI 卡住：連線被拒、位址無法路由、主機名稱無法解析或解析卡住、伺服器接受連線卻不回應、以極慢速度無止盡地傳送資料，最晚都在時限到時結束，面板顯示「找不到 Ollama」，附上嘗試的位址、原因與「重試」按鈕。HTTP 錯誤或不是 JSON 的回應另外顯示為「Ollama 回應錯誤」。這些呼叫在面板自己的少量工作執行緒上執行（全部最多 6 個、每個位址最多 3 個），端點等待時不佔用處理請求的執行緒。卡在主機名稱解析的呼叫無法中斷，因此在它結束前，對同一位址的後續呼叫會立刻回答「連不到」；工作執行緒全忙時也會立刻回答，不會排隊等待。瀏覽器端比伺服器時限多等 4 秒，面板不會一直停在載入中。

| 環境變數 | 預設（秒） | 時限對象 |
|---|---|---|
| `OLLAMA_MANAGER_LIST_TIMEOUT` | `5` | 模型清單（`/api/tags`、`/api/ps`、`/api/version` 合計） |
| `OLLAMA_MANAGER_SHOW_TIMEOUT` | `8` | 單一模型的詳細資料 |
| `OLLAMA_MANAGER_DELETE_TIMEOUT` | `30` | 刪除，包含比對名稱用的最新清單 |
| `OLLAMA_MANAGER_RENAME_TIMEOUT` | `30` | 重新命名的全部步驟：比對名稱用的最新清單、複製與刪除舊名稱 |

數值為 0.5 到 600 秒；`docker-compose.yml` 會把 `.env` 裡的設定傳進容器（見 `.env.example`），沒有設定時使用上表的預設值。若刪除或重新命名的要求已送達 Ollama 後才逾時，結果無法確定，面板會如實說明；重新整理清單即可確認。

### 推送到 ollama.com

清單裡每個模型都有「推送」按鈕，可以把它從 Ollama 伺服器發布到 Ollama 的模型庫 ollama.com。推送本身在 Ollama 伺服器內執行（它的 `/api/push`），WebUI 負責開始、追蹤進度與取消；同一時間只能推送一個模型。

- **名稱**：表單會列出固定的來源模型，並請你填 ollama.com 上的名稱，格式為 `namespace/model[:tag]`：namespace 是 ollama.com 的帳號名稱（或該帳號有權限推送的組織），省略 tag 時為 `latest`。欄位會預先填好：namespace 用上次推送用過的（存在 `data/settings.json`），沒有的話用 Ollama 伺服器登入的帳號，後面接模型自己的名稱與 tag，例如 `hf.co/org/repo:Q4_K_M` 會變成 `your-name/repo:Q4_K_M`。輸入時表單就依伺服器的規則檢查名稱（只能有一個 `/`、不能寫主機名稱，因為只支援 ollama.com；每段最長 80 字元，只能用英文字母、數字、`_`、`-`，namespace 以外還可以用 `.`；不能用 `library` 這個 namespace），伺服器拒絕時則顯示它自己的訊息。
- **先複製**：Ollama 只能以伺服器上的名稱推送模型。名稱與來源不同時，伺服器會先把模型複製成這個名稱（`/api/copy`），也就是另一份指向同一批 blob 的 manifest，不佔額外磁碟空間。推送後伺服器上兩個名稱都在：原封不動的來源，以及推送的名稱，`ollama list` 顯示的就是後者。如果這個名稱在伺服器上已經是另一個模型，推送會在複製前停下；按「覆寫」才會把那個本機模型換成來源的複本再推送（原本的模型無法復原，如果它沒有其他名稱，就等於從伺服器上刪除）。
- **帳號**：推送需要 Ollama 伺服器的金鑰（`~/.ollama/id_ed25519`，官方 Docker 映像檔是 `/root/.ollama/id_ed25519`）屬於該 ollama.com 帳號。打開表單時，WebUI 會問 Ollama 伺服器登入的是哪個帳號（`/api/me`，不會改動任何東西）並顯示出來，namespace 不是這個帳號時會提醒；Ollama 版本太舊沒有 `/api/me`，或伺服器連不到 ollama.com 時顯示「無法確認」，不會擋住推送。伺服器沒有登入時，表單與失敗的推送都會列出步驟：在執行 Ollama 的機器上執行 `ollama signin`（Docker 裡用 `docker exec -it <Ollama 容器名稱> ollama signin`；容器裡沒有瀏覽器，指令會印出一個 `https://ollama.com/connect?...` 網址），用已登入該帳號的瀏覽器開啟網址並按確認；或把公鑰（`docker exec <容器> cat /root/.ollama/id_ed25519.pub`）貼到 https://ollama.com/settings/keys 的「Add Ollama Public Key」。完成後不必重新啟動 Ollama。伺服器登入的帳號與 namespace 不同時，會提供「仍要推送」，給推送到組織的情況使用。
- **進度**：清單上方的卡片顯示 Ollama 的狀態文字、已上傳與總共的位元組數（資料層一層接一層上傳，所以總數至少取 `/api/tags` 回報的模型大小）、百分比、速度、預估剩餘時間與日誌。頁面開著、分頁也在前景時，推送中每秒更新一次，其餘時候每 10 秒一次。推送任務保存在 WebUI 的記憶體裡，重新整理頁面後仍會顯示。推送期間，來源與目標名稱在清單上標示為使用中，不能重新命名或刪除。
- **取消**：Ollama 的 API 沒有取消功能，「取消推送」會關閉推送連線，沒有要求在等待時 Ollama 就會停止上傳。manifest 要等所有資料層都上傳完才送出，所以取消的推送不會出現在 ollama.com 上。已上傳完成的資料層下次會略過（Ollama 會先向模型庫確認每一層），傳到一半的那一層則重新開始。Ollama 的處理程式裡有個很窄的競態：GGUF 資料層可能在背景繼續傳到完成為止，但仍然不會發布任何東西。以上是從 Ollama 原始碼（0.40.21）讀出來的行為，沒有對 ollama.com 實際驗證過。
- **完成**：推送完成後會附上 ollama.com 上模型頁的連結，以及可以一鍵複製的 `ollama pull` 指令。這次推送有複製時，「移除伺服器上的複本」可以把那個名稱從伺服器刪掉：只刪名稱（來源用的是同一份資料，不會空出磁碟空間），絕不會刪來源或 ollama.com 上的模型，而且只在來源仍是同一個模型時才允許，否則刪除複本可能刪掉唯一的一份。推送失敗或取消後保留複本，重試時就能略過複製這一步。
- **失敗**：失敗的推送會顯示原因（保留換行）、等寬字型的 Ollama 原始訊息、有的話附上登入連結，以及對應的下一步：名稱被別的模型佔用就「覆寫」，帳號不同就「仍要推送」，其他情況直接重試，或「修改名稱」。

推送在 Ollama 伺服器內執行，所以 WebUI 的傳輸限速管不到它。ollama.com 上模型頁的說明要到 ollama.com 編輯，WebUI 不會修改。

| 環境變數 | 預設（秒） | 範圍 | 時限對象 |
|---|---|---|---|
| `OLLAMA_PUSH_IDLE_TIMEOUT` | `600` | 10–86400 | 這麼久都沒有任何新進度（位元組數或狀態文字）就中止推送；推送可能要好幾個小時，所以沒有整體時限 |
| `OLLAMA_PUSH_CHECK_TIMEOUT` | `15` | 0.5–600 | 讀取模型清單、確認帳號、建立推送連線 |
| `OLLAMA_PUSH_COPY_TIMEOUT` | `30` | 0.5–600 | 複製，以及移除複本 |

`docker-compose.yml` 會把 `.env` 裡的設定傳進容器（見 `.env.example`）；不是正數的值會改用預設值。

### 載入 GPU

清單裡每個模型也都有「載入」與「卸載」按鈕。

**為什麼需要**：有些 GGUF 帶著很大的查表，llama.cpp 不會把它搬到 GPU，而是留在模型檔裡：Qwen4 的 `per_layer_token_embd.weight` 約 13.4 GiB。Ollama 把模型檔對映到記憶體，生成時直接從檔案讀這張表，所以在這段檔案進入作業系統的檔案快取（page cache）之前，每個新 token 都要等硬碟。模型檔在硬碟上時，提示詞每秒只讀得到約 100 個 token，回覆可能要好幾分鐘才開始。把這段檔案從頭到尾讀過一遍，它就會進入快取。

「載入」會跳出視窗，有兩個選填欄位，瀏覽器會記住上次填的值：

- **上下文長度**（`num_ctx`）：留空用 Ollama 的預設。請填你的聊天程式要求的上下文長度：要求的長度和載入時不同，Ollama 會重新載入模型。
- **保持載入時間**（`keep_alive`）：留空用 Ollama 的預設（沒有另外設定時是 5 分鐘）。可填秒數（`300`）、時間長度（`10m`、`1h`、`1h30m`、`30s`），或 `-1` 一直保持載入。`0` 會被拒絕，因為那會立刻卸載模型（要卸載請用「卸載」）。

接著在背景執行，進度顯示在模型那一列下方，附「取消載入」按鈕，分兩步：

1. **先讀一遍查表**：只在「載入時先讀一遍查表」設定開啟（預設開啟；開關在視窗裡，存在 `data/settings.json`）、讀得到模型檔（見下方的「設定」）且模型有這種查表時執行。WebUI 透過 Ollama 的 manifest（Ollama models 目錄裡的 `manifests-v2/` 或 `manifests/`；兩者都沒有這個模型時，改用 `/api/show` 的 `FROM` 行）找到模型的 GGUF blob，自己解析 GGUF 標頭，取名稱以 `token_embd.weight` 結尾的張量（`token_embd.weight` 與 `per_layer_token_embd.weight`），每次 8 MiB 依序讀過它們所在的位元組範圍。卡片會顯示已讀的大小、速度與預估剩餘時間。可用記憶體（`MemAvailable`）或容器的記憶體上限放不下查表再加 2 GiB 時，會略過並說明原因。這一步的任何失敗（檔案不存在或無法讀取、標頭損壞）都會記在卡片上，載入照常繼續。同一個 blob 的兩個名稱不會同時讀它：後來的載入會等前一個讀完，然後略過讀取。
2. **載入 GPU**：送出 `POST /api/generate`，只帶模型名稱、不帶提示詞（`stream: false`，有填時再加 `keep_alive` 與 `options.num_ctx`），這是 Ollama 文件裡載入模型的方式。從冷的硬碟載入可能要好幾分鐘，WebUI 最多等 `OLLAMA_LOAD_TIMEOUT` 秒。

載入完成後，卡片會顯示查表是否在記憶體中的估計，清單也會重新整理，「已載入」標籤會顯示 `/api/ps` 回報的 VRAM 與上下文長度。

「卸載」送出帶 `keep_alive: 0` 的 `POST /api/generate`。模型正在載入，或其他 WebUI 任務正在使用它時會拒絕。

**保護措施**：

- Heretic 任務（排隊或執行中）或使用本機 GPU 的評測正在執行時，「載入」會先跳出確認視窗：在請求表明使用者已確認之前，伺服器都回應 `409`，附 `status: "gpu_busy"` 與這些任務。讀查表期間如果開始了這類任務，會在請 Ollama 載入之前停下。
- 同一個模型（同一個 Ollama 位址）一次只能有一個載入工作；期間模型標示為使用中，不能重新命名、刪除、推送或卸載。
- 「取消載入」會立刻停止讀取，也不會請 Ollama 載入。載入要求已經送給 Ollama 之後，取消只會關閉 WebUI 的要求：Ollama 的 API 無法取消載入，Ollama 可能仍會把模型載入完成，卡片會如實說明。

**清單與詳細資料裡的查表**：按「詳細資料」會讀模型檔的標頭，顯示查表的大小，以及查表是否在記憶體中的估計：關掉預讀，在查表範圍內的隨機位置讀 32 個分頁並逐一計時（總共最多 2 秒），超過 1 ms 的就是讀了磁碟。這個估計分不出檔案快取和很快的 SSD，不過兩者都夠快，所以沒關係。（不能用 `mincore()`：不擁有檔案的行程查詢時，核心會把每一頁都回報為已在記憶體中，容器的使用者就是這種情況。）標頭以 blob digest 快取在 `data/ollama_gguf_headers.json`，因為 blob 的內容不會變。之前讀過的標頭（在詳細資料或載入時）若顯示這類張量合計至少 1 GiB，清單會標示「大型查表」；一般模型的 `token_embd.weight` 只有幾百 MiB，不會標示。清單本身不會讀模型檔。背景不會執行任何東西：WebUI 只在載入進行中、載入清單時與打開詳細資料時才重新查看。

**限制**：

- 只會縮短回覆開始前的等待，不會加快生成速度。
- 讀進快取的資料之後可能被清掉（記憶體吃緊、讀了其他大檔案）。WebUI 不會自動再讀一次，需要時請再按一次「載入」。
- 用戶端要求的上下文長度不同時，Ollama 會重新載入模型，所以這裡填的上下文長度要和用戶端用的一致。
- Ollama 可能會卸載其他模型來騰出空間。
- 檔案快取屬於主機的核心：只有兩個容器在同一台機器上讀同一批檔案時（也就是下面的掛載），WebUI 讀過的資料才對 Ollama 容器有用。

**設定**：WebUI 需要以唯讀方式掛載 Ollama 的 models 目錄（裡面有 `blobs/` 與 `manifests/` 的那個），並用 `OLLAMA_MODELS_DIR` 指向它在容器裡的路徑。沒有設定時，設定開關會顯示為停用並附上這些步驟，「載入」只會請 Ollama 載入模型。掛載請寫在 `docker-compose.override.yml`（Docker Compose 會和 `docker-compose.yml` 一起讀取），納入版本控制的檔案就不會有本機專屬的路徑：

```yaml
services:
  webui:
    volumes:
      - /path/to/ollama/models:/ollama-models:ro
    environment:
      OLLAMA_MODELS_DIR: /ollama-models
```

把 `/path/to/ollama/models` 換成主機上 Ollama 存放模型的目錄（官方 Ollama 映像檔是它 `/root/.ollama` volume 在主機上的位置，再加上 `/models`）。這必須是頁面連的那台 Ollama 的目錄，而且和 WebUI 在同一台機器上：WebUI 不會檢查這一點，讀別台伺服器的檔案對真正載入模型的那台沒有幫助。容器的使用者（`PUID`/`PGID`）要讀得到這些檔案；Ollama 的 blob 通常所有人都可讀。改完後重新建立容器（`docker compose up -d`）。

| 環境變數 | 預設 | 範圍 | 說明 |
|---|---|---|---|
| `OLLAMA_MODELS_DIR` | 空白 | — | Ollama 的 models 目錄在容器裡的路徑；空白，或容器裡沒有這個目錄，就是讀不到模型檔 |
| `OLLAMA_LOAD_TIMEOUT` | `900` | 10–86400 秒 | 等 Ollama 把模型載入完成的時限 |
| `OLLAMA_UNLOAD_TIMEOUT` | `30` | 0.5–600 秒 | 卸載的時限 |

`docker-compose.yml` 會把 `.env` 裡的設定傳進容器（見 `.env.example`）；時限不是正數時會改用預設值。

## LoRA 管理

「LoRA 管理」頁面可以直接輸入 Hugging Face repository ID 下載 Safetensors 或 GGUF adapter。私有與 gated repository 會沿用上述 HF Token；下載先放在隱藏的 `.partial` 目錄，驗證含有完整 adapter 後才加入模型庫。若 GGUF repository 提供多個量化檔，建議指定單一檔名，避免全部下載。

匯入時需指定 Ollama 內已有、且與 adapter 訓練時相同的基底模型。若 `adapter_config.json` 含有 `base_model_name_or_path`，介面會自動帶入供確認。WebUI 會把 adapter 上傳至 Ollama blob API，再以 `/api/create` 的 `from` 與 `adapters` 建立新模型。Ollama 官方目前支援 Llama、Mistral 與部分 Gemma Safetensors adapter，也可使用 GGUF adapter；基底模型不符或不同量化方式的 QLoRA 可能產生不正常結果。

Ollama 的 adapter 轉換器只支援少數架構（Llama、Mistral、Gemma 系列），其他 Safetensors adapter 匯入時會回報 `unsupported architecture`。此時可改用「合併為完整模型」表單：以 PEFT 在 CPU 上將 LoRA 合併進本機基底 output，產生新的完整模型寫入 `./outputs`，再走一般的「模型與 Ollama」流程匯入（含 GGUF 轉換）。介面會自動比對 adapter 的 `base_model_name_or_path` 與本機 outputs、帶入建議基底，並在 adapter 需要合併時顯示提示；基底欄位也可直接輸入 `/models` 內的本機模型路徑，或 Hugging Face model ID（`org/repo`）：合併時會先把基底下載至 HF 快取（支援續傳、使用已儲存的 token）再進行合併；找不到相符的本機 output 時，介面會自動帶入 adapter 記錄的 HF 基底。Ollama 模型（GGUF）無法作為合併基底，輸入 Ollama 標籤會顯示說明錯誤。合併期間約需相當於基底模型大小的 RAM 與磁碟空間。基底模型的權重大到可用 RAM 載不下時，合併會改成只改寫 adapter 影響到的張量、其餘權重檔原樣複製，不論模型多大都只需要幾 GB 的 RAM。附有 `expert_ablation.safetensors` 的 adapter（Abliteration 在低 VRAM MoE 模式下的輸出）一律用這種方式合併，並把 routed experts 的消融一併寫進權重檔；覆寫 `lora_alpha` 時這部分的強度會同比例調整。從 outputs 列出的低 VRAM MoE 任務 adapter，包括 ARA 任務的，也一律這樣合併。

刪除 LoRA 只會移除 `/data/loras/<name>` 的本機 adapter，不會自動刪除已建立的 Ollama 模型。正在下載或匯入的 LoRA 會拒絕刪除。

### 合併時設定預設系統提示詞

在「LoRA 管理 → 合併為完整模型」選擇基底後，開啟「自訂系統提示詞」。表單會顯示原始文字和來源檔案。使用 Hugging Face ID 時，預覽只讀取模板、tokenizer 設定與 Qwen4 編碼器原始碼。預覽不載入權重，也不執行模型程式碼。

- **保留原始**可單獨設定 Ollama 同步。**附加**會在原文後空一行再加入文字。**取代**會使用新文字。**移除**會清除可辨識的預設文字並略過 SYSTEM 同步。
- **Muse Glimmer 1.5** 只更改模板中的固定自我介紹，保留日期、推理強度、工具格式及對話傳入的指令。
- **Qwen4** 在新 output 內同步編輯原生 `encoding_qwen4.py` 和 `tokenizer-compat/chat_template.jinja`。不新增根目錄 Jinja。若第一則訊息是 `system` 或 `developer`，就沿用該訊息。模型的推理強度與工具規則保持原樣。
- **其他模板**可辨識部分 Jinja 固定字串和支援 system 角色的訊息模板，包含 `tokenizer_config.json` 內的預設模板。不同版本可能使用不同格式，請看預覽。若無法辨識或多份模板的提示詞不一致，可關閉自訂，改在匯入時填寫 SYSTEM。

修改只套用到這次合併的新 output。預設備份每個修改檔案為同一資料夾內的 `.<原檔名>.bak`。同步開啟且有提示詞時，會在本機 output 保存 `.heretic-system.json`。在「模型與 Ollama」選取它時，Modelfile 會帶入 `SYSTEM`，可再編輯或刪除。手寫的 SYSTEM 優先。Ollama 原生 renderer 仍可能插入本身的固定指令。關閉同步只停用自動填寫，使用修改後模板的工具仍會讀到提示詞。匯出或分享模型時，提示詞會包含在模板或編碼器中，請勿寫入秘密資訊。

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

## 上傳到 Hugging Face

「模型與 Ollama」頁可以把已儲存的 output 上傳到 Hugging Face 的模型 repo：`./outputs` 裡權重完整的合併模型或 adapter（Safetensors），或為某個 output 轉出的 GGUF 檔（Ollama 匯入時轉換的，或保留下來的 repo GGUF），位於 `outputs/.gguf/<名稱>/`。每個已儲存模型都有「上傳 HF」按鈕，從 outputs 列出的 adapter 在「LoRA 管理」頁也有；區塊標題旁的「新的上傳」可以替其中任何一個開啟表單，包括原本 output 已不存在的 GGUF 資料夾。GGUF 通常放在另一個 repo（例如 Safetensors 放 `your-name/model-name`、GGUF 放 `your-name/model-name-GGUF`），要傳哪些檔案可以自己勾選。

- **會傳送的檔案**：只有模型 repo 該有的檔案：`*.safetensors` 與其索引、各種 `*config.json`、tokenizer 檔（`tokenizer.json`、`special_tokens_map.json`、`added_tokens.json`、`vocab.json`、`vocab.txt`、`merges.txt`、SentencePiece 的 `*.model`、`*.tiktoken`）、對話模板（`chat_template.json`、`*.jinja`）、config 的 `auto_map` 指名的 Python 檔（remote code）及其引用的檔案、`LICENSE*`、`NOTICE*` 與 `USE_POLICY*`，以及最上層的 `README.md`（依模型卡的選擇）。GGUF 上傳只傳送勾選的 `.gguf` 檔。
- **絕不傳送的檔案**：隱藏檔與隱藏資料夾（`.cache/`、`.git/` 等）、symlink、`checkpoint*`、`runs/`、`logs/`、`wandb/`、`__pycache__/`、pickle 與其他權重格式（`.bin`、`.pt`、`.pth`、`.ckpt`、`.pkl`、`.onnx`、`.h5`、`.msgpack`）、Safetensors 上傳裡的 GGUF、未完成與暫存的檔案、沒有 `auto_map` 需要的 Python 檔，以及其他所有檔案（圖片、notebook、日誌、`trainer_state.json` 等）。確認畫面會列出略過了哪些檔案與原因。
- **預設私有**：repo 不存在時會建立為私有，除非你選「公開」；選了公開，表單會直接警告任何人都能下載這些檔案。已存在的 repo 不會改變可見性，確認畫面會寫明上傳後是私有還是公開。
- **模型卡**：「自動」會傳送資料夾自己的 `README.md`；但若它只是合併時從基底模型複製來的卡，或 `base_model` 寫的是本機路徑，就改用 WebUI 產生的模型卡。資料夾沒有 `README.md` 時保留 repo 現有的 `README.md`，repo 也沒有才產生一份。產生的模型卡只寫事實：front matter 裡的 `base_model`、tags 與 library，檔案是什麼、怎麼產生的，以及檔案清單。也可以指定使用資料夾的模型卡、WebUI 產生的模型卡（`base_model` 可自己填或不寫），或不發布模型卡。
- **確認前不傳送任何東西**：按「檢視上傳內容」時，伺服器會建立一份上傳計畫：向 Hugging Face 查詢 token 屬於哪個帳號、repo 是否存在、它的可見性與檔案，但不做任何變更。確認畫面列出 repo 與它是否已存在、目前與上傳後的可見性、每個檔案的大小與總量、略過的檔案、會被取代的遠端檔案、不在這次上傳裡的遠端檔案、所有注意事項（檔案會公開、模型卡是從基底模型複製來的、沒有授權、資料夾是從 Hugging Face 下載的別人的模型、超過 200 GB 的檔案、私有上傳超過免費方案的私有空間等）、將發布的模型卡全文，以及傳輸限速是否會限制這次上傳。只有按下確認才會開始，而且只上傳這份計畫：若在這之間有任何變動（檔案、大小、模型卡內容、repo 的狀態），伺服器會拒絕，頁面會重新取得計畫並再問一次。
- **遠端檔案**：repo 裡不在這次上傳中的檔案預設保留不動。開啟「刪除 repo 中不在這次上傳裡的檔案」後，會在所有檔案上傳完成後以另一個 commit 刪除它們，絕不會在上傳前刪（`.gitattributes` 一律保留）；確認畫面會列出將刪除的檔案。
- **Token**：上傳需要能寫入該 namespace（你的帳號，或你有寫入權限的組織）的 Hugging Face token。預設使用已儲存的 token；沒有儲存，或想改用另一個時，在表單填入即可：Hugging Face 接受後才會儲存，之後也不會再顯示。唯讀的 token、token 無法寫入的 namespace，以及 Hugging Face 拒絕的 token，都會在上傳任何東西之前被擋下，頁面會說明該怎麼處理。達 500 GB 的單一檔案（Hugging Face 每個檔案的上限），以及仍由任務、LoRA 合併或 Ollama 匯入寫入中的 output，也一樣會被拒絕。
- **進度、取消與續傳**：一次只能執行一個上傳，在背景進行：離開頁面不會中止，重新整理頁面也找得回來。頁面開著時會顯示階段、已處理與實際經網路送出的資料量、已提交的檔案數、目前是第幾部分（大型上傳會分成數個 commit）、正在處理的檔案與日誌尾端。上傳期間，「已儲存模型」會標出正在上傳的模型，刪除它、把它匯入 Ollama 或重試會寫入它的任務都會被拒絕。按「取消上傳」即可停止，已提交的檔案會留在 repo；之後再上傳一次同樣的內容，repo 已有且未變更的檔案會略過、Hub 已存有的資料不會重傳，但每個本機檔案都會重新讀取比對，100 GB 以上要花幾分鐘。
- **傳輸限速**：限速開啟時開始的上傳全程經過限速器，受上傳上限限制：上傳中修改上限約一秒內生效，關閉限速則立即解除。限速關閉時開始的上傳不限速，之後再開啟也一樣；要限速請取消後重新上傳。詳見[傳輸限速](#傳輸限速)。
- **本機檔案不會被更動**：上傳時使用資料目錄下由 symlink（加上產生的模型卡）組成的暫存視圖，完成後即移除；`./outputs` 裡的檔案不會被修改、移動或刪除。

## 傳輸限速

「設定」頁可以限制 WebUI 連到網際網路的下載與上傳速度，避免動輒上百 GB 的模型佔滿網路頻寬。兩個上限的單位都是 MB/s，1 MB = 1,000,000 bytes（1 MB/s = 8 Mbps，頁面會在欄位旁換算成 Mbps），範圍 0.01 到 10000，可填小數；留空表示該方向不限速。設定存在資料目錄（`/data`），重啟後仍會沿用。

- **會限速**：WebUI、任務、合併與評測經 HTTPS 從網際網路下載的資料（Hugging Face 的模型、資料集、GGUF 與 adapter）、更新 Heretic 版本時的 Git 下載，以及在「模型與 Ollama」頁開始的 Hugging Face 上傳（見[上傳到 Hugging Face](#上傳到-hugging-face)）。上傳上限作用在這些上傳，以及其他經過限速器送出的資料：請求內容，以及把 `HTTPS_PROXY` 設成限速器位址再啟動的指令（見下方）。
- **不限速**：在容器 shell 裡執行的指令（`docker exec … hf upload`、`huggingface-cli`），除非啟動時設了上述 `HTTPS_PROXY`，因為它們不會繼承 WebUI 程序的環境變數；主機上的任何程式；Ollama 自己傳輸的一切（pull 與 push 在 Ollama 伺服器內執行，從 WebUI 發起、推送到 ollama.com 的也一樣）；上傳 GGUF blob 到 Ollama 伺服器；以及區域網路上的任何位址（loopback、私有與 link-local 位址）。

限速開啟時，WebUI 會在自己的程序裡執行一個小型 HTTPS proxy，只聽 `127.0.0.1` 的 18080 port（可用 `TRANSFER_LIMIT_PORT` 改成其他 port；該 port 被佔用時改用任一空閒 port），並把 `HTTPS_PROXY` 指向它，WebUI 自己的下載與之後啟動的每個程序（Heretic 任務與重新匯出、合併、評測、Hugging Face 上傳、更新 Heretic 版本時的 Git 指令）都經由它建立通道。每個方向共用一份額度，所以上限是總和。本機 Ollama 這類純 HTTP 流量不會經過它。不需要額外的容器權限（例如 `tc` 要用的 `NET_ADMIN`），也不需要改主機設定。限速器運作時，頁面會顯示它的位址並附上可複製的範例：在容器裡執行的指令只要把 `HTTPS_PROXY` 設成這個位址，就會共用同一組上限，例如

```bash
docker exec -e HTTPS_PROXY=http://127.0.0.1:18080 <container> hf upload …
```

何時生效：

- 修改上限約一秒內生效，正在經過限速器的傳輸也一樣。
- 開啟限速只影響之後才開始的傳輸。已在執行的任務、重新匯出、評測或 Hugging Face 上傳會維持不限速直到結束，因為它的程序啟動時沒有 proxy。WebUI 程序自己執行的下載（「模型與 Ollama」頁的模型與 GGUF 下載、adapter 下載、合併的基底模型）從下一個檔案起受限，正在傳的那個檔案會不限速地傳完。
- 關閉限速立即解除限制，進行中的傳輸也一樣。
- 開啟限速但兩欄都留空時，傳輸會經過限速器但不設上限，可在傳輸進行中再填入上限。

頁面開著時，大約每 2 秒顯示經過限速器的下載與上傳速度，以及目前經由它開啟的網際網路連線數。不經過限速器的流量（Ollama、區域網路、限速關閉時開始的傳輸）不會出現在這裡；關閉限速後，開啟期間建立的連線仍會列在這裡（已不限速），直到結束。WebUI 啟動時若已設定 `HTTPS_PROXY`、`https_proxy`、`HTTP_PROXY`、`http_proxy`、`ALL_PROXY` 或 `all_proxy` 其中之一，代表部署環境已透過自己的 proxy 連線，而限速會取代它，所以這時無法使用限速：開關會停用，頁面會顯示原因並指出是哪個變數。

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
| `0009-max-weight-limit.patch` | 新增 Abliteration 設定 `max_weight_limit`：study 的 `max_weight` 參數上限，所有 component 共用；Heretic 原本寫死 1.5。 |
| `0010-whiten-direction.patch` | 新增 Abliteration 設定 `whiten_direction` 與 `whitening_shrinkage`。`Model.get_residuals_second_moments` 逐層量測 good prompts 在每個 token 位置的單位長度殘差的平均外積。每層由它得到一個白化矩陣 `(I + M/ρ)⁻¹`（`ρ` 是收縮量乘上殘差分量的平均變異數），該層的方向 `V` 以 `W − w·Vᵀ·R·W` 消融，讀取方向 `R = (V·K·Vᵀ)⁻¹·V·K`：在所有滿足 `R·Vᵀ = I` 的 `R` 之中，good prompts 的殘差沿它最小的那一個。LoRA adapter 只有一個因子改變，rank 不變。壓成 4-bit 的 routed experts 沿同一組讀取方向，`expert_ablation.safetensors` 以 `<parameter>.reader` 儲存。 |
| `0011-scorer-limit.patch` | 在 `scorers` 的每個項目新增 `constraint_upper`：最佳化器接受一個 trial 時，這個分數最高能到多少。每個 trial 把分數超出上限多少記成 Optuna 的 constraint（`Trial.set_constraint`），超過上限的 trial 對 TPE 取樣器就是不合格：先從合格的 trial 學，不夠時再補上超出最少的。study 結束後列出的 trial 不再取自 `study.best_trials`（它會排除不合格的 trial，沒有合格的就是空的），改由所有已完成 trial 的目標值算出，所以有沒有上限都一樣。 |
| `0012-module-io-of-flattened-tokens.patch` | 修正 `Model.get_module_io`：ARA 修改器用它記錄每個模組在每個提示結尾的輸入與輸出。Qwen 的 MoE 區塊（`qwen2_moe`、`qwen3_5_moe`、`qwen3_next`、`qwen4_moe`）是對 `hidden_states.view(-1, hidden_size)` 執行 shared expert，所以它的 `down_proj` 看到的是（提示 × 位置, 分量），上游的 `[:, -1, :]` 會在第一個 trial 之前就丟出 `IndexError`。現在從第一層的輸入讀出位置數，列數等於提示數 × 位置數的 2 維張量先還原成（提示, 位置, 分量）（列的順序以提示為主），3 維的輸入輸出照舊，其他形狀（例如只有部分 token 被路由到的 expert）會以指出模組名稱的錯誤停止。Abliteration 不使用這個函式。 |
| `0013-ara-lbfgs-tolerances.patch` | 新增 ARA 設定 `tolerance_grad` 與 `tolerance_change` 並傳給 `torch.optim.LBFGS`，預設值與 PyTorch 相同（1e-7、1e-9），沒有設定時行為不變。只要沒有任何梯度大於 `tolerance_grad`，L-BFGS 就結束這一步，所以 loss 權重很小時，梯度一開始就這麼小的模組會完全沒被修改；設為 0 時只有梯度剛好為 0 才停。`tolerance_change` 是 loss 與權重的變化小於它就結束這一步；設為 0 時只有完全沒變化才停。 |
| `0014-fixed-date-as-template-global.patch` | 讓呼叫 `strftime_now` 的 chat template（例如 `meta-models/Muse-Glimmer-1.5-30B` 的）重新以 Heretic 固定的日期 2026-01-01 套用。上游在每次 `apply_chat_template` 時把日期函式當參數傳入，但 Transformers 5.27 交給 template 的一切都會轉成純資料，函式變成字串，這類模型在每個 dtype 的測試生成都會以 `'str' object is not callable` 失敗。現在改為在 tokenizer 載入後，把這個函式設成 tokenizer 已編譯 template（Transformers 會快取）的 global，同一個行程內的每次套用都用固定日期：`Model.generate` 和以前一樣，現在 system role 與 Chain-of-Thought 的偵測，以及互動聊天也是。做不到時（tokenizer 沒有 Jinja chat template，例如 Qwen4 的；或 Transformers 沒有私有函式 `_compile_jinja_template`），就照上游的方式在每次套用時傳入日期函式。不會用到日期的 template 套用結果與之前完全相同。 |

這些 patch 以 Heretic 2.x（上游 `a14b8543537b50ce8db4db7eaae4eb295d5d5142`）為基準，無法套用到更舊的 commit。每個 patch 都必須成功套用，或被判定為上游已包含（記錄為 `included_upstream`），更新才算成功；若無法套用則候選 Slot 驗證失敗，Active Slot 保持不變。patch 檔案變更後，必須先更新 Active Slot 才能建立新任務。

停止服務不會刪除模型、checkpoint 或任務紀錄。中斷中的任務不會自動接回原程序；服務恢復後可在任務紀錄中重試：

```bash
docker compose down
```

若任務因模型載入或匯出錯誤而失敗，可在任務紀錄中按「重試任務」。重試會沿用同一份 config 與 checkpoint；已完成的最佳化 trials 不需重新計算。

任務紀錄頁會在日誌上方畫出所選任務的 trial 圖表。資料來自日誌，任務執行中只要日誌有新內容，大約每 10 秒重畫一次。圖表依執行順序畫出每個 trial 的拒答數與 KL（對數刻度），各附上近 20 個 trial 的中位數，另有一張拒答數對 KL 的圖並標出 Pareto 前緣。最新的 trial 以圓圈標示，直線標出隨機階段（Startup trials）結束的位置。任務有設 `拒答上限（%）` 或 `KL 上限` 時會畫出上限，超過任何一個的 trial 變灰，圖表上方的數字會列出引導階段有幾個 trial 落在所有上限內。滑鼠移到 trial 上，或在圖上按方向鍵，三張圖會同時標出它並顯示數值；「顯示表格」可列出所有 trial。重新匯出的任務不跑 trial，所以沒有圖表。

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

模型庫也可以重新命名已完成的模型。改名會變更 `./outputs` 下的資料夾，以及 WebUI 中所有以這個名稱對應的東西：`outputs/.gguf/<output-name>` 資料夾，其中 Ollama 匯入為這個模型轉換的 GGUF 檔（`<名稱>-BF16.gguf`、`<名稱>-<量化>.gguf`、含 `-MTP-` 的版本與 `<名稱>-mmproj-F16.gguf` 或 `-F32.gguf`）也會跟著改名，之後的匯入可以直接沿用（從 repo 下載的 GGUF 保留原檔名）；產生它的任務或 LoRA 合併紀錄、以它為基底的 LoRA 合併、以它為模型的 Heretic 任務；以及它的 Hugging Face 上傳紀錄（為它建議的 repo、重試時選取的檔案）。兩個資料夾都是原地改名，上百 GB 的模型也是立即完成，不佔額外空間。新名稱只能使用英文字母、數字、`.`、`_`、`-`，最長 120 字元，不能以 `.` 開頭。有任務正在使用這個模型時會拒絕改名（寫入或載入它的 Heretic 任務、寫出它或以它為基底的 LoRA 合併、匯入它或可能從它帶入 MTP head 的 Ollama 匯入、它的 Hugging Face 上傳、使用它的評測）；有任務即將建立同名資料夾，或 `outputs/<新名稱>`、`outputs/.gguf/<新名稱>` 已經存在時也會拒絕。途中任何一步失敗，先前完成的步驟都會復原。評測紀錄與 Ollama 匯入紀錄保留舊名稱，Ollama 與 Hugging Face 上的模型也不會改名。從 Hugging Face 下載的模型以 `<org>--<repo>` 命名；改名之後再從同一個 repo 匯入，會重新下載一次。

若要處理本機模型，放入 `./models`，再於 WebUI 使用 `/models/<資料夾>`。單一 GPU 工作站一次只允許一個執行中任務。

## 修改方式：Abliteration 或 ARA

一般任務可以在「修改方式」選擇用 Heretic 2.x 的哪一個修改器改模型：

- `Abliteration`：預設值，這個選項出現前的任務也都是它。先量出拒絕方向，再把它從權重中消融；下方「選項說明」裡提到方向或消融權重的選項都屬於它。
- `ARA`（Arbitrary-Rank Ablation，`heretic.modifiers.ara.ARA`）：在搜尋選定的層範圍內，替每個注意力輸出投影與 MLP 的 `down_proj`（MoE 模型是 shared expert 的）各用 L-BFGS 擬合一個 LoRA，讓 harmful 提示的輸出移向最相近的 harmless 提示（k 個最近鄰）原本的輸出，harmless 提示的輸出則盡量不變。搜尋的是層範圍、兩個損失權重、過度修正量與鄰居數。

ARA 的設定與預設值如下（除了 patch 0013 新增的兩個容許值，都取自上游 Heretic；容許值見表格下方的說明）。前兩項在修改方式旁邊，六個最佳化器設定在「進階設定」：

| 設定 | `[modifier.ARA]` 的鍵 | 預設 | 範圍 |
|---|---|---|---|
| `ARA LoRA rank` | `lora_rank` | 50 | 1–512 |
| `保留列範數` | `preserve_row_magnitudes` | 開啟 | |
| `ARA 最佳化步數`（外層 L-BFGS 步數） | `n_optimization_steps` | 5 | 1–50 |
| `ARA 每步迭代上限` | `max_iter` | 20 | 1–200 |
| `ARA 學習率` | `learning_rate` | 1.0 | 大於 0、最多 10 |
| `ARA 歷史長度`（L-BFGS 保留的歷史） | `history_size` | 10 | 1–100 |
| `ARA 梯度容許值` | `tolerance_grad` | 0 | 0–1 |
| `ARA 變化容許值` | `tolerance_change` | 0 | 0–1 |

以目前的 Heretic 來說，`保留列範數` 只改變最佳化的目標（輸出依原本的列範數重新縮放），實際套用與匯出的修改本身不會被重新縮放。

只要沒有任何梯度大於 `tolerance_grad`，或損失與權重的變化小於 `tolerance_change`，L-BFGS 就結束這一步。WebUI 把兩者預設為 0，等於關掉這兩項檢查：只有梯度剛好為 0，或完全沒變化時才停，層範圍內的每個模組都會被最佳化。設定裡沒有這兩個鍵時，patch 0013 和上游 Heretic 一樣沿用 PyTorch 的 1e-7 與 1e-9；在表單填入 1e-7 與 1e-9，就會恢復上游提早停止的行為。損失權重或活化值很小時，模組的梯度可能一開始就低於 1e-7，這個模組就完全不會被修改：在一個很小的 Qwen4 MoE 測試模型上，steer 權重小時 PyTorch 的預設值讓所有模組都沒被修改；一個公開的 Qwen4-35B-A3B ARA 模型（第三方的模型卡）也提到，steer 權重約 1.6e-4 時，預設容許值讓大約一半的目標模組沒被修改，所以它改用 0 / 0。在 Qwen3-4B 上，設成 0 產生的 adapter 與預設值的逐位元相同，速度也一樣。

ARA 的每個 trial 都要最佳化層範圍內的每個模組，所以比 Abliteration 的 trial 慢，花費隨「最佳化步數 × 每步迭代上限」增加。

選 ARA 時，表單會停用 ARA 沒有的設定、在旁邊說明原因，也不會把它們送出：`Row normalization` 與 `LoRA rank`（Abliteration 的設定，ARA 對應的是 `保留列範數` 與 `ARA LoRA rank`），以及 `方向正交化`、`同時消融開思考時的拒絕方向`、`方向範圍`、`消融權重上限`、`白化方向`、`白化收縮量`（ARA 不量拒絕方向，也沒有消融權重）。ARA 任務若把其中任何一項設成 Heretic 預設以外的值，伺服器會直接拒絕，不會讓 ARA 默默忽略。其他設定都和 Abliteration 一樣能用：兩種載入量化與匯出格式、拒答上限與 KL 上限、評測資料集、拒絕詞，以及思考與回應前綴的設定。

在 Qwen 的 MoE 模型（`qwen2_moe`、`qwen3_5_moe`、`qwen3_next`、`qwen4_moe`）上，ARA 需要 patch 0012（見「Heretic 版本管理」的 patch 表）。它在這些模型上改的是注意力輸出投影（含 linear attention 的 `out_proj`）與 shared expert 的 `down_proj`，融合存放的 routed experts 不是 PEFT 能包裝的模組。開啟 `低 VRAM MoE 模式` 時也一樣：這個模式可以搭配 ARA，規則和 Abliteration 相同（只能匯出 `adapter`），載入器把 routed experts 壓成 4-bit，ARA 不會動它們，所以不會產生 `expert_ablation.safetensors`。低 VRAM 任務的 adapter 到「LoRA 管理 → 合併為完整模型」合併時，一律以直接改寫權重檔的方式進行。

`起始 trial 來源` 只列出修改方式與表單目前選擇相同的任務：兩種修改器搜尋的參數名稱不同，伺服器也會拒絕另一種修改方式的來源。重新匯出其他 trial、到「LoRA 管理」合併 adapter、跑分評測與匯入 Ollama，ARA 任務都和 Abliteration 任務一樣能用；它的 adapter 是一般的 LoRA，沒有 `expert_ablation.safetensors`，重新匯出時會還原 study 的 seed，再跑一次那個 trial 的最佳化，不需要另外存 snapshot。任務紀錄會把每個一般任務標成 `Abliteration` 或 `ARA（2.x）`，任務的詳細資訊也會列出 ARA 的設定。載入這個選項出現前的任務設定時，修改方式會回到 Abliteration，ARA 的設定回到預設值。

### 「ARA 任務」頁

「ARA 任務」頁和上面的 ARA 修改方式是兩回事。它跑的是上游的 `ara` 研究分支，另外建置與更新（「Heretic 版本」頁的 ARA branch），設定也是該分支自己的（`啟用 ARA`、`ARA LoRA 模式`、它自己的 `ARA LoRA rank`、`以 PIQA 作為品質指標`），沒有下方標示「只支援一般任務（master channel）」的選項。這些任務在任務紀錄裡標成 `ARA`。想在 Heretic 2.x 上用 ARA，並搭配 WebUI 的其他選項，請在一般任務的修改方式選 ARA。

## 選項說明

- `bnb_4bit`：降低載入與分析所需 VRAM；完整模型匯出仍可能需要大量系統 RAM。
- `低 VRAM MoE 模式`：讓 Qwen4 系列能在單張顯卡上跑。routed experts 以 4-bit 放在 GPU，模型的 n-gram 查表（Qwen4-35B-A3B 約 42 GB）放在系統 RAM，VRAM 需求從約 70 GB 降到約 20–25 GB。可搭配任一種載入量化與任一種修改方式，必須選 `adapter` 匯出，且只支援一般任務（master channel）。用 Abliteration 時 routed experts 也會一起消融（上游 Heretic 在這類模型上只改注意力輸出與 shared expert；ARA 則不動 routed experts）；這部分 LoRA 存不了，會另存在 adapter 目錄的 `expert_ablation.safetensors`，所以匯出的 adapter 必須經「合併為完整模型」才是完整結果，不能單獨當 LoRA 使用。
- `同時消融開思考時的拒絕方向`：給有思考開關的模型用。這類模型直接回答與先思考時，可能沿不同的方向拒絕，只消融前者，後者仍在。開啟後會在開思考的格式下再量一次拒絕方向，每層的兩個方向用同一組權重一起消融。量測只讀提示結尾的內部狀態，不會生成思考內容：整個任務多花不到一分鐘，評分方式與最大回應 tokens 都不變。以 Qwen4-35B-A3B 實測：兩組方向的餘弦相似度平均只有 0.34；拿只消融一個方向的 400-trial 搜尋最佳權重（拒答 27/100、KL 0.069），改成每層兩個方向一起消融後是 7/100、KL 0.119。只支援一般任務（master channel）；沒有思考開關的模型不需要開啟。
- `方向範圍`：每個 trial 可以用哪一種拒絕方向消融。`由搜尋決定` 是 Heretic 原本的行為：每個 trial 自己在「所有層共用一個方向」（`全域方向`）與「每層用自己的方向」（`每層各自的方向`）之間選。最佳化器可能在隨機取樣階段後就放棄其中一種，之後再也不拿好的權重去試；固定範圍可以讓所有 trial 都花在那一種上。實例：開啟「同時消融開思考時的拒絕方向」的 Qwen4-35B-A3B 400-trial 搜尋，放任搜尋時只試了 31 次每層方向（全在前 100 個 trial 內），最後停在拒答 14/100（KL 0.119）；而把先前搜尋到的權重改用每層各自的兩個方向，同樣的 KL 下是 7/100。只支援一般任務（master channel）。
- `起始 trial 來源`：選一個同模型的既有任務，新的搜尋從它的結果起跑。新任務會先用自己的設定與方向範圍，評估那個任務最好的 8 個 trial（在拒答數與 KL 上都沒有被其他 trial 贏過的那些，拒答少的優先），最佳化器再從這些結果往下找，不必從隨機取樣重來。這些 trial 計入任務的 trial 數。參數會存在新任務裡，之後刪掉來源任務也不影響。只會列出修改方式相同的任務。只支援一般任務（master channel）。
- `手動輸入起始參數`：不從其他任務取，直接手動輸入起始參數組，例如別人公開的模型所用的參數。每行一組，寫成以逗號分隔的 `名稱=值`，或一行 JSON 物件；數字可以用科學記號（`1.612e-4`），不是數字的值會當成文字送出（Abliteration 有選項型的參數），空行會略過。最多 8 組。搜尋會先依序跑這幾組，再從那裡往下找；某組沒寫到的參數由搜尋決定。名稱必須是所選修改方式在 study 裡的參數名稱，否則伺服器會拒絕這個任務：ARA 是 `start_layer_index`、`end_layer_index`、`preserve_good_behavior_weight`、`steer_bad_behavior_weight`、`overcorrect_relative_weight` 與 `neighbor_count`（有按鈕可以插入一行待填的範本，伺服器也會檢查數值）；Abliteration 的名稱依模型的元件而定，例如 `direction_index`、`attn.o_proj.max_weight`。表單讀不懂的行會標出行號，並擋下建立任務；寫了另一種修改方式的名稱會顯示警告。手動輸入與 `起始 trial 來源` 只能擇一：哪一邊有內容，另一邊就會停用，但已輸入的內容會保留。載入有手動起始參數的任務設定時，參數會填回這個欄位。trial 圖表會把這些 trial 標成「手動輸入」。只支援一般任務（master channel）。
- `拒答上限（%）`：一個 trial 最多能拒答評測提示的多少比例，最佳化器才接受它。留空就不限制，搜尋和原本完全一樣。Heretic 的最佳化器把拒答數和 KL 看得一樣重，不知道你更在意哪一個，所以隨機階段之後，它可能把剩下的 trial 都花在 KL 很低、拒答很多的弱消融上。設了上限後，超過的 trial 對取樣器是「不合格」（Optuna 的 constraint）：它先從上限以內的 trial 學，只有當這些 trial 還不到已完成 trial 的十分之一時，才補上超出上限最少的；只設這一個上限時，比的只有拒答數。所以請填「高於這個數就不必看」的水準，不要填目標：只設這個上限、而它低到很少或沒有 trial 達得到時，搜尋只會壓低拒答數、不看 KL，直到達標的夠多為止。數值是提示數的百分比：100 題時 40 就是 40 題。它只影響取樣。任務可匯出、可重新匯出的 trial，以及自動匯出的那一個，選法和沒設上限時完全相同，超過上限的 trial 也照樣列出。上限會和 study 存在一起，重試或接續任務時沿用。只支援一般任務（master channel）。
- `KL 上限`：一個 trial 的 KL 最高到多少，最佳化器才接受它。留空就不限制。只設 `拒答上限（%）` 時，上限以內的 trial 不論 KL 高低都算合格，搜尋可能把引導階段都花在拒答很少、KL 很高的區域：一次拒答上限 40 的 Qwen4 搜尋，409 個引導階段的 trial 中位數是 11 題拒答、KL 0.28，只有一個低於 0.2。再設 KL 上限，trial 就要同時在兩個上限以內才算合格。還沒有任何 trial 合格時，取樣器從超出最少的 trial 學：超出量是兩個上限各自超出的部分相加，拒答 1 個百分點與 KL 0.01 等值。所以兩個上限都請填「可以接受」的水準，不要填理想值：範圍畫得太緊、沒有 trial 進得去時，搜尋會停在總超出量最小的折衷點。數值就是 KL 本身，不是百分比。隨機階段（Startup trials）照常隨機取樣，上限從之後的 trial 才起作用。它和拒答上限一樣只影響取樣：可匯出的 trial 與自動匯出的那一個，選法不變；上限也和 study 存在一起。只支援一般任務（master channel）。
- `消融權重上限`：每個 trial 能用的最大消融強度，也就是 study 裡 `max_weight` 參數的上限。權重 1 是把元件沿拒絕方向寫入的量整個拿掉，超過 1 會把超出的部分反向寫回。Heretic 內建是 1.5，表單預設 2：多個公開的 Qwen4 去拒答模型要到 1.5–2.0 才不再拒答。權重越高，用到的那幾層 KL 也越高；放寬範圍是讓最佳化器能在「少數幾層改得更強」與「多幾層改得較弱」之間選，本身不會降低 KL。在這個設定出現之前建立的任務維持 1.5，把它的設定載入表單時也會還原成 1.5。只支援一般任務（master channel）。
- `白化方向`：改的是「拿掉多少」，不是「沿哪個方向拿」。一般消融會把元件沿拒絕方向寫入的量全部拿掉，連 harmless 提示本來就有的那部分也拿掉，KL 主要來自這裡。開啟後，每個方向多一個「讀取方向」，它避開 harmless 殘差變化最大的地方，所以 harmless 提示寫入的量比較不會被當成拒絕方向，而 harmful 提示多出來的部分仍然完整拿掉：`W − w·Vᵀ·R·W` 取代 `W − w·Vᵀ·V·W`，其中 `R·Vᵀ = I`。讀取方向來自 harmless 提示在所有 token 位置的殘差（各自縮成單位長度）的二階動差，每層各算一次；`白化收縮量` 決定它能離原方向多遠（越小越貼近 harmless 提示，很大時就接近一般消融）。需要多跑一遍 harmless 提示，計算時要（層數 + 1）× hidden size² × 12 bytes 的系統 RAM（Qwen4-35B-A3B 約 2 GB），算完留下其中三分之一。可以和開思考方向、兩種方向範圍、低 VRAM MoE 模式一起用，後者的 `expert_ablation.safetensors` 會連讀取方向一起存。兩點注意：Heretic 回報的 KL 是在同一種 harmless 提示上量的，這個設定正是照它們調出來的，所以數字會偏樂觀，收縮量越小越嚴重，請另外用跑分評測確認能力；另外搜尋要開著它重新跑，因為沒開時找到的權重拿掉的量不一樣。只支援一般任務（master channel）。
- `Harmless 評測 dataset`／`Harmful 評測 dataset`：讓其中一邊改在另一個資料集上評分（harmless 那邊量 KL，harmful 那邊數拒答），config、split、column 都填那個資料集自己的。留空時，那一邊用上面的資料集、取評測 split 那段區間；關掉 `評測沿用上面的資料集` 則用 Heretic 內建的評測題。填了之後，那一邊就在它上面評分，不受那個開關影響；有 config 的資料集會在任務開始前下載並寫成提示檔，做法和方向資料集一樣。以 JailbreakBench 為例：dataset `JailbreakBench/JBB-Behaviors`、config `behaviors`、split `harmful`（100 題）、column `Goal`。只算文字完全相同的，這 100 題裡有 7 題也在預設的方向提示（`mlabonne/harmful_behaviors` 的 `train[:400]`）中。搜尋會朝評分用的題目最佳化，所以拿來評分的 benchmark 就不再是結果的獨立驗證，驗證請另外留一組。一般任務與「ARA 任務」頁的任務都能用。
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
