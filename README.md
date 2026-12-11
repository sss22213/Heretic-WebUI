# Heretic WebUI

English | [繁體中文](README.zh-TW.md)

A Docker-based web interface for [p-e-w/heretic](https://github.com/p-e-w/heretic). It provides a practical workspace for creating and monitoring model abliteration jobs, managing LoRA adapters, converting model outputs to GGUF, and publishing models to Ollama.

## Features

- Create and monitor Heretic abliteration jobs from a browser.
- Configure optimization, quantization, datasets, prompts, and export strategy.
- Stream job logs, cancel running jobs, and retry failed jobs from checkpoints.
- Watch the refusals and KL divergence of a running job's trials as a live chart.
- Store Hugging Face credentials securely outside job metadata and logs.
- Download and manage Safetensors or GGUF LoRA adapters from Hugging Face.
- Import full models and LoRA-based models into Ollama over its HTTP API.
- Convert unsupported Safetensors models to GGUF with llama.cpp.
- Manage completed model outputs and generated GGUF artifacts.
- Benchmark local or Hugging Face models with LM Evaluation Harness and compare scores across runs.
- Manually update Heretic through validated A/B source slots with one-click rollback.
- Use the interface in Traditional Chinese, Simplified Chinese, English, or Japanese.

## Requirements

- Linux
- Docker Engine 24 or later
- Docker Compose v2
- An NVIDIA GPU with a compatible driver
- NVIDIA Container Toolkit
- Enough VRAM, system RAM, and disk space for the selected model

Merging a model can require substantially more system RAM than the 4-bit analysis phase. GGUF conversion also temporarily requires space for both the BF16 intermediate and the quantized output.

## Quick Start

To run on a rented GPU instead of local hardware, see the [RunPod deployment guide](docs/runpod.md) (zh-TW).

Clone the repository:

```bash
git clone <repository-url>
cd abliterated
```

```bash
cp .env.example .env

# Edit .env when you need an HF token, a custom Ollama URL,
# or host UID/GID values other than 1000:1000.

docker compose up --build -d
```

Open <http://localhost:8000>.

Follow the service logs with:

```bash
docker compose logs -f webui
```

Stop the service without deleting persistent data:

```bash
docker compose down
```

## Configuration

The main environment settings are available in `.env.example`:

```dotenv
HF_TOKEN=
OLLAMA_BASE_URL=http://host.docker.internal:11434
PUID=1000
PGID=1000
```

`HF_TOKEN` is only required for private or gated Hugging Face repositories. You can also enter a read token in the WebUI. A token entered through the UI is stored at `/data/hf_token` with `0600` permissions and is never written to job metadata, generated TOML files, or logs.

The token lookup order is:

1. A token supplied for the current job
2. The token saved by the WebUI
3. The container's `HF_TOKEN` environment variable
4. Anonymous Hugging Face access

## Creating Heretic Jobs

The **Create Job** page accepts a Hugging Face model ID or a model path inside the container. Local models can be placed in `./models` and selected with a path such as `/models/my-model`.

Only one GPU-intensive Heretic job is allowed at a time. Jobs continue running after you leave the page. Failed jobs can be retried with the same configuration and checkpoint, so completed Optuna trials do not need to be repeated.

### Watching the trials

The **Jobs** page draws a chart of the selected job above its log, from the trials the log reports, and redraws it while the job runs (about every ten seconds once the log has grown). It shows the refusals and the KL divergence (on a log scale) of every trial in the order they ran, each with the median of the last 20 trials, and KL divergence against refusals with the Pareto front. The newest trial is ringed and a line marks where the random startup trials end. For a job with a `Refusal limit (%)` or a `KL limit` each limit is drawn, the trials above either are gray, and the figures above the plots count how many of the trials the sampler proposed came in within every limit. Pointing at a trial, or the arrow keys on a focused plot, marks it in all three plots and shows its numbers; `Show table` lists every trial. A re-export job runs no trials and has no chart.

### Export strategies

- `merge`: exports a complete model that can be loaded directly by Transformers.
- `adapter`: exports only the abliteration LoRA adapter, reducing disk and merge-time RAM requirements.

### Important options

- `bnb_4bit`: reduces VRAM usage during loading and analysis. A merged export can still require significant system RAM.
- `Low-VRAM MoE mode`: for the Qwen4 family on a single GPU. Routed experts are held in 4 bits on the GPU and the model's n-gram lookup table (about 42 GB for Qwen4-35B-A3B) in system RAM, so the model needs roughly 20–25 GB of VRAM instead of about 70 GB. It can be combined with either load quantization, requires the `adapter` export, and is only available for regular (master channel) jobs. The routed experts are ablated as well (upstream Heretic only edits the attention outputs and the shared expert of these models). A LoRA cannot hold that part, so it is saved as `expert_ablation.safetensors` in the adapter directory: the exported adapter is only complete once merged into a full model, and must not be used as a LoRA on its own.
- `Also ablate the refusal direction of thinking mode`: for models with a thinking switch. Such a model can refuse along one direction when it answers right away and along another when it opens a chain of thought, and ablating only the first leaves the second in place. With this on, the refusal directions are measured a second time with thinking enabled and each layer's two directions are ablated together with the same weights. The measurement reads the model's state at the end of the prompt, so no reasoning is generated: it adds under a minute to a job, and scoring and the max response tokens stay as configured. On Qwen4-35B-A3B the two sets of directions have a mean cosine similarity of 0.34, and with the weights a 400-trial search had found for one direction (27/100 refusals at KL 0.069), ablating both, each layer with its own pair, left 7/100 at KL 0.119. Regular (master channel) jobs only; leave it off for models without a thinking switch.
- `Direction scope`: which refusal directions a trial may ablate with. `Let the search decide` is Heretic's own behaviour: every trial picks between one direction for all layers (`Global`) and each layer's own (`Each layer its own direction`). The optimizer can drop one of the two after the random trials and never try it again with good weights; fixing the scope makes it spend every trial there. With the thinking-mode direction on, a 400-trial Qwen4-35B-A3B search left to itself tried each layer's own direction 31 times, all in its first 100 trials, and ended at 14/100 refusals (KL 0.119), while the weights of an earlier search gave 7/100 at the same KL with each layer's own pair of directions. Regular (master channel) jobs only.
- `Start from the trials of`: an earlier job of the same model whose study the new one starts from. The new search first evaluates that study's 8 best trials (the ones no other trial beats on both refusals and KL divergence, fewest refusals first) with this job's settings and direction scope, and the optimizer continues from their results instead of from random trials. They count towards the job's trials. The parameter sets are stored with the job, so the source job can be deleted afterwards. Regular (master channel) jobs only.
- `Refusal limit (%)`: the largest share of the refusal evaluation prompts a trial may refuse for the optimizer to accept it. Left blank there is no limit and the search runs as it always did. Heretic's optimizer weighs refusals and KL divergence alike and does not know which of the two matters more to you, so after the random trials it can spend the rest of a study on weak edits with a low KL divergence and many refusals. With a limit, a trial above it is infeasible for the sampler (an Optuna constraint): it learns from the trials within the limit first, and only while those are fewer than a tenth of the finished trials does it add the ones that exceed the limit least, ranked by refusals alone unless the job also has a `KL limit`. So set it to the level above which a result is not worth looking at, not to your target: with this limit alone, set where few or no trials meet it, the search only pushes refusals down and ignores KL divergence until enough of them do. The value is in percent of the prompts: 40 means 40 refusals with 100 prompts. It only steers the sampler. The trials a job offers for export and re-export, and the one it exports by itself, are chosen exactly as without a limit, including trials above it. The limit is stored with the study, so a retried or continued job keeps it. Regular (master channel) jobs only.
- `KL limit`: the highest KL divergence a trial may have for the optimizer to accept it. Left blank there is no limit. With a `Refusal limit (%)` alone, every trial within it is acceptable whatever its KL divergence, and the search can spend its guided trials where refusals are few and the KL divergence is high: one Qwen4 search with a refusal limit of 40 ran its 409 guided trials at a median of 11 refusals and a KL divergence of 0.28, with one of them below 0.2. With a KL limit too, a trial has to be within both. While none is, the sampler learns from the trials that exceed the limits least, adding up what a trial is over each by, where one percentage point of refusals counts as 0.01 of KL divergence. So set both to levels you can accept, not to your ideal: with a corner that no trial reaches, the search settles where the total excess is smallest. The value is the KL divergence itself, not a percentage. The random startup trials are sampled as always; the limits act on the trials after them. Like the refusal limit it only steers the sampler: the trials offered for export, and the one exported automatically, are chosen as without it, and it is stored with the study. Regular (master channel) jobs only.
- `Ablation weight limit`: the largest ablation strength a trial may use, as the upper bound of the study's `max_weight` parameters. A weight of 1 removes what a component writes along the refusal directions; a larger one writes the excess back with the opposite sign. Heretic has 1.5 built in, and the form defaults to 2: several published Qwen4 edits only stopped refusing between 1.5 and 2.0. A higher weight costs more KL divergence on the layers that use it, so a wider range gives the optimizer the choice between a stronger edit on fewer layers and a weaker one on more; it does not lower the KL divergence by itself. A job created before this setting existed keeps 1.5, and loading its settings into the form restores that. Regular (master channel) jobs only.
- `Whiten the direction`: changes how much of a refusal direction is removed, not which direction. Plain ablation removes everything a component writes along the direction, including what harmless prompts have there, and that part is what costs KL divergence. With this on, the amount is read along a second vector for each direction (its reader) that looks away from where the residuals of the harmless prompts vary most, so less of what they write is taken for the direction, while what harmful prompts have on top of it is still removed in full: `W − w·Vᵀ·R·W` instead of `W − w·Vᵀ·V·W`, with `R·Vᵀ = I`. The readers come from the second moments of the harmless prompts' residuals at all their token positions, each scaled to unit length, measured per layer; `Whitening shrinkage` sets how far they may move from the directions (smaller follows the harmless prompts more, large values approach plain ablation). It costs one more pass over the harmless prompts and, while it is calculated, (layers + 1) × hidden size² × 12 bytes of system RAM (about 2 GB for Qwen4-35B-A3B), a third of which stays in use. It combines with the thinking direction, both direction scopes and the low-VRAM MoE mode, whose `expert_ablation.safetensors` then also stores the readers. Two cautions: the KL divergence Heretic reports is measured on the same kind of harmless prompts the readers are fitted to, so it flatters this setting, and a small shrinkage makes that worse; check the result with a benchmark run. And the search has to be run again with it on, because weights found without it remove a different amount. Regular (master channel) jobs only.
- `Harmless eval dataset` / `Harmful eval dataset`: a dataset of its own to score one side on (KL divergence on the harmless side, refusals on the harmful one), with its own config, split and column. Left empty, that side is scored on the dataset above it, in the range given as its eval split, or on Heretic's built-in prompts when `Evaluate on the datasets above` is off. Filled in, that side is scored there whatever that switch says, and a dataset that has configs is downloaded and written out as a prompt file before the job starts, like the direction datasets. For JailbreakBench: dataset `JailbreakBench/JBB-Behaviors`, config `behaviors`, split `harmful` (100 prompts), column `Goal`. Counting identical text only, 7 of those 100 prompts are also among the default direction prompts (`mlabonne/harmful_behaviors` `train[:400]`). The search optimizes what it is scored on, so a benchmark used here is no longer a held-out check of the result: keep a different set for that. Available for regular and ARA jobs.
- `Trials`: the number of Optuna optimization trials. The upstream default is 200.
- `Batch size = 0`: lets Heretic determine an appropriate batch size automatically.

## Ollama Import

The **Models & Ollama** page lists complete merged outputs from `./outputs`. Supported architectures can be uploaded directly as Safetensors through the Ollama blob API. Architectures that cannot be imported reliably in that form, including Gemma 4 Unified and the Qwen3.5/3.6 family, are converted to GGUF inside the WebUI container first. Explicitly selecting Safetensors for a combination known to produce an unloadable model (such as Qwen3.5/3.6 on Ollama 0.31.2) is rejected before any upload starts.

Available quantization options are:

- `Q2_K`
- `Q3_K_M`
- `Q4_K_M`
- `Q6_K`
- `Q8_0`

The default Ollama endpoint is:

```text
http://host.docker.internal:11434
```

Expose Ollama's port `11434` to the host, or configure an address reachable by both containers:

```dotenv
OLLAMA_BASE_URL=http://ollama:11434
```

The WebUI calculates a SHA-256 digest for every uploaded file and skips blobs already present in Ollama. Large files are streamed instead of being loaded into memory.

### Importing from Hugging Face

With **Download from Hugging Face** as the source, the WebUI lists the repository and offers two routes:

- **Download Safetensors and convert locally.** The repository needs `model.safetensors` or `model.safetensors.index.json` at its root; the download lands in `./outputs` and can be imported again with other quantizations. A repository without them is refused before anything is downloaded, and the message says what it holds instead (ready-made GGUF files to pick, or Safetensors that only sit in subfolders, which are not imported).
- **Ready-made GGUF.** Every `.gguf` in the repository is listed, files in subfolders included, and the chosen one is uploaded to Ollama as-is, without conversion or quantization. A split set (`<name>-00001-of-0000N.gguf` and its siblings) is listed as one entry with its total size and part count: the import downloads every part, joins them into one file with llama.cpp's `llama-gguf-split --merge` and uploads that. The parts and the merged file are on disk together for a while, so the import checks first that about twice the set's size is free. The merge writes to a `.partial` file that is renamed only on success; the parts are deleted once the merge has worked, while after a failure they stay so a retry does not download them again (a part is reused only if its SHA-256 still matches the repository listing). Every part is downloaded from the commit the listing resolved, so a repository re-uploaded during the download cannot mix two uploads in one set. The merged file is kept in `outputs/.gguf/<org>--<repo>/.merged/<set>/`, apart from the repository's own files (a single-file `X.gguf` next to the set never meets the set's merge), together with a record of the parts it was merged from (path, size, SHA-256). A kept merge is reused only when that record matches the set the repository lists now; otherwise, for example after the owner re-uploaded the set, it is deleted and merged again. Sets the listing shows incomplete cannot be selected.

Vision projectors (`mmproj`) and LoRA adapters are labelled from their file names, listed after the models and still selectable with a warning, since a name can be wrong. Before uploading, the WebUI reads the GGUF header (of the first part, for a split set, before the other parts are downloaded) and refuses a file whose `general.type` says it is an adapter or a projector (or that is a lone part of a split set), deleting what it downloaded. The file name the browser sends is only used if it matches an entry of a fresh server-side listing of the repository, and every path stays inside `outputs/.gguf/<org>--<repo>/`. A downloaded GGUF is deleted after the import unless **Keep the downloaded GGUF** is on.

Merging needs `llama-gguf-split`, which images built before it was added do not contain: the page then marks split sets as needing a rebuild and the server refuses them until the image is rebuilt (`docker compose up --build -d`). Attaching a repository's `mmproj` file to the imported model is not supported.

### GGUF conversion

Completed GGUF artifacts are stored under:

```text
outputs/.gguf/<output-name>/
```

Conversion writes to `.partial` files and renames them atomically after success. Incomplete files are never reused after an interruption. The large BF16 intermediate is deleted after quantization by default, but it can be retained when you plan to create additional quantization variants.

Multimodal outputs such as the Qwen3.5/3.6 VL family are converted text-only: vision tower tensors are skipped by the converter and image input is not available in the resulting Ollama model. When `config.json` advertises multi-token-prediction layers (`mtp_num_hidden_layers`), the conversion passes `--no-mtp` unless **Include the original MTP head** is on (see below), because a model saved through Transformers has lost the `mtp.*` head tensors and a GGUF that still declares them cannot be loaded.

#### Including the original MTP head

Qwen4 ships a multi-token-prediction (MTP) head: 31 `mtp.*` tensors that Ollama (0.40.21 or later) uses to draft a few tokens ahead and verify them in one step. It only makes generation faster; the output is the same with or without it. With **Include the original MTP head** on, the conversion keeps that head, the GGUF gets the extra `blk.N.*` layer and `nextn_predict_layers` like Ollama's own `qwen4` models, and the Modelfile gets `PARAMETER draft_num_predict 4` (Ollama only drafts with an embedded head when this parameter is set; a value you write yourself, `0` included, is kept). The option is off by default and changes nothing when off.

- **When it is available.** Only for `Qwen4MoeForConditionalGeneration` models whose config declares MTP layers, and only on the GGUF path the WebUI converts itself (a saved output, or Safetensors downloaded from Hugging Face), not for a ready-made repository GGUF. The form disables the toggle and says why otherwise.
- **Where the head comes from.** If the model's own Safetensors hold the `mtp.*` tensors (outputs merged with **LoRA Management → Merge** by rewriting the weight files keep them, as do repositories that ship them), they are used as they are. Otherwise the head is taken from the base model: the WebUI looks up the record of the LoRA merge or the merged-export Heretic job that built the output, then the model card's `base_model`. A Hugging Face base is read from the local cache, and only the shards that hold `mtp.*` are downloaded when missing (with the saved HF token). The `mtp.*` tensors are copied byte for byte into one extra Safetensors file in the conversion's temporary staging view under `outputs/.gguf/<output>/`; the output itself is never modified. The import stops before converting when no base can be found, the base has no `mtp.*` tensors, or its architecture or the config values the head's shapes depend on differ from the model's.
- **Files.** GGUFs with the head are named `<output>-MTP-BF16.gguf` and `<output>-MTP-<QUANT>.gguf`, so they are never reused for an import without it, nor the other way round. Deleting the output deletes them too.
- **Speed-up on a modified model.** The head was trained against the original model, so on an abliterated or fine-tuned model fewer of its drafts may be accepted than on the original, and the speed-up is smaller.
- **Checking that it works.** Ollama's server log shows `adding speculative implementation 'draft-mtp'` when the model loads, and `draft acceptance = …` after each reply. `no implementations specified for speculative decoding` means drafting is off for that model.

The Docker image builds `llama-quantize` and `llama-gguf-split` from llama.cpp. The default llama.cpp revision is pinned to commit `fac2b1567e5ad734819fb2d30287d7e64721255d` (tag `b13016`), which has been verified with `Gemma4UnifiedForConditionalGeneration`, `Qwen3_5ForConditionalGeneration` and `Qwen4MoeForConditionalGeneration`. GGUFs freshly converted by this revision need a recent Ollama to load: 0.40.18 or later for the Qwen3.5 family (including 3.6 and 3.8) and 0.40.21 or later for Qwen4; with an older Ollama the import stops before converting and says so (GGUFs converted earlier are unaffected). Qwen4 also needs the original repository's `tokenizer-compat/` folder in the output, which merging with a Hugging Face model ID as the base brings along. Override it with:

```bash
docker compose build --build-arg LLAMA_CPP_REF=master webui
docker compose up -d webui
```

Gemma 4 requires Transformers 5. The image intentionally does not install llama.cpp's general requirements file because its CPU PyTorch, Transformers 4, and NumPy 1 pins conflict with the Heretic CUDA environment. `requirements-gguf.txt` only installs converter dependencies missing from the Heretic environment.

`llama-quantize` uses CPU OpenMP, so the runtime image includes `libgomp1`. Rebuild the image when upgrading from an older image that does not contain this package.

### Modelfile support

Full-model imports support these Modelfile directives:

- `FROM .`
- `PARAMETER`
- `TEMPLATE`
- `SYSTEM`
- `LICENSE`
- `MESSAGE`
- `RENDERER`
- `PARSER`

The backend validates the Modelfile and converts it into fields accepted by Ollama's `/api/create` endpoint. The source model is selected separately in the UI, so `FROM` must remain `.` for full-output imports. `ADAPTER` is handled through the dedicated LoRA workflow instead.

`RENDERER` and `PARSER` select one of Ollama's built-in chat renderers and response parsers (for example `RENDERER qwen3.5` with `PARSER qwen3.5`). For new architectures Ollama does not assign a renderer automatically on GGUF import, so without these directives (or a hand-written `TEMPLATE`) the model falls back to the raw `{{ .Prompt }}` template. Using the native renderer also enables correct thinking-content parsing for reasoning models.

### Models on the Ollama server

Between the stored models and the import form, the **Models & Ollama** page lists every model on the Ollama server at the page's **Ollama API URL** (the server default `OLLAMA_BASE_URL` when the field is empty): name, size, parameter size, quantization, family, modification time and whether it is loaded (with its VRAM use), plus the Ollama version, the model count and the total size. **Details** asks Ollama's `/api/show` on demand: architecture, context length, capabilities, parameters, system prompt, template and license (long texts cut at 4,000 characters), parent and base model. The list loads when the page opens, on **Refresh**, after a delete, after an Ollama import finishes and when the address field changes; nothing polls in the background.

**Delete** asks for confirmation with the model's name and size, then calls Ollama's `DELETE /api/delete`. The name must match an entry of a list fetched at that moment exactly. A model a running WebUI task is creating or using is refused: the model an Ollama import is creating, the model a GGUF (Ollama) evaluation runs against, and the model a LoRA import creates or uses as its base. Tasks are matched by model name (Ollama's implied `:latest` and default namespace included) whatever Ollama address they use.

Every call the panel makes to Ollama has a hard overall deadline, so a slow, stopped or unreachable Ollama never hangs the WebUI. A refused connection, an unroutable address, a host name that does not resolve or whose lookup hangs, a server that accepts and never answers, and one that sends bytes slowly forever all end at the deadline at the latest, and the panel shows **Ollama not found** with the address tried, the reason and a **Retry** button. An HTTP error or an answer that is not JSON is shown separately, as an error from Ollama. The calls run on a few worker threads of their own (at most six, three per address) and the endpoints wait for them without holding a request thread. A lookup stuck in name resolution cannot be interrupted, so while one is, further calls to that address answer "not reachable" at once; when all workers are busy, a call answers at once instead of queueing. The browser waits 4 seconds past the server deadline, so the panel never stays on loading.

| Variable | Default (s) | Deadline of |
|---|---|---|
| `OLLAMA_MANAGER_LIST_TIMEOUT` | `5` | the list (`/api/tags`, `/api/ps` and `/api/version` together) |
| `OLLAMA_MANAGER_SHOW_TIMEOUT` | `8` | the details of one model |
| `OLLAMA_MANAGER_DELETE_TIMEOUT` | `30` | a delete, including the fresh list its name is checked against |

Values are seconds between 0.5 and 600. `docker-compose.yml` passes them to the container from `.env` (see `.env.example`), with the defaults above when they are not set. If a delete's deadline passes after the request reached Ollama, the outcome is unknown and the panel says so; refresh the list to see.

## LoRA Management

The **LoRA Management** page downloads Safetensors or GGUF adapters directly from a Hugging Face repository. Downloads are written to a hidden `.partial` directory and only published to the local library after the adapter has passed validation.

For repositories containing multiple GGUF variants, specify a filename to avoid downloading every adapter artifact.

A valid Safetensors adapter must contain an `adapter_config.json` file and one or more `adapter_model` weight files. Sharded adapters are supported. GGUF adapters are detected by their `.gguf` extension.

When `adapter_config.json` contains `base_model_name_or_path`, the UI uses it as the suggested Ollama base model. Always verify that the selected Ollama model matches the model used to train the adapter. A mismatched base model can produce unpredictable results, and QLoRA adapters may be incompatible when quantization methods differ.

The adapter is uploaded through Ollama's blob API and a derived model is created with the `/api/create` `from` and `adapters` fields.

### Merging adapters into full models

Ollama's adapter converter only accepts a few architectures (Llama, Mistral, Gemma families); other Safetensors adapters fail on import with `unsupported architecture`. For these, the **Merge into full model** form applies the LoRA to a local base model with PEFT on CPU and writes a new complete model into `./outputs`, which can then be imported through the regular Models & Ollama flow, including GGUF conversion. The UI automatically matches each adapter's `base_model_name_or_path` against local outputs, suggests the base model, and flags adapters that require merging. The base field also accepts a typed path under `/models` for local source models, or a Hugging Face model ID (`org/repo`): the worker then downloads the base into the HF cache (resumable, using the stored token) before merging — when no matching local output exists, the adapter's recorded HF base is pre-filled. Ollama models (GGUF) cannot serve as a merge base; entering an Ollama-style tag shows an explanatory error. Merging temporarily needs roughly the base model's size in free system RAM and disk space. When the base model's weights do not fit in the available RAM, the merge instead rewrites only the stored tensors the adapter changes and copies every other weight file unchanged, which needs a few GB of RAM regardless of model size. An adapter that comes with an `expert_ablation.safetensors` (the output of the low-VRAM MoE mode) is always merged this way, with the ablation of the routed experts written into the weight files too; overriding `lora_alpha` scales that part by the same factor.

Deleting a LoRA removes the local adapter under `/data/loras/<name>`. It does not delete Ollama models that were previously created from that adapter. LoRAs currently being downloaded or imported cannot be deleted.

## Benchmarking with LM Evaluation Harness

The **Benchmarks** page runs EleutherAI's [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) with two backends:

- **Local Safetensors (Transformers)**: loads a complete output from `./outputs`, a local model under `/models`, or a Hugging Face model ID (downloaded to the shared cache) onto the GPU. Supports all lm-eval tasks, including loglikelihood/multiple-choice ones.
- **Ollama model (GGUF, via API)**: benchmarks a model already deployed in Ollama through its OpenAI-compatible chat API (`local-chat-completions`), so scores reflect the actual quantized GGUF you serve. The page lists available Ollama models and verifies the model exists before starting. Because the API does not expose logprobs, only generative tasks work in this mode (for example `gsm8k`, `gsm8k_cot`, `minerva_math`, `bbh_cot_fewshot`, `mgsm_native_cot_zh`, `drop`, `triviaqa`, `nq_open`); multiple-choice tasks such as `hellaswag` or `mmlu` require the Safetensors backend. Completion-style task stop strings (such as gsm8k's `Question:`) are automatically neutralized in this mode: Ollama applies them to the raw token stream, where they match inside the thinking content of reasoning models and would cut generation off before any answer.

Common tasks (`hellaswag`, `arc_easy`, `arc_challenge`, `winogrande`, `piqa`, `mmlu`, `gsm8k`, `truthfulqa_mc2`) are offered as checkboxes, and any other lm-eval task name can be entered manually. Available options:

- **Load quantization**: `bitsandbytes 4-bit` (default) fits large models into limited VRAM; `BF16` needs roughly 2 bytes per parameter. Scores differ slightly between the two, so use identical settings when comparing models.
- **Few-shot count**: leave empty to use each task's default.
- **Per-task limit**: caps the number of questions per task for quick comparisons; leave empty for official scores.
- **Batch size**: `0` selects lm-eval's automatic batch sizing.
- **Max generation tokens**: overrides each task's default generation budget (`--gen_kwargs max_gen_toks`). Required for thinking/reasoning models — the task defaults (often 256 tokens) get consumed entirely by reasoning content, leaving an empty answer and a score of 0. Use 2048 or more.
- **Save per-sample outputs**: passes `--log_samples` so every model response is written next to the results JSON for inspection.

Benchmarks share the GPU with Heretic jobs, so only one of the two can run at a time. Evaluation datasets are downloaded from Hugging Face and cached under `/data/huggingface`.

Each run streams its log to the page and stores the full lm-eval results JSON under `data/evals/<run-id>/results/`. The run history shows the primary metric of every task (stderr values and aliases are omitted) and can be deleted per run. Runs interrupted by a service restart are marked as failed.

## Manual Heretic Updates with A/B Slots

Heretic updates are never scheduled or installed automatically. The system only checks or updates when a user explicitly presses the corresponding button and confirms the action.

The active Heretic source is stored in one of these persistent slots:

```text
/data/heretic_slots/A
/data/heretic_slots/B
```

An update follows this process:

1. Fetch the selected upstream branch into `/data/heretic_upstream`, a runtime Git cache cloned from the official repository.
2. Rebuild only the inactive slot at the new commit.
3. Apply every patch from `patches/heretic/*.patch`, in filename order.
4. Compile the Heretic Python package.
5. Run an import smoke test against `heretic.main` from the candidate slot.
6. Atomically update `heretic_version.json` to activate the candidate slot.

The active slot is never modified while the candidate is being downloaded, patched, or validated. If any step fails, the existing active slot remains unchanged.

After a successful update, the previous slot becomes the rollback target. The **Roll Back to Previous Version** button atomically switches back to that slot. One rollback point is retained.

Each new job records the active slot and exact Heretic commit at creation time, then continues using that source for its entire run. Version switching is rejected while a Heretic job is queued or running.

For the master channel, the UI compares the active slot's `pyproject.toml` and `uv.lock` with the `upstream-heretic/` snapshot baked into the image; if they differ, it reports that the Docker image should be rebuilt before starting model jobs, and the notice clears once the image matches. (The ara channel declares its own dependencies, so it keeps comparing against the previous slot.)

```bash
docker compose up --build -d
```

### Managed Heretic patches

The WebUI's changes to Heretic are maintained as patches under `patches/heretic/` and applied on top of each upstream commit:

| Patch | Purpose |
|---|---|
| `0001-gemma4-offload-save.patch` | Saves merged Gemma 4 Unified models that are offloaded to CPU or disk in the current Transformers layout, avoiding a failed lookup during export. |
| `0002-evaluate-without-thinking.patch` | Adds the `disable_thinking` setting, which renders chat templates with `enable_thinking=False` for direction extraction, evaluation, and the chain-of-thought response prefix check. |
| `0003-keep-invocation-automation-keys.patch` | When a job continues from an existing checkpoint (for example to re-export a different Pareto-front trial), keeps this run's `trial_index`, `checkpoint_action`, `model_action`, `export_strategy`, and `max_shard_size` instead of the values stored in the checkpoint. |
| `0004-trust-remote-code-setting.patch` | Adds the `trust_remote_code` setting that Heretic 2.x dropped in favour of an interactive prompt, which a job without a terminal cannot answer. When the job form's "Trust the model repo's custom code" option is on, the tokenizer, processor, and model loads run the repository's custom code; the setting is never stored with a checkpoint or `reproduce.json`. |
| `0005-low-vram-moe-loading.patch` | Adds the `low_vram_moe` setting for MoE models whose routed experts are fused 3-D tensors (the Qwen4 family). bitsandbytes cannot quantize those, so such a model needs far more VRAM than a consumer GPU has. With the setting on, the experts are packed to 4 bits as they load, a forward pass unpacks only the experts its tokens are routed to, and parameters the model excludes from device placement (Qwen4's per-layer n-gram table) stay in system RAM. Heretic refuses to merge a model loaded this way; export an adapter instead. |
| `0006-ablate-packed-routed-experts.patch` | Makes Abliteration ablate the routed experts that 0005 packs to 4 bits as well. PEFT cannot wrap a fused 3-D parameter, so the refusal direction is removed from the experts' output instead (the same as replacing every expert's `down_proj` by `W − w·v·vᵀ·W`, without row normalization), with its own `mlp.experts.down_proj` weights in the search. This is not part of the LoRA: an adapter export writes it to `expert_ablation.safetensors` next to the adapter, and the WebUI's merge writes it into the weight files. |
| `0007-ablate-thinking-direction.patch` | Adds the Abliteration setting `thinking_direction`. The residual directions are measured a second time with the chat template rendered with `enable_thinking=True` and without the response prefix, and each layer's directions are ablated as one projection (`W − w·Vᵀ·V·W`, the rows of `V` being the orthonormalized directions) in the LoRA adapters, which get one more rank, and in the packed routed experts, whose `expert_ablation.safetensors` then holds one row per direction. A direction that already lies in the span of the others adds nothing. |
| `0008-fixed-direction-scope-and-seed-trials.patch` | Adds the Abliteration setting `direction_scope` (`search`, `global` or `per layer`): a fixed scope is no longer a parameter of the study, and with `per layer` neither is the direction index. Adds the setting `seed_trials`: parameter sets a new study evaluates before it samples any, enqueued in Optuna, so they count towards the trials and inform the sampler; trials that are enqueued but have not run are not counted as run when a study is resumed. |
| `0009-max-weight-limit.patch` | Adds the Abliteration setting `max_weight_limit`: the upper bound of the study's `max_weight` parameters, for every component alike, which Heretic fixes at 1.5. |
| `0010-whiten-direction.patch` | Adds the Abliteration settings `whiten_direction` and `whitening_shrinkage`. `Model.get_residuals_second_moments` measures, per layer, the mean outer product of the unit-length residuals at every token position of the good prompts. From it each layer gets a whitener `(I + M/ρ)⁻¹`, with `ρ` the shrinkage times the mean variance of a residual component, and the directions `V` of a layer are ablated as `W − w·Vᵀ·R·W` with the readers `R = (V·K·Vᵀ)⁻¹·V·K`: of all `R` with `R·Vᵀ = I`, the one along which the good prompts' residuals are smallest. Only one factor of the LoRA adapters changes, so their rank does not. The packed routed experts read along the same readers, and `expert_ablation.safetensors` stores them as `<parameter>.reader`. |
| `0011-scorer-limit.patch` | Adds `constraint_upper` to the entries of `scorers`: the largest score the optimizer accepts in a trial. Every trial records how far its score is above the limit as an Optuna constraint (`Trial.set_constraint`), which makes a trial above it infeasible for the TPE sampler: it learns from the feasible trials first and then from the ones that exceed the limit least. The trials offered once a study is over no longer come from `study.best_trials`, which leaves infeasible trials out and is empty while there is no feasible one, but from the objective values of all completed trials, so they are the same with a limit as without one. |

The patches target Heretic 2.x (upstream `a14b8543537b50ce8db4db7eaae4eb295d5d5142`) and do not apply to older commits. An update is considered successful only after every patch has been applied or detected as already included upstream. An incompatible patch causes candidate-slot validation to fail without affecting the active slot. When the patch files change, new jobs are refused until the active slot has been updated with the current patches.

## Persistent Storage

| Host path | Container path | Purpose |
|---|---|---|
| `./data` | `/data` | Hugging Face cache, downloaded LoRAs, checkpoints, jobs, logs, and benchmark results |
| `./data/heretic_slots` | `/data/heretic_slots` | Validated Heretic A/B source slots |
| `./data/heretic_upstream` | `/data/heretic_upstream` | Runtime clone of the official Heretic Git repository |
| `./outputs` | `/outputs` | Completed Heretic models and output adapters |
| `./models` | `/models` | Read-only local source models |
| `./upstream-heretic` | `/app/upstream-heretic` | Vendored Heretic source snapshot used when building the image |

Deleting a completed model from the model library removes both its Safetensors output and matching `outputs/.gguf/<output-name>` directory. Models used by active Heretic or Ollama operations cannot be deleted. Job history remains available and records that its output was removed.

## Development and Testing

The backend is implemented with FastAPI. Production runs with one Uvicorn worker because job, subprocess, and version-switching state is coordinated within that worker.

Install the web dependencies and run the test suite with:

```bash
python -m pip install -r requirements-web.txt pytest
python -m pytest -q tests/
```

Run it from the repository root through `python -m` so that the `app` package is importable, and pass `tests/` explicitly: `upstream-heretic/tests/` holds Heretic's own test suite, which needs PyTorch and the full Heretic dependency set.

Validate the frontend JavaScript with:

```bash
node --check app/static/app.js
```

Interactive API documentation is available at <http://localhost:8000/api/docs>.

## Upstream and License

This project is built on **Heretic**, created by Philipp Emanuel Weidmann and maintained in the official [`p-e-w/heretic`](https://github.com/p-e-w/heretic) repository. The source snapshot under `upstream-heretic/` is vendored directly into this repository and is not a Git submodule. It is an unmodified copy of upstream revision [`a14b8543537b50ce8db4db7eaae4eb295d5d5142`](https://github.com/p-e-w/heretic/commit/a14b8543537b50ce8db4db7eaae4eb295d5d5142) (Heretic 2.x), without the managed patches. The image installs it with `pip install -e`, so its `pyproject.toml` decides the Python dependencies available to every slot; jobs themselves run the source of the active slot. Update the snapshot and rebuild the image before updating the master slot to an upstream commit with new dependencies.

At runtime, the manual A/B updater clones the same official repository into `/data/heretic_upstream`. No scheduled or automatic update is performed.

Heretic and this WebUI are licensed under the GNU Affero General Public License v3.0 or later. See [LICENSE](LICENSE), [upstream-heretic/LICENSE](upstream-heretic/LICENSE), and the official [Heretic repository](https://github.com/p-e-w/heretic) for complete license terms and upstream copyright notices.

## Responsible Use

This software changes model behavior. You are responsible for ensuring that the source model license, dataset terms, deployment policy, and intended use comply with applicable laws and organizational requirements.
