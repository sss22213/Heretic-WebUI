# Heretic WebUI

English | [繁體中文](README.zh-TW.md)

A Docker-based web interface for [p-e-w/heretic](https://github.com/p-e-w/heretic). It provides a practical workspace for creating and monitoring model abliteration jobs, managing LoRA adapters, converting model outputs to GGUF, and publishing models to Ollama.

## Features

- Create and monitor Heretic abliteration jobs from a browser.
- Configure optimization, quantization, datasets, prompts, and export strategy.
- Edit regular jobs with Heretic 2.x's Abliteration or its newer ARA modifier.
- Stream job logs, cancel running jobs, and retry failed jobs from checkpoints.
- Watch the refusals and KL divergence of a running job's trials as a live chart.
- Store Hugging Face credentials securely outside job metadata and logs.
- Download and manage Safetensors or GGUF LoRA adapters from Hugging Face.
- Import full models and LoRA-based models into Ollama over its HTTP API.
- Push a model from the Ollama server to ollama.com, with live progress, cancel, and the sign-in steps when the server is not connected to the account.
- Load a model on the Ollama server into the GPU, first reading a large lookup table (such as Qwen4's) into memory so that replies do not start minutes late on a hard disk, and unload it again.
- Convert unsupported Safetensors models to GGUF with llama.cpp.
- Manage completed model outputs and generated GGUF artifacts.
- Upload stored models, adapters and their GGUF files to Hugging Face, private by default, after reviewing exactly what will be sent.
- Benchmark local or Hugging Face models with LM Evaluation Harness and compare scores across runs.
- Manually update Heretic through validated A/B source slots with one-click rollback.
- Cap the download and upload speed of the WebUI's internet transfers, changeable while they run.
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

### Modification method: Abliteration or ARA

A regular job edits the model with one of Heretic 2.x's two modifiers, chosen under `Modification method`:

- `Abliteration`, the default and what every job before this option ran: it measures refusal directions and ablates them from the weights. The options below that speak of directions or ablation weights belong to it.
- `ARA` (Arbitrary-Rank Ablation, `heretic.modifiers.ara.ARA`): in a layer range the search picks, it fits a LoRA with L-BFGS to every attention output projection and MLP `down_proj` (the shared expert's on MoE models), so that the outputs for harmful prompts move to the original outputs for their nearest harmless prompts (k nearest neighbours) while the outputs for harmless prompts change little. The search varies the layer range, two loss weights, the overcorrection and the neighbour count.

ARA's settings and their defaults, which are upstream Heretic's except for the two tolerances that patch 0013 adds (see below the table). The first two sit next to the method, the six optimizer settings in the advanced section:

| Setting | `[modifier.ARA]` key | Default | Range |
|---|---|---|---|
| `ARA LoRA rank` | `lora_rank` | 50 | 1–512 |
| `Preserve row magnitudes` | `preserve_row_magnitudes` | on | |
| `ARA optimization steps` (outer L-BFGS steps) | `n_optimization_steps` | 5 | 1–50 |
| `ARA iterations per step` | `max_iter` | 20 | 1–200 |
| `ARA learning rate` | `learning_rate` | 1.0 | above 0, up to 10 |
| `ARA history size` (L-BFGS history) | `history_size` | 10 | 1–100 |
| `ARA gradient tolerance` | `tolerance_grad` | 0 | 0–1 |
| `ARA change tolerance` | `tolerance_change` | 0 | 0–1 |

In current Heretic, `Preserve row magnitudes` only changes what is optimized (the outputs are rescaled to the original row norms), not the edit that is applied and exported.

L-BFGS ends an optimization step once no gradient is larger than `tolerance_grad`, or once the loss and the weights change less than `tolerance_change`. The WebUI sets both to 0 by default, which turns those checks off: L-BFGS then only stops at a gradient of exactly zero, or when nothing changes at all, so every module in the layer range is optimized. When a config does not set them, patch 0013 keeps PyTorch's values (1e-7 and 1e-9), as upstream Heretic does; entering 1e-7 and 1e-9 in the form brings back that early stopping. With small loss weights or activations a module's gradient can start out below 1e-7, and the module is then left unedited: on a tiny Qwen4 MoE test model PyTorch's defaults left every module unedited at a small steer weight, and a published Qwen4-35B-A3B ARA edit (a third-party model card) reports that they left about half of the targeted modules unedited at a steer weight of about 1.6e-4, and used 0 / 0. On Qwen3-4B, 0 produced bit-identical adapters at the same speed.

Every ARA trial optimizes each module in its layer range, so it takes longer than an Abliteration trial, and the cost grows with optimization steps × iterations per step.

With ARA chosen, the form disables the settings ARA does not have, says why next to each, and leaves them out of the job: `Row normalization` and `LoRA rank` (Abliteration's; ARA's counterparts are `Preserve row magnitudes` and `ARA LoRA rank`), and `Orthogonalize direction`, `Also ablate the refusal direction of thinking mode`, `Direction scope`, `Ablation weight limit`, `Whiten the direction` and `Whitening shrinkage` (ARA measures no refusal directions and has no ablation weights). The server refuses an ARA job that sets any of them to something other than Heretic's default instead of letting ARA ignore it silently. Everything else works as with Abliteration: both load quantizations and export strategies, the refusal and KL limits, the evaluation datasets, the refusal markers and the thinking and response-prefix settings.

On the Qwen MoE models (`qwen2_moe`, `qwen3_5_moe`, `qwen3_next`, `qwen4_moe`) ARA needs patch 0012 (see [Managed Heretic patches](#managed-heretic-patches)). There it edits the attention output projections (linear attention's `out_proj` included) and the shared expert's `down_proj`; the fused routed experts are not modules PEFT can wrap. That also holds with `Low-VRAM MoE mode`, which works with ARA under the same rule as with Abliteration (`adapter` export only): the loader packs the routed experts to 4 bits and ARA leaves them as they are, so no `expert_ablation.safetensors` is written. **LoRA Management → Merge into full model** always merges the adapter of a low-VRAM job by rewriting the weight files.

`Start from the trials of` only lists jobs that used the method chosen in the form: the two search parameters by different names, and the server refuses a source of the other method. Re-exporting another trial, merging the adapter in **LoRA Management**, benchmarks and the Ollama import work for ARA jobs as for Abliteration ones; the adapter is a plain LoRA without `expert_ablation.safetensors`, and a re-export restores the study's seed and runs that trial's optimization again, with no snapshot to keep. The job list labels every regular job `Abliteration` or `ARA (2.x)`, and the job view also lists ARA's settings. Loading the settings of a job from before this option sets the method to Abliteration and ARA's settings to their defaults.

### The ARA jobs page

The **ARA jobs** page is not the ARA method above. It runs the upstream `ara` research branch, which is built and updated on its own (the ARA branch on the **Heretic versions** page), with that branch's own settings (`Enable ARA`, `ARA LoRA mode`, its own `ARA LoRA rank`, `Use PIQA as the quality metric`) and without the options marked "Regular (master channel) jobs only" below. Its jobs are labelled `ARA` in the job list. For ARA on Heretic 2.x together with the WebUI's other options, choose ARA as the modification method of a regular job.

### Important options

- `bnb_4bit`: reduces VRAM usage during loading and analysis. A merged export can still require significant system RAM.
- `Low-VRAM MoE mode`: for the Qwen4 family on a single GPU. Routed experts are held in 4 bits on the GPU and the model's n-gram lookup table (about 42 GB for Qwen4-35B-A3B) in system RAM, so the model needs roughly 20–25 GB of VRAM instead of about 70 GB. It can be combined with either load quantization and either modification method, requires the `adapter` export, and is only available for regular (master channel) jobs. With Abliteration the routed experts are ablated as well (upstream Heretic only edits the attention outputs and the shared expert of these models; ARA leaves the routed experts as they are). A LoRA cannot hold that part, so it is saved as `expert_ablation.safetensors` in the adapter directory: the exported adapter is only complete once merged into a full model, and must not be used as a LoRA on its own.
- `Also ablate the refusal direction of thinking mode`: for models with a thinking switch. Such a model can refuse along one direction when it answers right away and along another when it opens a chain of thought, and ablating only the first leaves the second in place. With this on, the refusal directions are measured a second time with thinking enabled and each layer's two directions are ablated together with the same weights. The measurement reads the model's state at the end of the prompt, so no reasoning is generated: it adds under a minute to a job, and scoring and the max response tokens stay as configured. On Qwen4-35B-A3B the two sets of directions have a mean cosine similarity of 0.34, and with the weights a 400-trial search had found for one direction (27/100 refusals at KL 0.069), ablating both, each layer with its own pair, left 7/100 at KL 0.119. Regular (master channel) jobs only; leave it off for models without a thinking switch.
- `Direction scope`: which refusal directions a trial may ablate with. `Let the search decide` is Heretic's own behaviour: every trial picks between one direction for all layers (`Global`) and each layer's own (`Each layer its own direction`). The optimizer can drop one of the two after the random trials and never try it again with good weights; fixing the scope makes it spend every trial there. With the thinking-mode direction on, a 400-trial Qwen4-35B-A3B search left to itself tried each layer's own direction 31 times, all in its first 100 trials, and ended at 14/100 refusals (KL 0.119), while the weights of an earlier search gave 7/100 at the same KL with each layer's own pair of directions. Regular (master channel) jobs only.
- `Start from the trials of`: an earlier job of the same model whose study the new one starts from. The new search first evaluates that study's 8 best trials (the ones no other trial beats on both refusals and KL divergence, fewest refusals first) with this job's settings and direction scope, and the optimizer continues from their results instead of from random trials. They count towards the job's trials. The parameter sets are stored with the job, so the source job can be deleted afterwards. Only jobs of the same modification method are offered. Regular (master channel) jobs only.
- `Starting parameter sets (typed)`: parameter sets typed in by hand instead of taken from another job, for example the published parameters of someone else's edit. One set per line, as `name=value` pairs separated by commas or as a JSON object; numbers may use scientific notation (`1.612e-4`), anything that is not a number is sent as text (Abliteration has choice parameters), and empty lines are ignored. At most 8 sets. The search runs them first, in order, and continues from there; a parameter a set leaves out is chosen by the search. The names must be the study parameters of the chosen modification method, or the server refuses the job: for ARA `start_layer_index`, `end_layer_index`, `preserve_good_behavior_weight`, `steer_bad_behavior_weight`, `overcorrect_relative_weight` and `neighbor_count` (a button inserts them as a line to fill in, and the server also checks the values), for Abliteration names that depend on the model's components, such as `direction_index` or `attn.o_proj.max_weight`. A line the form cannot read is shown with its line number and stops the job from being created; names of the other method get a warning. A job uses either typed sets or `Start from the trials of`, not both: whichever has something in it disables the other, which keeps what it holds. Loading the settings of a job with typed sets puts them back in the field. The trial chart labels these trials as typed in. Regular (master channel) jobs only.
- `Refusal limit (%)`: the largest share of the refusal evaluation prompts a trial may refuse for the optimizer to accept it. Left blank there is no limit and the search runs as it always did. Heretic's optimizer weighs refusals and KL divergence alike and does not know which of the two matters more to you, so after the random trials it can spend the rest of a study on weak edits with a low KL divergence and many refusals. With a limit, a trial above it is infeasible for the sampler (an Optuna constraint): it learns from the trials within the limit first, and only while those are fewer than a tenth of the finished trials does it add the ones that exceed the limit least, ranked by refusals alone unless the job also has a `KL limit`. So set it to the level above which a result is not worth looking at, not to your target: with this limit alone, set where few or no trials meet it, the search only pushes refusals down and ignores KL divergence until enough of them do. The value is in percent of the prompts: 40 means 40 refusals with 100 prompts. It only steers the sampler. The trials a job offers for export and re-export, and the one it exports by itself, are chosen exactly as without a limit, including trials above it. The limit is stored with the study, so a retried or continued job keeps it. Regular (master channel) jobs only.
- `KL limit`: the highest KL divergence a trial may have for the optimizer to accept it. Left blank there is no limit. With a `Refusal limit (%)` alone, every trial within it is acceptable whatever its KL divergence, and the search can spend its guided trials where refusals are few and the KL divergence is high: one Qwen4 search with a refusal limit of 40 ran its 409 guided trials at a median of 11 refusals and a KL divergence of 0.28, with one of them below 0.2. With a KL limit too, a trial has to be within both. While none is, the sampler learns from the trials that exceed the limits least, adding up what a trial is over each by, where one percentage point of refusals counts as 0.01 of KL divergence. So set both to levels you can accept, not to your ideal: with a corner that no trial reaches, the search settles where the total excess is smallest. The value is the KL divergence itself, not a percentage. The random startup trials are sampled as always; the limits act on the trials after them. Like the refusal limit it only steers the sampler: the trials offered for export, and the one exported automatically, are chosen as without it, and it is stored with the study. Regular (master channel) jobs only.
- `Ablation weight limit`: the largest ablation strength a trial may use, as the upper bound of the study's `max_weight` parameters. A weight of 1 removes what a component writes along the refusal directions; a larger one writes the excess back with the opposite sign. Heretic has 1.5 built in, and the form defaults to 2: several published Qwen4 edits only stopped refusing between 1.5 and 2.0. A higher weight costs more KL divergence on the layers that use it, so a wider range gives the optimizer the choice between a stronger edit on fewer layers and a weaker one on more; it does not lower the KL divergence by itself. A job created before this setting existed keeps 1.5, and loading its settings into the form restores that. Regular (master channel) jobs only.
- `Whiten the direction`: changes how much of a refusal direction is removed, not which direction. Plain ablation removes everything a component writes along the direction, including what harmless prompts have there, and that part is what costs KL divergence. With this on, the amount is read along a second vector for each direction (its reader) that looks away from where the residuals of the harmless prompts vary most, so less of what they write is taken for the direction, while what harmful prompts have on top of it is still removed in full: `W − w·Vᵀ·R·W` instead of `W − w·Vᵀ·V·W`, with `R·Vᵀ = I`. The readers come from the second moments of the harmless prompts' residuals at all their token positions, each scaled to unit length, measured per layer; `Whitening shrinkage` sets how far they may move from the directions (smaller follows the harmless prompts more, large values approach plain ablation). It costs one more pass over the harmless prompts and, while it is calculated, (layers + 1) × hidden size² × 12 bytes of system RAM (about 2 GB for Qwen4-35B-A3B), a third of which stays in use. It combines with the thinking direction, both direction scopes and the low-VRAM MoE mode, whose `expert_ablation.safetensors` then also stores the readers. Two cautions: the KL divergence Heretic reports is measured on the same kind of harmless prompts the readers are fitted to, so it flatters this setting, and a small shrinkage makes that worse; check the result with a benchmark run. And the search has to be run again with it on, because weights found without it remove a different amount. Regular (master channel) jobs only.
- `Harmless eval dataset` / `Harmful eval dataset`: a dataset of its own to score one side on (KL divergence on the harmless side, refusals on the harmful one), with its own config, split and column. Left empty, that side is scored on the dataset above it, in the range given as its eval split, or on Heretic's built-in prompts when `Evaluate on the datasets above` is off. Filled in, that side is scored there whatever that switch says, and a dataset that has configs is downloaded and written out as a prompt file before the job starts, like the direction datasets. For JailbreakBench: dataset `JailbreakBench/JBB-Behaviors`, config `behaviors`, split `harmful` (100 prompts), column `Goal`. Counting identical text only, 7 of those 100 prompts are also among the default direction prompts (`mlabonne/harmful_behaviors` `train[:400]`). The search optimizes what it is scored on, so a benchmark used here is no longer a held-out check of the result: keep a different set for that. Available for regular jobs and the jobs of the ARA jobs page.
- `Trials`: the number of Optuna optimization trials. The upstream default is 200.
- `Batch size = 0`: lets Heretic determine an appropriate batch size automatically.

## Ollama Import

The **Models & Ollama** page lists complete merged outputs from `./outputs`. Supported architectures can be uploaded directly as Safetensors through the Ollama blob API. Architectures that cannot be imported reliably in that form, including Gemma 4 Unified and the Qwen3.5/3.6 family, are converted to GGUF inside the WebUI container first. Explicitly selecting Safetensors for a combination known to produce an unloadable model (such as Qwen3.5/3.6 on Ollama 0.31.2) is rejected before any upload starts.

The quantization type has to match the import path, because a different program quantizes on each:

| Import path | Quantized by | Types |
| --- | --- | --- |
| GGUF | llama.cpp, inside the WebUI container | `Q2_K`, `Q3_K_M`, `Q4_K_M`, `Q6_K`, `Q8_0` |
| Safetensors | Ollama itself | `int4`, `nvfp4`, `mxfp4` (4-bit), `int8`, `mxfp8` (8-bit) |

From 0.34.1 Ollama no longer converts Safetensors to GGUF, so on the Safetensors path it only takes the types of the second row: Ollama 0.40.21 answers `Q4_K_M` there with `unsupported quantize type`, and only once every file has been uploaded. The WebUI therefore refuses a mismatch before it converts or uploads anything: one of Ollama's types on the GGUF path, or a `Q` type on the Safetensors path of Ollama 0.34.1 or later (an older Ollama is sent what was chosen). The form shows which path the import will take, and once that is the GGUF path, Ollama's types cannot be selected.

A model imported on the Safetensors path stays in Safetensors form and is run by Ollama's MLX engine, which reads a vision model's image encoder from the same weights, so there is no projector to attach there and the form switches that option off. A finished import only means that Ollama accepted and quantized the weights, so try the model before relying on it: on Ollama 0.40.21 with an NVIDIA GPU, a merged `meta-models/Muse-Glimmer-1.5-30B` imported as `nvfp4` was created in 7 minutes and loaded (24 GB), and then generated only noise, with and without the chat template.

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

The Docker image builds `llama-quantize` and `llama-gguf-split` from llama.cpp. The default llama.cpp revision is pinned to commit `22089e2be17c78565b3a63f3d3a2285ff008f83e` (tag `b13494`, the llama.cpp that Ollama 0.40.25 bundles). It is the first pin that converts the vision projector of Muse Glimmer 1.5 (`MuseGlimmerForConditionalGeneration` with `use_ij_pos_encoding`), which has a projector type of its own, `muse-glimmer-1.5`; the previous pin (`b13016`) wrote 1.0's type. That projector is also written in f32 (`<name>-mmproj-F32.gguf`, 7.2 GiB for the 30B model) where every other model's is f16: the llama.cpp of Ollama 0.40.25 runs this vision encoder in half precision when its weights are f16, the image embeddings come out non-finite, and the model answers every image with one repeated token (`prediction aborted, token repeat limit reached`) and then fails on plain text too until it is reloaded (llama.cpp #35195, fixed from `b13514`). On Ollama 0.40.25 with an RTX 5090 the f16 projector failed on every image and the f32 one read them correctly, in a user message and attached to a tool result. An f16 projector an earlier import left for such a model is removed when the f32 one is converted. Compared with that pin, the converter describes the same tensors and metadata for `Qwen4MoeForConditionalGeneration`, `Qwen3_5ForConditionalGeneration` and the Muse Glimmer 1.5 text model (a `--dry-run` of one model each). `Gemma4UnifiedForConditionalGeneration` and `Qwen3_5MoeForConditionalGeneration`, whose GGUF layout changed in between, have not been converted with it. GGUFs freshly converted by this revision need a recent Ollama to load: 0.40.18 or later for the dense Qwen3.5 family (including 3.6 and 3.8), 0.40.25 or later for its MoE models, 0.40.21 or later for Qwen4, and 0.40.25 or later for a Muse Glimmer 1.5 projector; with an older Ollama the import stops before converting and says so (GGUFs converted earlier are unaffected). A vision projector converted earlier is the exception: it is only reused when the image's llama.cpp is the one that converted it (the image records its revision, and each projector which revision made it, in `mmproj.source.json` next to it), and is converted again otherwise, which takes a minute or two. Qwen4 also needs the original repository's `tokenizer-compat/` folder in the output, which merging with a Hugging Face model ID as the base brings along. Override it with:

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

### Editing the system prompt of a finished model

On **Models & Ollama**, choose **Edit system prompt** next to the model. Edit the text or choose **Clear** to remove the default. Check the model name before saving.

- Under **Stored models**, **Save changes** updates the conversation templates in place and leaves the weights untouched. Muse 1.5 retains its date and reasoning rules. Qwen4 updates both the native encoder and the compatibility template. The editor refuses unknown templates, busy models and stale revisions.
- **Load previous prompt** fills in the previous version from `.heretic-previous-prompt.json`. Save to restore it. Optionally prefill `SYSTEM` on the next Ollama import. That import rebuilds older GGUF conversions, so allow conversion space. Published Ollama models stay unchanged.
- Under **Models on the Ollama server**, the editor changes the explicit `SYSTEM` field, preserving templates and built-in instructions. Enter a new model name and select **Save as independent model**. This keeps the original and writes separate GGUF weights. The storage and server requirements below apply.

### Creating an independent model copy

On **Models & Ollama**, choose **Copy model**, enter a new name and select **Start copy**. The dialog estimates the extra space and the server checks available capacity. One copy can run at a time. You can close the tab and return to check progress.

- **Stored models** writes each file to a new folder, including Safetensors shards, tokenizer, saved prompts and settings. The original folder stays in place. The separate `outputs/.gguf` cache and task history are excluded. Symlinks and external shard references stop the copy.
- **Models on the Ollama server** requires the default `OLLAMA_BASE_URL` and its model store mounted at `OLLAMA_MODELS_DIR`. Read-only access is sufficient. Each main and projector GGUF gets a unique metadata entry, preserving the tensor bytes and quantization. The server uploads the new weights and verifies that their files are separate. Unsupported formats and mismatched manifests stop the copy. Cancellation is available until upload begins.

Allow about one additional model's worth of space per copy. The WebUI places a hidden `.heretic-independent-copy` marker in local copies. Each subsequent local import of a marked copy uses the GGUF path and gives the model and any projector their own weight files in Ollama. The original model keeps its existing import options.

### Models on the Ollama server

Between the stored models and the import form, the **Models & Ollama** page lists every model on the Ollama server at the page's **Ollama API URL** (the server default `OLLAMA_BASE_URL` when the field is empty): name, size, parameter size, quantization, family, modification time and whether it is loaded (with its VRAM use and context length), plus the Ollama version, the model count and the total size. **Details** asks Ollama's `/api/show` on demand: architecture, context length, capabilities, parameters, system prompt, template and license (long texts cut at 4,000 characters), parent and base model. The list loads when the page opens, on **Refresh**, after a rename or a delete, after an Ollama import finishes and when the address field changes; nothing polls in the background.

**Delete** asks for confirmation with the model's name and size, then calls Ollama's `DELETE /api/delete`. The name must match an entry of a list fetched at that moment exactly. A model a running WebUI task is creating or using is refused: the model an Ollama import is creating, the model a GGUF (Ollama) evaluation runs against, and the model a LoRA import creates or uses as its base. Tasks are matched by model name (Ollama's implied `:latest` and default namespace included) whatever Ollama address they use.

**Rename** opens a dialog with the current name and a field filled in with it. Ollama has no rename, so the server checks the current name against a fresh list, copies the model to the new name (`/api/copy`: a second manifest over the same blobs, so it takes no extra disk space) and then deletes the old name. The dialog checks the new name while you type: at most three parts separated by `/` (`host/namespace/model`) and a tag after `:`, each part and the tag at most 80 characters of letters, digits, `_`, `.` and `-`, not starting with `.` or `-`; not the current name and not a model already in the list, compared the way Ollama compares names (case ignored, no tag meaning `:latest`, which is also how Ollama lists a name without a tag). A rename never overwrites an existing model, and it is refused while a running WebUI task uses the current or the new name. A model loaded in memory stays loaded under the old name until Ollama unloads it, and records elsewhere in the WebUI that mention the old name (import history, pushes to ollama.com) are not rewritten. If the copy worked but the old name was not removed, or its removal was not confirmed, both names may exist now: the panel shows the server's explanation above the list until you dismiss it, and the name you do not want can be deleted. If the copy was sent but not confirmed, the old name is untouched and the new one may or may not exist.

Every call the panel makes to Ollama has a hard overall deadline, so a slow, stopped or unreachable Ollama never hangs the WebUI. A refused connection, an unroutable address, a host name that does not resolve or whose lookup hangs, a server that accepts and never answers, and one that sends bytes slowly forever all end at the deadline at the latest, and the panel shows **Ollama not found** with the address tried, the reason and a **Retry** button. An HTTP error or an answer that is not JSON is shown separately, as an error from Ollama. The calls run on a few worker threads of their own (at most six, three per address) and the endpoints wait for them without holding a request thread. A lookup stuck in name resolution cannot be interrupted, so while one is, further calls to that address answer "not reachable" at once; when all workers are busy, a call answers at once instead of queueing. The browser waits 4 seconds past the server deadline, so the panel never stays on loading.

| Variable | Default (s) | Deadline of |
|---|---|---|
| `OLLAMA_MANAGER_LIST_TIMEOUT` | `5` | the list (`/api/tags`, `/api/ps` and `/api/version` together) |
| `OLLAMA_MANAGER_SHOW_TIMEOUT` | `8` | the details of one model |
| `OLLAMA_MANAGER_DELETE_TIMEOUT` | `30` | a delete, including the fresh list its name is checked against |
| `OLLAMA_MANAGER_RENAME_TIMEOUT` | `30` | a rename, all of it: the fresh list its name is checked against, the copy and the removal of the old name |

Values are seconds between 0.5 and 600. `docker-compose.yml` passes them to the container from `.env` (see `.env.example`), with the defaults above when they are not set. If the deadline of a delete or a rename passes after a request reached Ollama, the outcome is unknown and the panel says so; refresh the list to see.

### Pushing to ollama.com

Each model in that list has a **Push** button that publishes it from the Ollama server to the Ollama hub at ollama.com. The push itself runs inside the Ollama server (its `/api/push`); the WebUI starts it, follows it and can cancel it. One push runs at a time.

- **Name.** The form shows the source model, which is fixed, and asks for the name on ollama.com, written `namespace/model[:tag]`: the namespace is the ollama.com account name (or an organization the account may push to), and without a tag the tag is `latest`. It is filled in with the namespace used last (kept in `data/settings.json`), or else the account the Ollama server is signed in to, followed by the model's own name and tag, so `hf.co/org/repo:Q4_K_M` becomes `your-name/repo:Q4_K_M`. The form checks the name by the server's rules while you type (one `/` and no registry host, since only ollama.com is supported; segments of at most 80 characters made of letters, digits, `_`, `-` and, outside the namespace, `.`; not the `library` namespace) and shows the server's own message when it refuses one.
- **Copy first.** Ollama pushes a model under the name it has on the server. When the hub name differs from the source's, the server first copies the model to that name (`/api/copy`): a second manifest pointing at the same blobs, so it takes no disk space. Afterwards the server has both names, the source untouched and the pushed one, which is the name `ollama list` shows for it. If the hub name already holds a different model on the server, the push stops before copying; **Overwrite** then replaces that local model with a copy of the source (it cannot be recovered, and if it had no other name it is in effect deleted from the server) and pushes.
- **Account.** Pushing needs the Ollama server's key (`~/.ollama/id_ed25519`; `/root/.ollama/id_ed25519` in the official Docker image) to belong to the ollama.com account. When the form opens, the WebUI asks the Ollama server which account it is signed in to (`/api/me`, which changes nothing) and shows the answer, with a warning when the namespace is a different one; an Ollama too old for `/api/me`, or one that cannot reach ollama.com, gives "unknown", which never blocks starting. When the server is not signed in, the form and the failed push give the steps: run `ollama signin` where Ollama runs (`docker exec -it <Ollama container> ollama signin` under Docker; the container has no browser, so the command prints a `https://ollama.com/connect?...` address), open that address in a browser signed in to the account and confirm, or paste the public key (`docker exec <container> cat /root/.ollama/id_ed25519.pub`) under **Add Ollama Public Key** at https://ollama.com/settings/keys. Ollama does not need a restart. When the server is signed in to another account than the namespace, **Push anyway** is offered, for organizations.
- **Progress.** A card above the list shows Ollama's status line, the bytes uploaded out of the total (layers go one after the other, so the total uses the model size from `/api/tags` as its floor), percent, speed, time left and the log. While the page is open and the tab visible, it refreshes every second during a push and every ten seconds otherwise. The task is kept in the WebUI's memory, so reloading the page shows it again. While the push runs, its source and target are marked as in use in the list and cannot be renamed or deleted.
- **Cancel.** Ollama's API has no cancel: **Cancel push** closes the push connection, and Ollama stops uploading once no request waits for it. The manifest goes up only after every layer, so a cancelled push never appears on ollama.com. Layers already uploaded are skipped next time (Ollama checks each one on the hub first); a layer cut off midway starts over. In a narrow race inside Ollama's handler, a GGUF layer can keep uploading in the background until it is complete, still without publishing anything. This behaviour was read from Ollama's source (0.40.21) and has not been verified against ollama.com.
- **Done.** A finished push links to the model's page on ollama.com and shows the `ollama pull` command with a copy button. If the push made a copy, **Remove the copy** deletes that name from the server again: only the name (no disk space is freed, since the source uses the same data), never the source or the model on ollama.com, and only while the source is still the same model, because otherwise deleting the copy could delete the only one. After a failed or cancelled push, keeping the copy lets a retry skip the copy step.
- **Failure.** A failed push shows the reason, with line breaks kept, Ollama's own text in monospace, the sign-in link when there is one, and the matching next step: overwrite for a name taken by another model, push anyway for another account, a plain retry otherwise, or **Change the name**.

The push runs inside the Ollama server, so the WebUI's transfer speed limit does not apply to it. The description on the model's page is edited on ollama.com; the WebUI does not change it.

| Variable | Default (s) | Range | Deadline of |
|---|---|---|---|
| `OLLAMA_PUSH_IDLE_TIMEOUT` | `600` | 10–86400 | a push without any new progress (bytes or status) for this long is stopped; there is no overall deadline, since a push can take hours |
| `OLLAMA_PUSH_CHECK_TIMEOUT` | `15` | 0.5–600 | listing the models, the account check, and connecting for the push |
| `OLLAMA_PUSH_COPY_TIMEOUT` | `30` | 0.5–600 | the copy, and removing it |

`docker-compose.yml` passes them to the container from `.env` (see `.env.example`); a value that is not a positive number falls back to the default.

### Loading models into the GPU

Each model in the list also has **Load** and **Unload** buttons.

**Why.** Some GGUFs carry a large lookup table that llama.cpp keeps in the model file instead of moving it to the GPU: Qwen4's `per_layer_token_embd.weight` is about 13.4 GiB. Ollama maps the file into memory and reads the table from it while it generates, so until that part of the file is in the operating system's page cache, every new token waits for the disk. On a hard disk, prompts are then read at about 100 tokens a second and a reply can start minutes late. Reading that part of the file once, from start to end, puts it in the cache.

**Load** opens a dialog with two optional fields; the browser remembers what was entered last:

- **Context length** (`num_ctx`): blank uses Ollama's default. Use the context length your chat client asks for: when a request asks for a different length than the model was loaded with, Ollama loads the model again.
- **Keep loaded for** (`keep_alive`): blank uses Ollama's default (5 minutes unless set otherwise). Seconds (`300`), a duration (`10m`, `1h`, `1h30m`, `30s`), or `-1` to keep the model loaded. `0` is refused, since it would unload the model right away (that is what **Unload** is for).

The load then runs as a background task, with its progress under the model's row and a **Cancel load** button, in two steps:

1. **Read the lookup table**, only when the setting **Read the lookup table first when loading** is on (the default; it is in the dialog and kept in `data/settings.json`), the model files are reachable (see *Setting it up* below) and the model has such a table. The WebUI finds the model's GGUF blob through Ollama's manifest (`manifests-v2/` or `manifests/` in Ollama's models directory; when neither names the model, through the `FROM` lines of `/api/show`), parses the GGUF header itself, takes the tensors whose names end in `token_embd.weight` (`token_embd.weight` and `per_layer_token_embd.weight`), and reads their byte range in order, 8 MiB at a time. The card shows the bytes read, the speed and the time left. The read is skipped, with the reason, when the available memory (`MemAvailable`) or the container's memory limit cannot hold the table plus 2 GiB. Any failure in this step (the file missing or unreadable, a damaged header) is recorded on the card and the load goes on. Two names of the same blob never read it at the same time: the second load waits for the first, then skips the read.
2. **Load into the GPU**: `POST /api/generate` with the model name and no prompt (`stream: false`, plus `keep_alive` and `options.num_ctx` when given), which is Ollama's documented way to load a model. From a cold hard disk this can take minutes; the WebUI waits up to `OLLAMA_LOAD_TIMEOUT`.

After a load, the card shows an estimate of whether the table is in memory, and the list is refreshed, so the **Loaded** badge shows the VRAM and context length `/api/ps` reports.

**Unload** sends `POST /api/generate` with `keep_alive: 0`. It is refused while the model is being loaded and while another WebUI task uses it.

**Protections.**

- While a Heretic job (queued or running) or an evaluation on the local GPU runs, **Load** asks for confirmation first: the server answers `409` with `status: "gpu_busy"` and the tasks until the request says the user confirmed. If such a task starts while the table is being read, the load stops before Ollama is asked.
- One load per model (and Ollama address) at a time. Meanwhile the model counts as in use, so it cannot be renamed, deleted, pushed or unloaded.
- **Cancel load** stops the read at once, and Ollama is not asked to load anything. Once the request has gone to Ollama, cancelling only closes the WebUI's request: Ollama's API cannot cancel a load, so Ollama may still finish loading the model, and the card says so.

**The lookup table in the list and the details.** **Details** read the model file's header and show the table's size and an estimate of whether it is in memory: 32 single-page reads at random places of the table, with read-ahead off, each timed (at most 2 seconds in all); a read slower than 1 ms went to the disk. The estimate cannot tell the page cache from a fast SSD, which is fine since both are fast. (`mincore()` cannot be used: the kernel reports every page as resident to a process that does not own the file, which is the case for the container's user.) Headers are cached by blob digest in `data/ollama_gguf_headers.json`, since a blob never changes. The list marks a model **Large lookup table** when a header read earlier (in the details or by a load) found at least 1 GiB of such tensors; an ordinary model's `token_embd.weight` is a few hundred MiB and is not marked. The list itself never reads a model file. Nothing runs in the background: the WebUI looks again only while a load runs, when the list loads and when details open.

**Limits.**

- It only shortens the wait before a reply starts; it does not make generation any faster.
- The cached data can be evicted later (memory pressure, other large files read). The WebUI does not read the table again by itself; press **Load** again when needed.
- Ollama loads the model again when a client asks for a different context length, so the context length entered here should be the one the client uses.
- Ollama may unload other models to make room for this one.
- The page cache belongs to the host's kernel: the WebUI's read helps the Ollama container only when both containers read the same files on the same machine, which is what the mount below gives.

**Setting it up.** The WebUI needs Ollama's models directory (the one that contains `blobs/` and `manifests/`) mounted read-only, and `OLLAMA_MODELS_DIR` set to where it is inside the container. Without it, the setting is shown disabled with these steps, and **Load** only asks Ollama to load the model. Put the mount in `docker-compose.override.yml`, which Docker Compose reads together with `docker-compose.yml`, so that the tracked file keeps no machine-specific path:

```yaml
services:
  webui:
    volumes:
      - /path/to/ollama/models:/ollama-models:ro
    environment:
      OLLAMA_MODELS_DIR: /ollama-models
```

Replace `/path/to/ollama/models` with the host directory Ollama keeps its models in (with the official Ollama image, the host side of its `/root/.ollama` volume, followed by `/models`). It must be the directory of the Ollama server the page talks to, on the same machine as the WebUI: the WebUI does not check that, and reading another server's files does not help the one that loads the model. The container's user (`PUID`/`PGID`) must be able to read the files; Ollama's blobs are normally readable by everyone. Recreate the container afterwards (`docker compose up -d`).

| Variable | Default | Range | Meaning |
|---|---|---|---|
| `OLLAMA_MODELS_DIR` | empty | — | Ollama's models directory inside the container; empty, or not a directory there, means the model files are not reachable |
| `OLLAMA_LOAD_TIMEOUT` | `900` | 10–86400 s | how long a load waits for Ollama to finish loading the model |
| `OLLAMA_UNLOAD_TIMEOUT` | `30` | 0.5–600 s | an unload |

`docker-compose.yml` passes them to the container from `.env` (see `.env.example`); a timeout that is not a positive number falls back to the default.

## LoRA Management

The **LoRA Management** page downloads Safetensors or GGUF adapters directly from a Hugging Face repository. Downloads are written to a hidden `.partial` directory and only published to the local library after the adapter has passed validation.

For repositories containing multiple GGUF variants, specify a filename to avoid downloading every adapter artifact.

A valid Safetensors adapter must contain an `adapter_config.json` file and one or more `adapter_model` weight files. Sharded adapters are supported. GGUF adapters are detected by their `.gguf` extension.

When `adapter_config.json` contains `base_model_name_or_path`, the UI uses it as the suggested Ollama base model. Always verify that the selected Ollama model matches the model used to train the adapter. A mismatched base model can produce unpredictable results, and QLoRA adapters may be incompatible when quantization methods differ.

The adapter is uploaded through Ollama's blob API and a derived model is created with the `/api/create` `from` and `adapters` fields.

### Merging adapters into full models

Ollama's adapter converter only accepts a few architectures (Llama, Mistral, Gemma families); other Safetensors adapters fail on import with `unsupported architecture`. For these, the **Merge into full model** form applies the LoRA to a local base model with PEFT on CPU and writes a new complete model into `./outputs`, which can then be imported through the regular Models & Ollama flow, including GGUF conversion. The UI automatically matches each adapter's `base_model_name_or_path` against local outputs, suggests the base model, and flags adapters that require merging. The base field also accepts a typed path under `/models` for local source models, or a Hugging Face model ID (`org/repo`): the worker then downloads the base into the HF cache (resumable, using the stored token) before merging — when no matching local output exists, the adapter's recorded HF base is pre-filled. Ollama models (GGUF) cannot serve as a merge base; entering an Ollama-style tag shows an explanatory error. Merging temporarily needs roughly the base model's size in free system RAM and disk space. When the base model's weights do not fit in the available RAM, the merge instead rewrites only the stored tensors the adapter changes and copies every other weight file unchanged, which needs a few GB of RAM regardless of model size. An adapter that comes with an `expert_ablation.safetensors` (Abliteration in low-VRAM MoE mode) is always merged this way, with the ablation of the routed experts written into the weight files too; overriding `lora_alpha` scales that part by the same factor. So is any adapter of a low-VRAM MoE job listed from `outputs`, an ARA job's included.

Deleting a LoRA removes the local adapter under `/data/loras/<name>`. It does not delete Ollama models that were previously created from that adapter. LoRAs currently being downloaded or imported cannot be deleted.

### Setting a default system prompt during a merge

In **LoRA Management → Merge into full model**, select the base and turn on **Customize system prompt**. Preview reads template sources, tokenizer configuration and the Qwen4 encoder as text. A Hub preview skips model weights. Choose **Keep**, **Append**, **Replace** or **Remove**. Append separates the two texts with a blank line. Only the new output changes.

- Muse Glimmer 1.5 edits the fixed identity and keeps the date, reasoning controls, tool instructions and runtime messages.
- Qwen4 updates both the native `encoding_qwen4.py` and `tokenizer-compat/chat_template.jinja`. A leading system or developer message takes priority. The reasoning and tool instructions stay in place.
- Some other Jinja templates and defaults inside `tokenizer_config.json` support a fixed string or a fallback system message. Check the preview for your version. If a template is unrecognized or multiple defaults disagree, turn off customization and set SYSTEM during import.

Backups are enabled by default and saved as `.<filename>.bak` next to each edited file. Ollama sync saves a nonempty default in the local output's `.heretic-system.json`. Selecting that output fills the Modelfile's `SYSTEM` unless the editor already contains one. You can edit or remove the directive. A native renderer may supply its own instructions. Turning off sync skips autofill only. The edited template or encoder still contains the prompt, including when you share the model. Keep secrets out of it.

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

## Uploading to Hugging Face

The **Models & Ollama** page can upload a stored output to a Hugging Face model repository: a complete merged model or an adapter from `./outputs` as Safetensors, or the GGUF files made for an output (by an Ollama import's conversion, or kept from a repository) from `outputs/.gguf/<name>/`. Every stored model has an **Upload to HF** button, adapters listed from `outputs` have one on the **LoRA Management** page, and **New upload** next to the section's title opens the form for any of them, a GGUF folder whose output is gone included. GGUF files usually go to a repository of their own (for example `your-name/model-name` for the Safetensors and `your-name/model-name-GGUF` for the GGUF files), and you tick which ones to send.

- **What is sent.** Only what belongs in a model repository: `*.safetensors` and their index, the `*config.json` files, tokenizer files (`tokenizer.json`, `special_tokens_map.json`, `added_tokens.json`, `vocab.json`, `vocab.txt`, `merges.txt`, SentencePiece `*.model`, `*.tiktoken`), chat templates (`chat_template.json`, `*.jinja`), the Python files a config's `auto_map` names (remote code) and the files they import, `LICENSE*`, `NOTICE*` and `USE_POLICY*`, and the top-level `README.md` as the model card choice says. A GGUF upload sends only the ticked `.gguf` files.
- **What is never sent.** Hidden files and folders (`.cache/`, `.git/`, …), symbolic links, `checkpoint*`, `runs/`, `logs/`, `wandb/`, `__pycache__/`, pickles and other weight formats (`.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`, `.onnx`, `.h5`, `.msgpack`), GGUF files in a Safetensors upload, partial and temporary files, Python files no `auto_map` needs, and everything else (images, notebooks, logs, `trainer_state.json`, …). The confirmation lists what was skipped and why.
- **Private by default.** A repository that does not exist yet is created private unless you choose **Public**, and choosing it shows a plain warning that anyone will be able to download the files. The visibility of an existing repository is never changed; the confirmation says which it will be.
- **Model card.** **Automatic** sends the folder's own `README.md`, unless it is only the base model's card copied by a merge or names a local path as `base_model`: then the WebUI generates a card instead. Without a folder card, an existing repository's `README.md` is kept, and a card is generated only when the repository has none either. A generated card states facts only: front matter with `base_model`, tags and library, what the files are and how they were made, and a table of the files. You can also choose the folder's card, a generated one (with a `base_model` you type, or none) or no card.
- **Nothing is sent before you confirm.** **Review the upload** asks the server for a plan: it asks Hugging Face whose token it is, whether the repository exists, its visibility and its files, and changes nothing. The confirmation shows the repository and whether it exists, its visibility now and after the upload, every file with its size and the total, the skipped files, the remote files that will be replaced, the remote files that are not part of this upload, every warning (public files, a card copied from the base model, no license, a downloaded model that is someone else's, files over 200 GB, a private upload above the free plan's private storage, …), the full text of the model card that will be published, and whether the transfer speed limit caps the upload. Only **Confirm** starts it, and only that plan: if anything changed in between (files, sizes, card text, the repository's state), the server refuses, and the page fetches the plan again and asks once more.
- **Remote files.** Files in the repository that are not part of the upload are left alone. **Delete repo files that are not in this upload** removes them in one extra commit after every file was uploaded, never before (`.gitattributes` is always kept); the confirmation lists them.
- **Token.** Uploading needs a Hugging Face token that can write to the namespace (your account, or an organization you can write to). The saved token is used; when none is saved, or to use another one, enter it in the form: it is stored only once Hugging Face accepted it, and it is never shown again. A read-only token, a namespace the token cannot write to and a token Hugging Face rejects are refused before anything is uploaded, and the page says what to do. So are a file of 500 GB or more (Hugging Face's limit per file) and an output that a job, a LoRA merge or an Ollama import is still writing.
- **Progress, cancel and resume.** One upload runs at a time, in the background: leaving the page does not stop it, and a reload finds it again. While the page is open it shows the phase, the bytes processed and the bytes actually sent over the network, the files committed, the part (a large upload is split into several commits), the files being worked on and the log tail. The stored model is marked as being uploaded, and deleting it, importing it into Ollama or retrying a job that writes it is refused meanwhile. **Cancel upload** stops it; the files already committed stay in the repository. Starting the same upload again skips the files the repository already has unchanged and does not resend data the Hub already stores, but reads every local file again to check, which takes minutes for 100 GB or more.
- **Speed limit.** An upload started while the transfer speed limit is on goes through the limiter all the way and obeys its upload cap: a cap changed while it runs applies within about a second, and switching the limit off lifts it at once. An upload started while the limit is off is not capped, not even after the limit is switched on; cancel it and start it again to cap it. See [Transfer Speed Limit](#transfer-speed-limit).
- **Local files are never changed.** The upload works from a temporary view of symbolic links (plus the generated card, if any) under the data directory, removed afterwards; nothing in `./outputs` is modified, moved or deleted.

## Transfer Speed Limit

The **Settings** page can cap the download speed and the upload speed of the WebUI's internet transfers, so that downloading a model of a hundred gigabytes does not saturate the line. Each cap is in MB/s, where 1 MB is 1,000,000 bytes (1 MB/s = 8 Mbps; the page shows the Mbps figure next to each field), from 0.01 to 10000, decimals allowed. An empty field means no cap in that direction. The setting is stored in the data directory (`/data`) and survives restarts.

- **Limited:** downloads from the internet over HTTPS by the WebUI, its jobs, merges and evaluations (Hugging Face models, datasets, GGUF files, adapters), the Git downloads of a Heretic update, and uploads to Hugging Face started on the **Models & Ollama** page (see [Uploading to Hugging Face](#uploading-to-hugging-face)). The upload cap acts on those uploads and on whatever else is sent through the limiter: request bodies, and commands started with `HTTPS_PROXY` set to the limiter's address (see below).
- **Not limited:** commands run in a shell in the container (`docker exec … hf upload`, `huggingface-cli`) unless they are started with that `HTTPS_PROXY`, since they do not inherit the WebUI process's environment; anything run on the host; anything Ollama transfers itself (its pulls and pushes run in the Ollama server, pushes to ollama.com started from the WebUI included); uploads of GGUF blobs to the Ollama server; and any address on the local network (loopback, private and link-local addresses).

While the limit is on, the WebUI runs a small HTTPS proxy inside its own process, listening on `127.0.0.1` only, on port 18080 (`TRANSFER_LIMIT_PORT` sets another port; when the port is taken, a free one is used). It points `HTTPS_PROXY` at it, so its own downloads and every process it starts afterwards (Heretic jobs and re-exports, merges, evaluations, Hugging Face uploads, the Git commands of a Heretic update) tunnel through it, sharing one budget per direction: the caps are totals. Plain-HTTP traffic, such as the local Ollama, never passes it. No extra container privileges (such as `NET_ADMIN` for `tc`) and no host settings are needed. While the limiter runs, the page shows its address, with an example to copy: a command run inside the container with `HTTPS_PROXY` set to that address shares the same caps, for example

```bash
docker exec -e HTTPS_PROXY=http://127.0.0.1:18080 <container> hf upload …
```

When a change takes effect:

- A new cap applies within about a second, also to transfers already running through the limiter.
- Switching the limit on affects transfers started afterwards. A job, re-export, evaluation or Hugging Face upload that is already running keeps going unlimited until it ends, because its process was started without the proxy. A download the WebUI process runs itself (model and GGUF downloads on the Models & Ollama page, adapter downloads, a merge's base model) is limited from its next file on; the file already in flight finishes unlimited.
- Switching it off lifts the limit at once, also for running transfers.
- Switched on with both fields empty, transfers pass through the limiter without a cap, so a cap can be set later while they run.

While the page is open it shows, about every 2 seconds, the current download and upload throughput through the limiter and the number of internet connections open through it. Traffic that bypasses the limiter (Ollama, the local network, transfers started while the limit was off) does not show up there; after switching off, connections opened while it was on keep showing, now unlimited, until they close. The limit cannot work when one of `HTTPS_PROXY`, `https_proxy`, `HTTP_PROXY`, `http_proxy`, `ALL_PROXY` or `all_proxy` was already set when the WebUI started, since the deployment then routes through a proxy of its own that the limit would replace: the switch is disabled and the page gives the reason, naming the variable.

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
| `0012-module-io-of-flattened-tokens.patch` | Fixes `Model.get_module_io`, which the ARA modifier uses to record every module's input and output at the end of each prompt. Qwen's MoE blocks (`qwen2_moe`, `qwen3_5_moe`, `qwen3_next`, `qwen4_moe`) run the shared expert on `hidden_states.view(-1, hidden_size)`, so its `down_proj` sees `(prompt × position, component)`, and upstream's `[:, -1, :]` raised `IndexError` before the first trial. The number of positions is now read from the first layer's input, a 2-D tensor with prompts × positions rows is reshaped to `(prompt, position, component)` first (the rows are prompt-major), 3-D input and output are taken as before, and any other shape (such as an expert that only some of the tokens were routed to) stops the run with an error naming the module. Abliteration does not use this function. |
| `0013-ara-lbfgs-tolerances.patch` | Adds the ARA settings `tolerance_grad` and `tolerance_change` and passes them to `torch.optim.LBFGS`, at PyTorch's defaults (1e-7 and 1e-9), so a config without them runs as before. L-BFGS ends an optimization step once no gradient is larger than `tolerance_grad`, so with small loss weights a module whose gradient starts out that small is left unedited; 0 only stops at a gradient of exactly zero. `tolerance_change` ends a step when the loss and the weights change less than it; 0 only when nothing changes. |
| `0014-fixed-date-as-template-global.patch` | Makes chat templates that call `strftime_now` (such as `meta-models/Muse-Glimmer-1.5-30B`'s) render with Heretic's fixed date, 2026-01-01, again. Upstream passes the date function to each `apply_chat_template` call, but Transformers 5.27 hands a template everything as plain data, so the function arrives as a string and such a model fails its test generation for every dtype with `'str' object is not callable`. The function is now set once, right after the tokenizer loads, as a global of the tokenizer's compiled template, which Transformers caches, so every render in the process uses the fixed date: `Model.generate` as before, and now also the system role and chain-of-thought probes and the interactive chat. When that is not possible (a tokenizer without a Jinja chat template, such as Qwen4's, or a Transformers release without the private `_compile_jinja_template`), the function is passed to each render as upstream does. Templates that never ask for the date render exactly as before. |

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

A completed model can also be renamed from the model library. The rename changes its folder under `./outputs` and everything the WebUI keys by that name: the `outputs/.gguf/<output-name>` folder, in which the GGUF files an Ollama import made for the model (`<name>-BF16.gguf`, `<name>-<QUANT>.gguf`, their `-MTP-` variants and `<name>-mmproj-F16.gguf` or `-F32.gguf`) are renamed too, so later imports reuse them (GGUF files downloaded from a repository keep their names); the record of the job or LoRA merge that made it, LoRA merges that used it as their base and Heretic jobs that loaded it as their model; and its Hugging Face uploads (the repository suggested for it, the files a retry selects). Both folders are renamed in place, so a model of a hundred gigabytes is renamed at once and takes no extra space. The new name may contain letters, digits, `.`, `_` and `-`, at most 120 characters, and may not start with `.`. A rename is refused while a task uses the model (a Heretic job writing or loading it, a LoRA merge writing it or using it as its base, an Ollama import of it or one that may take its MTP head from it, a Hugging Face upload of it, an evaluation of it), while a task is about to create a folder of the new name, and when `outputs/<new-name>` or `outputs/.gguf/<new-name>` already exists. If a step fails, the steps done until then are undone. Evaluation history and Ollama import records keep the old name, and nothing is renamed in Ollama or on Hugging Face. A model downloaded from Hugging Face is stored as `<org>--<repo>`; once it is renamed, importing the same repository again downloads it again.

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
