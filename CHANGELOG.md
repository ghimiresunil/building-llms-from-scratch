# Changelog

## 0.5.0 (2026-12)

Correctness fixes across pretraining, SFT, distillation, PPO and the GSM8K checker,
base-model benchmarks, CI on GitHub Actions and a uv-based Docker image. Several fixes change
training results, so runs are not bit-for-bit comparable with 0.4.0.

### Compatibility notes

- **MoE with `moe_top_k = 1`** now weighs the chosen expert by its router probability instead of
  exactly 1, as the Switch Transformer does, so the router learns from the language-modeling
  loss. A checkpoint trained with one expert per token gives different outputs; two or more
  experts per token are unchanged.
- **The dev loss of MoE models** no longer includes the balancing term (it is added in training
  only), so it reads about `moe_aux_loss_coef` lower than before and compares with dense models.
- **SFT and distillation with `grad_accum` above 1** train on the true full-batch gradient, so
  their loss curves differ from 0.4.0's.
- **GSM8K scores** can move slightly, because the answer checker now reads `.5`, `10-15` and
  `5 + 3 = 8` correctly. This also changes the GRPO and PPO rewards.
- **The data order**: the pretraining loader shuffles with its own seed, so a seeded run sees its
  windows in a different order than on 0.4.0, and the DDP ranks of `pretrain_base.py` (and of
  `train_distill.py --data_format pretrain`) now split each batch instead of drawing
  independently. The final checkpoint of `pretrain_base.py` records the last completed step
  (`train_steps - 1`).

### Added

- **Base-model benchmarks**: `scripts/eval_base.py` and `src/benchmarks/` score ARC-Easy,
  ARC-Challenge and LAMBADA on any checkpoint with lm-evaluation-harness's prompts, rules and
  metrics, so the numbers compare with published ones (GPT-2 124M reproduces the harness
  exactly). The datasets are pinned to a revision and come from the `train` extra.
  `uv run --with transformers python scripts/eval_base.py --hf_model openai-community/gpt2`
  scores a Hugging Face model as a reference.
- **GitHub Actions**: `ci.yml` checks that `uv.lock` is current, runs ruff (lint and format),
  mypy, the tests on Linux (Python 3.10 and 3.13), Windows and macOS with CPU-only torch, and a
  strict docs build; `docs.yml` publishes the site to GitHub Pages. Issue and pull-request
  templates, and Dependabot for `uv.lock` and the workflow actions.
- **Docker**: a `Dockerfile` that installs exactly what `uv.lock` pins (`uv sync --frozen`), with
  a cached dependency layer and a `TORCH_INDEX` build argument for older CUDA drivers or a
  CPU-only image.
- `get_batch_iterator` takes `seed`, `skip_batches`, `rank` and `world_size`.
- Tests: resumed data order, SFT and distillation token weighting, the PPO entropy bonus,
  answer parsing, the data download and tokenization tools, the MoE router gradient, the
  benchmarks, and `eval_base.py` end to end on both architectures without network access.

### Fixed

- A resumed run trained on the batches of steps 0, 1, 2... again instead of continuing the data
  order, in both `train_transformer.py` and `pretrain_base.py`. The data seed is now saved in
  the checkpoint and the resumed run skips what it already trained on.
- The DDP ranks of `pretrain_base.py` and `train_distill.py` (pretraining text) shuffled
  independently, so they trained on overlapping windows.
- `pretrain_base.py` saved `step = train_steps` in its final checkpoint, so extending a finished
  run skipped a step, and resuming one with nothing left to train crashed.
- With one expert per token, the MoE router got no gradient from the language-modeling loss.
- MoE dev loss and perplexity included the balancing term.
- SFT's and distillation's gradient accumulation averaged micro-batch means, so a token in a
  micro-batch with few trained tokens weighed far more than one in a full micro-batch.
- The GSM8K checker read `<answer>.5</answer>` as 5, the hyphen in `10-15` or `COVID-19` as a
  minus sign, and an `<answer>` holding `5 + 3 = 8` as 5.
- PPO's `ent_coef` did nothing; it now adds the entropy bonus.
- `prepare_pretrain_data.py --max_tokens` was ignored below 8M tokens.
- `data_download.py` kept an HTTP error page or an interrupted download, which every later run
  skipped as already downloaded.

### Changed

- Every docstring is one line, as CONTRIBUTING.md asks (39 were longer, 13 of them from 0.4.0),
  and `tests/test_one_line_docstrings.py` keeps it that way.

### Removed

- The stray `llms/` folder, an outdated copy of the whole project, and the committed
  `building_llms_from_scratch.egg-info/` and `__pycache__/` build artifacts.

## 0.4.0 (2026-10)

Five techniques from how current models are actually built, each with code, a script, a
docs page and tests, plus safer checkpoint loading.

### Added

- **Knowledge distillation.** `src/post_training/distill.py` (forward KL, reverse KL and the
  generalized JSD of GKD, with temperature), `scripts/train_distill.py` and a new `distill`
  stage (`configs/distill.toml`). The teacher is rebuilt from its own checkpoint, so it can be
  any size; `data_format` picks packed SFT rows or raw pretraining text.
- **Test-time compute and rejection sampling.** `src/post_training/test_time.py` (unbiased
  pass@k, majority voting, best-of-N) and `scripts/rejection_sampling.py`, which reports
  pass@1 / pass@N / maj@N on GSM8K and writes verified answers as packed SFT data
  (`--keep correct`, rejection-sampling fine-tuning) or every answer (`--keep all`,
  sequence-level distillation).
- **RoPE context extension.** `rope_scaling = "linear" | "ntk" | "yarn"` with `rope_factor` and
  `rope_original_context` in `configs/base.toml` and `ModernConfig`; stored in checkpoints.
  `scripts/eval_long_context.py` compares the methods at several lengths, and
  `pretrain_base.py --init_from` starts a run from existing weights at step 0 with a fresh
  optimizer, for the fine-tune at the longer length.
- **Paged KV cache and continuous batching.** `src/inference/paged.py`: a block allocator, a
  paged cache and an engine that admits, decodes and retires requests every step, preempting
  (and later recomputing) the newest request when blocks run out. Supports GQA/MQA/MHA,
  sliding windows, MoE and scaled RoPE. `scripts/benchmark_paged.py` compares it with
  one-at-a-time generation and reports the KV memory saved.
- **Data curation.** `src/curation/` (Gopher/C4-style quality filters, exact deduplication,
  MinHash with LSH banding for near-duplicates) and `scripts/curate_data.py`, which reads and
  writes `.jsonl(.zst)` so its output feeds `data_preprocess.py` unchanged.
- Docs pages for each: data curation, distillation, test-time compute, context extension and
  paged serving.
- Tests for all of it, including `tests/test_scripts_v04_e2e.py`, which runs every new script
  end to end and needs no network access.

### Changed

- **Checkpoints load with `torch.load(weights_only=True)`.** A file that needs full unpickling
  is refused with an explanation; set `BLFS_TRUST_CHECKPOINTS=1` (or pass `trusted=True`) to
  load one you made yourself. Checkpoints now store `pytorch_version` as a plain string; older
  files, which stored `torch.__version__` itself, are still accepted.
- **Ruff now checks `src/models/`.** The exclude entry `"models"` (meant for the checkpoint
  folder) also matched `src/models/`, so the classic and modern model code was never linted or
  formatted. The excludes are now anchored to the repo root (`"./models"`), and `src/models/`
  and `tests/`, which had missed the 0.3.0 reformat, are formatted. Markdown is excluded, so
  code samples in the docs keep their hand alignment.
- `src.curation`, `src.post_training.distill` and `src.post_training.test_time` are checked by
  mypy with `disallow_untyped_defs`, and the new modules are shape-checked in the tests.

## 0.3.0 (2026-10)

The project has a new home, [ghimiresunil/building-llms-from-scratch](https://github.com/ghimiresunil/building-llms-from-scratch),
and two big quality-of-life changes: settings are now handled by Dynaconf, and the whole
setup runs on uv.

### Changed

- **Settings moved from JSON to Dynaconf TOML.** Each stage has one file,
  `configs/<stage>.toml`, with a `[default]` table listing every setting and sub-tables such as
  `[default.smoke]` for variations. The old `configs/smoke/` folder is gone: use `--env smoke`
  (or `BLFS_ENV=smoke`) instead of `--config configs/smoke/<stage>.json`.
- **The `config/` package is now one module, `config/settings.py`.** `config.py`, `loader.py`,
  `paths.py`, `post_training_config.py` and `presets.py` are gone, and with them the per-stage
  dataclasses: defaults live only in TOML, choices and ranges are Dynaconf validators, and stages
  are loaded with `load_stage("sft", env="smoke")`. A `--config` file is now layered on top of
  the shipped stage file, so it only needs the keys it changes.
- **New ways to override a value**, all checked by the same typed loader:
  `configs/*.local.toml` files for personal tweaks (git-ignored), `BLFS_<FIELD>` environment
  variables, and a `.env` file (see `.env.example`). The command line still wins.
- **The classic pretraining config** and its presets now come from `configs/presets.toml`, as
  `[default]` and `[default.NAME]` tables. Import `default_config`, `PRESETS` and
  `apply_preset` from `config.settings`, and add your own preset as a `[default.mine]` table in
  `configs/presets.local.toml`.
- `--print-config` prints TOML you can paste straight back into a settings file.
- **The Streamlit control panel (`ui/`) was removed**, along with the `ui` extra. Every stage
  runs from its script.
- **uv is the way to set up the project.** `uv sync` builds the environment from the new
  `uv.lock`; `requirements.txt` and `requirements-post.txt` were removed. CI checks that the
  lockfile is up to date.
- The package is now called `building-llms-from-scratch`, and the default W&B project name
  changed to match.
- Every docstring is now a single line.
- **A shared logger.** `src/decorators` provides a thread-safe `AppLogger` singleton and an
  `@log_execution` decorator (entry, duration, failures, and at DEBUG the shortened arguments and
  return value). It is configured by the new `configs/logging.toml` (`BLFS_LOG_LEVEL=DEBUG` for one
  run), and every training script's `main()` uses it.
- **New pre-commit setup.** File hygiene checks, the uv lockfile check, Ruff lint and format at 88
  characters (the whole codebase was reformatted to match), Conventional Commit messages with a
  required scope, and no direct commits to `main`. See CONTRIBUTING.md.
- **New diagrams and plots, drawn from code.** Every figure is an SVG generated by
  `docs/diagrams/build_diagrams.py` and `build_plots.py` with a shared style (`svgkit.py`), and the
  numbers in them (token ids, merges, model sizes, cache sizes, schedules) are computed from the repo.
  The `images/` folder, the Mermaid sources, the embedded "Mermaid source" blocks, `make_plots.py` and
  `scripts/render_diagrams.sh` were removed, along with the two loss-curve plots from earlier training
  runs.
- The README was written from scratch: a new structure, a troubleshooting section, and model sizes
  measured with `scripts/model_report.py`.

### Migrating

| Before | Now |
|---|---|
| `pip install -e ".[train]"` | `uv sync --extra train` |
| `--config configs/smoke/sft.json` | `--env smoke` |
| editing `configs/sft.json` | editing `configs/sft.toml`, or better, `configs/sft.local.toml` |
| `"amp_dtype": null` | `amp_dtype = "none"` |
| editing `config/config.py` | editing `configs/presets.toml` (or `presets.local.toml`) |
| `from config.post_training_config import SFTConfig` | `from config.settings import load_stage` |
| `[smoke]` | `[default.smoke]` |

## 0.2.0 (2026-10)

A big update: the repo now also runs on a laptop CPU, has a modern version of the model next to
the original one, adds the training and inference techniques that became standard since 2023,
and checks itself with typed configs, shape-checked tests and CI.

### Added

- **Laptop track** (no GPU needed): `scripts/prepare_tiny_data.py` downloads TinyStories (or
  Tiny Shakespeare, or your own text) and trains a BPE tokenizer on it; `--preset tiny`,
  `student` and `small` train in minutes to hours on a CPU. A guide in `docs/student/`.
  Asked for in #38 by @RihanMujawar.
- **Modern decoder** in `src/models/modern/`: RMSNorm, rotary embeddings, SwiGLU,
  grouped-query and multi-query attention, DeepSeek's multi-head latent attention, QK-norm,
  gated attention, sliding-window attention, a KV cache, tied embeddings, depth-scaled
  initialization and Mixture of Experts with a balancing loss and shared experts. Every script
  takes `--arch modern` (or `"arch": "modern"` in the JSON configs).
- **Optimizers and schedules**: Muon (Newton-Schulz orthogonalization, AdamW-matched step
  size), and warmup-stable-decay and linear-to-zero schedules next to cosine.
- **Post-training**: IPO, SimPO and conservative DPO (`--loss_type`, `--label_smoothing`);
  Dr. GRPO, DAPO (clip-higher, dynamic sampling, token-level loss) and GSPO options for GRPO;
  LoRA for SFT (`--lora_rank`), merged back into the weights when saved.
- **Inference**: top-p and min-p sampling for both models, speculative decoding
  (`generate_text.py --draft_model`) and int8 weight-only quantization (`--int8`).
- **Tokenizer**: a byte-level BPE tokenizer written from scratch (`src/tokenizer/bpe.py`),
  the same algorithm as GPT-2 and GPT-4, with a test against the textbook algorithm.
- **Hardware**: `--device auto` picks CUDA, Apple MPS or the CPU; `--threads` for CPUs; an
  experimental, untested TPU path through PyTorch/XLA (`--device xla`), for #8.
- **Tools**: `scripts/benchmark.py` measures training speed per preset on your machine, and
  `scripts/model_report.py` estimates parameters, FLOPs, memory and training time.
  `train_transformer.py --set KEY=VALUE` overrides any config value, the modern model's options
  included.
- **Type safety**: typed and validated configs with clear errors (unknown keys, wrong types,
  impossible shapes), jaxtyping shape annotations checked at runtime in the tests, mypy (strict
  for the new modules), and `py.typed` markers.
- **Tests and CI**: about 170 pytest tests, including one that runs every training script end to
  end on generated data with both architectures; GitHub Actions for lint, types, tests on
  Linux, Windows and macOS, and a strict docs build; pre-commit hooks; a contributing guide and
  issue templates.
- **Docs**: a Modern LLM section (ten pages), pages on BPE, scaling, hardware and type safety,
  ten new diagrams, and plots computed from the repo's own code (`docs/diagrams/make_plots.py`).

### Changed

- Data, checkpoints and logs default to `data/`, `models/` and `logs/` inside the repo instead
  of machine-specific paths, and every script runs from the repo without `PYTHONPATH=.`.
- `scripts/generate_text.py` reads the model size, architecture, tokenizer and training window
  from the checkpoint, so only `--model_path` is needed.
- `scripts/train_transformer.py` takes `--preset`, `--arch`, `--device`, `--steps` and more, and
  the presets train on windows as long as the model's context.
- The classic model no longer stores its causal masks in checkpoints (about 1.6 GiB in the
  400M-parameter configuration); older checkpoints still load.
- `scripts/chat.py` picks its device automatically instead of assuming CUDA.
- PPO and GRPO rollouts, evaluation and chat decode with the KV cache when the model is the
  modern one (more than 5x faster rollouts in a CPU test).
- Requires Python 3.10 or newer.

### Fixed

- Checkpoints saved from a `torch.compile` or DDP model carried `_orig_mod.` and `module.`
  prefixes, so the next stage silently started from random weights. Fixed for new and old
  checkpoints, and a missing parameter is now an error (#36; thanks @LLiuJJ for the report and
  the first fix in #37).
- Preference pairs with long prompts could lose both answers to truncation, which made the two
  sequences identical (#41 by @Iams4kura, with a follow-up that keeps a shared prompt budget
  and never raises).
- SFT ignored the `grad_accum` setting.
- `forward_embedding` crashed with more than one block.
- The Streamlit control panel's job status and stop button did not work on Windows and macOS.
- The shell helpers referred to the original author's virtual environment and disk.
- `requirements.txt` was missing dependencies used by the new code.
- With `--filter_groups`, skipped groups shrank GRPO's per-answer loss averages (the paper's
  average, Dr. GRPO and GSPO), like a random learning-rate cut.
- Mixture-of-Experts models crashed multi-GPU training when an expert got no tokens in a step.
- SFT left out the Mixture-of-Experts balancing loss.

Earlier changes are in the git history.
