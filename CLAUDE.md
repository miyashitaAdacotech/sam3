# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SAM 3 (Segment Anything with Concepts) is Meta's unified foundation model for promptable segmentation in images and videos. It detects, segments, and tracks objects via text phrases, points, boxes, masks, or visual exemplars. The repo also ships SAM 3.1 (multiplex tracking) and a SAM 3 Agent for complex prompts.

## Installation & Environment

- Requires Python 3.12+, PyTorch 2.7+, CUDA 12.6+ GPU. (`pyproject.toml` lists `requires-python = ">=3.8"` but the README/training stack assumes 3.12.)
- Editable install patterns:
  - Runtime only: `pip install -e .`
  - Notebooks: `pip install -e ".[notebooks]"`
  - Training/dev: `pip install -e ".[train,dev]"`
- Optional fast inference: `flash-attn-3` (via `--no-deps` from PyTorch wheels) and `cc_torch` from `ronghanghu/cc_torch`. These gate `use_fa3` / `use_rope_real` flags in `model_builder.py`.
- Checkpoints are gated on HuggingFace (`facebook/sam3`, `facebook/sam3.1`). Authenticate with `hf auth login` before running anything that calls `download_ckpt_from_hf`. By default model builders auto-download.

## Common Commands

```bash
# Format (project standard)
ufmt format .

# Tests (configured in pyproject under [tool.pytest.ini_options])
pytest                          # all tests in ./tests
pytest tests/path/to/test_x.py  # single file
pytest -k name_substring        # by test name
pytest --cov=sam3               # with coverage

# Smoke / qualitative
python scripts/qualitative_test.py                 # SAM 3.1 default
python scripts/qualitative_test.py --version sam3  # SAM 3
python scripts/measure_speed.py --num_objects 32 --n_frames 100

# Training (Hydra-driven)
python sam3/train/train.py -c configs/odinw13/odinw_text_only_train.yaml
python sam3/train/train.py -c configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml \
    --use-cluster 0 --num-gpus 4

# Eval (same script, set trainer.mode = val in the config)
python sam3/train/train.py -c configs/roboflow_v100/roboflow_v100_eval.yaml

# Benchmark dataset evals
# See scripts/eval/{gold,silver,veval}/README.md for SA-Co protocols
```

`black` is configured (line-length 88) but `ufmt` (which wraps `ruff-api` + `usort`) is the canonical formatter — use it instead of running `black` directly.

## High-Level Architecture

SAM 3 is a **detector + tracker** that share a ViT vision encoder (848M params). The two halves can run independently for image tasks or be coupled for video.

### Build entry points (`sam3/model_builder.py`)

This file is the seam between users and the model graph. Anything that needs a working model goes through one of:

- `build_sam3_image_model(...)` — image detector + optional segmentation head + optional `SAM3InteractiveImagePredictor` (for SAM-1-style interactive refinement). Public surface used by `Sam3Processor`.
- `build_sam3_video_predictor(...)` — wraps a `Sam3VideoPredictorMultiGPU` around `Sam3VideoInferenceWithInstanceInteractivity` (SAM 3 base video).
- `build_sam3_multiplex_video_predictor(...)` — SAM 3.1 multiplex (shared-memory joint multi-object tracker). Loads `facebook/sam3.1`.
- `build_sam3_predictor(version="sam3" | "sam3.1", ...)` — high-level dispatch; **prefer this** for new video code unless a specific layer is needed.
- `build_tracker(...)` — standalone tracker (SAM 2-style transformer encoder/decoder + mask memory). Used internally by both image and video builders.

The private `_create_*` helpers compose the components (`ViT` → `Sam3DualViTDetNeck`/`Sam3TriViTDetNeck` → `SAM3VLBackbone` ⊕ `VETextEncoder` → `TransformerEncoderFusion` + `TransformerDecoder` with **presence token** → `UniversalSegmentationHead` → `DotProductScoring`). Image size is fixed at 1008, ViT patch 14, embed dim 1024, depth 32. The presence token (`presence_token=True` in the decoder) is the architectural feature that lets SAM 3 discriminate fine-grained text prompts ("player in white" vs "player in red").

### Module map (`sam3/`)

- `model/` — all neural network code.
  - `sam3_image.py`, `sam3_image_processor.py` — image detector + the `Sam3Processor` user-facing API (`set_image`, `set_text_prompt`, returns `masks/boxes/scores`).
  - `sam3_video_*.py`, `sam3_tracking_predictor.py` — base SAM 3 video pipeline.
  - `sam3_multiplex_*.py`, `multiplex_*.py`, `video_tracking_multiplex*.py` — SAM 3.1 multiplex stack. The "multiplex" idea packs N objects into shared memory channels per bucket (default 16) and tracks them jointly.
  - `vitdet.py` (ViT), `necks.py` (FPN-style necks: `Sam3DualViTDetNeck`, `Sam3TriViTDetNeck`), `vl_combiner.py` (vision↔text fusion: `SAM3VLBackbone`, `SAM3VLBackboneTri`, `TriHeadVisionOnly`).
  - `text_encoder_ve.py` + `tokenizer_ve.py` — VE text encoder; BPE vocab is shipped in `sam3/assets/bpe_simple_vocab_16e6.txt.gz`.
  - `decoder.py`, `encoder.py`, `geometry_encoders.py`, `position_encoding.py`, `memory.py`, `maskformer_segmentation.py`, `model_misc.py` — transformer building blocks. `DotProductScoring` + presence token live here.
  - `io_utils.py`, `act_ckpt_utils.py`, `multiplex_utils.py` — runtime helpers (close_session/clear_cache, activation checkpointing, multiplex controller). Recent commits cluster around tuning `close_session`'s `clear_cache_threshold`.
- `agent/` — SAM 3 Agent: an MLLM client (`client_llm.py`) that drives `client_sam3.py` via `agent_core.py` to handle complex/free-form prompts via inference loops, system prompts, and helpers (boxes, masks, RLE, ROI align, mask overlap removal, SoM visualization, zoom-in). Notebook entry: `examples/sam3_agent.ipynb`.
- `eval/` — offline evaluators. `cgf1_eval.py` is the SA-Co metric. `coco_eval*.py`, `ytvis_eval.py`, `saco_veval_*.py` cover COCO/LVIS/YT-VIS/SA-Co video. `hota_eval_toolkit/`, `teta_eval_toolkit/` are vendored MOT metric packages.
- `train/` — Hydra-based training. `train.py` is the entry point; `trainer.py` runs the loop; configs live in `configs/{odinw13,roboflow_v100,...}`. Set `trainer.mode = val` to repurpose for evaluation. `submitit.job_array` enables Roboflow 100-VL sweeps via `task_index`.
- `sam/` — vendored SAM 2 components (`transformer.py` provides `RoPEAttention` used by the tracker).
- `perflib/` — perf utilities (FA3 helpers, etc.).

### Video predictor request/response API

Both video predictors (`Sam3VideoPredictorMultiGPU`, `Sam3MultiplexVideoPredictor`) expose `handle_request(...)` / `handle_stream_request(...)` taking dicts:

- `start_session` → `{ session_id }`
- `add_prompt` → text or geometry prompt at a frame
- `propagate_in_video` → streams masks per frame
- `remove_object`, `reset_session`, `close_session`

This is the integration boundary for downstream tools (the Demo notebooks, the Agent client) — keep it stable.

### Checkpoint conventions

- `_load_checkpoint` strips `detector.` / remaps `tracker.` → `inst_interactive_predictor.model.` to bridge training-time naming and image-only inference.
- `build_sam3_multiplex_video_predictor` does an internal remap: `sam3_model.` → `detector.`, `sam2_predictor.` → `tracker.` for old (pre-OSS) checkpoints. HF checkpoints are already remapped, so the `needs_remap` branch only fires for legacy local files.
- Strict loading is off in many paths (`strict=False`); expect `Missing keys` / `Unexpected keys` lines in stdout and don't treat them as errors unless they cover head weights.

## SA-Co Datasets

Three benchmarks are released with the model: `SA-Co/Gold` (image), `SA-Co/Silver` (image, larger), `SA-Co/VEval` (video). Each `scripts/eval/{gold,silver,veval}/README.md` documents downloading and running the canonical eval. The metric is `cgF1` for image/video noun-phrase grounding; `pHOTA` for video tracking.

## Examples to Read First

- `examples/sam3_image_predictor_example.ipynb` — text + box prompts on images (canonical entry point).
- `examples/sam3_video_predictor_example.ipynb` — text prompts + interactive point refinement on videos.
- `examples/sam3_image_batched_inference.ipynb` — batched inference idioms.
- `examples/sam3_agent.ipynb` — Agent-driven complex prompts.
- `examples/sam3.1_video_predictor_example.ipynb` — multiplex tracking.
