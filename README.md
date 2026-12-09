<h1 align="center"><img src="docs/assets/EverWorld_favicon.svg" width="40" height="40" alt="EverWorld logo"> Ever<i>World</i></h1>

<h2 align="center">Explore, Interact, and Revisit a Persistent World<br>in Long-Horizon Video Generation</h2>

<p align="center">
  Zongli Ye<sup>1,†</sup> &nbsp;&nbsp;
  Youyu Chen<sup>2,†</sup> &nbsp;&nbsp;
  Mingyuan Zhang<sup>3</sup> &nbsp;&nbsp;
  Dave Zhenyu Chen<sup>3</sup> &nbsp;&nbsp;
  Xiangyu Yue<sup>1,✉</sup>
</p>

<p align="center">
  <sup>1</sup>MMLab, The Chinese University of Hong Kong<br>
  <sup>2</sup>Harbin Institute of Technology &nbsp;&nbsp;
  <sup>3</sup>Huawei Noah Research Institute
</p>

<p align="center">
  <sub>† Work done at Huawei Technologies Ltd. &nbsp;&nbsp; ✉ Corresponding author.</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.08518"><img src="docs/assets/arxiv.svg" height="40" alt="arXiv Paper"></a>
  <a href="https://huggingface.co/papers/2612.08518"><img src="docs/assets/hf.svg" height="40" alt="HF Paper"></a>
  <a href="https://goya-ye.github.io/Everworld_page/"><img src="docs/assets/project.svg" height="40" alt="Project Page"></a>
  <a href="https://www.youtube.com/watch?v=uju4Imqkk9M"><img src="docs/assets/youtube.svg" height="40" alt="YouTube Video"></a>
  <a href="#citation"><img src="docs/assets/bibtex.svg" height="40" alt="BibTeX"></a>
</p>

---

## Overview

EverWorld turns a screenplay and a character image into a sequence of continuous video segments. A screenplay planner breaks the story into complete actions. A visual brain plans motion, retrieves historical views, edits state references and prepares video-generation requests. The default pipeline uses Wan for video generation, SAM3 for dynamic-object segmentation and VGGT-Omega for scene reconstruction, maintaining spatial and object-state memories across segments.

## Method

<p align="center">
  <a href="docs/assets/method.png"><img src="docs/assets/method.png" width="760" alt="EverWorld pipeline: story planning, the per-clip agentic loop, and shared spatial and dynamic memories."></a>
</p>

**EverWorld pipeline.** Story planning guides a per-clip agentic loop that retrieves historical views, plans motion, prepares references, generates video and verifies the result. Shared spatial and dynamic memories preserve scene geometry and object states across clips.

## Results

### Long-horizon generation

| Morning routine · 142 s | Forest exploration · 125 s |
| :---: | :---: |
| <a href="docs/assets/result-breakfast.png"><img src="docs/assets/result-breakfast.png" width="420" alt="Morning routine with persistent object states and the reconstructed scene."></a> | <a href="docs/assets/result-exploration.png"><img src="docs/assets/result-exploration.png" width="420" alt="Forest exploration and a return to the remembered cloth marker."></a> |

Red boxes highlight remembered object states. Numbered markers connect video moments to locations in the accumulated scene point clouds.

### Qualitative comparison

| Painting | Laundry |
| :---: | :---: |
| <a href="docs/assets/comparison-painting.png"><img src="docs/assets/comparison-painting.png" width="420" alt="Painting scenario: comparison with SVI, ViMax and ATAS."></a> | <a href="docs/assets/comparison-laundry.png"><img src="docs/assets/comparison-laundry.png" width="420" alt="Laundry scenario: comparison with SVI, ViMax and ATAS."></a> |

Painting and laundry scenarios combine object interactions, traversal and revisits. Each row shows frames in chronological order.

## Quick start

Use Linux, Python 3.12+, an NVIDIA GPU, Git, ffmpeg/ffprobe and uv. By default, EverWorld uses signed-in Codex CLI for planning, visual reasoning, verification and image editing. Sign in to Codex, then install dependencies and download SAM3 and VGGT-Omega:

```bash
codex login
bash scripts/bootstrap.sh
source .venv/bin/activate
cp src/everworld/resources/configs/default.yaml config.local.yaml
```

Alternatively, use the official OpenAI API; the example configuration defaults to GPT-6.1 Sol for reasoning and GPT Image 2 for editing. This mode does not require Codex CLI or a Codex login; run the same bootstrap script, then:

```bash
cp src/everworld/resources/configs/openai.yaml config.local.yaml
export OPENAI_API_KEY='your-openai-api-key'
```

The API configuration uses [Responses](https://developers.openai.com/api/reference/resources/responses/methods/create) for the planner, brain and independent verifier, and [Images Edit](https://developers.openai.com/api/reference/resources/images/methods/edit) for reference images. API usage is billed separately from a Codex subscription. The run and review commands below are the same for either configuration.

If SAM3 requires Hugging Face access, obtain access to its model repository and run `hf auth login` before retrying the download.

Configure your enabled Wan workspace and API key:

```bash
export DASHSCOPE_API_KEY='your-key'
export DASHSCOPE_API_BASE='https://YOUR-WORKSPACE.cn-beijing.maas.aliyuncs.com/api/v1'
everworld --config config.local.yaml doctor
```

Customize reasoning, verification and image-editing models in `config.local.yaml` using the `brain.model`, `verifier.model` and `image_editor.model` settings, with models compatible with the selected backend. The planner uses the brain model. Wan generation settings and SAM3/VGGT-Omega checkpoint paths are also configurable.

The default video settings are 480P with audio disabled:

```yaml
wan:
  resolution: 480P
  audio: false
```

Set `wan.audio: true` for sound generation and audio-preserving continuation. Optional `voices.yaml` beside the screenplay can define a `voices` list with `character` and `source` entries for named speakers, using short speech samples in MP4, MOV, WAV or MP3 format. Characters without samples use Wan-generated voices.

## Prepare a story

Put one UTF-8 screenplay `.txt` and one character image in a directory. A single image can show multiple characters or front/back views. Write the whole story in your preferred language; the planner divides it into segments.

```text
my_story/
  screenplay.txt
  character.png
```

See [demos](demos) for examples.

## Run automatically

```bash
everworld --config config.local.yaml run --input /path/to/my_story --mode normal
```

EverWorld plans, generates and reviews each segment, then continues the story. The independent verifier checks core actions, persistent object states and clear continuity or physics errors. Failed review can trigger up to two revisions. If that budget is exhausted, the failed verdict stays visible and the workflow continues with the generated result.

## Review each step

```bash
everworld --config config.local.yaml run --input /path/to/my_story --mode debug
```

Debug mode stops first for **plan approval**, then for **video review**. The command prints the next step and returns to the terminal.

Approve the plan:

```bash
everworld --config config.local.yaml approve-plan my_story
```

Or change its action and duration:

```bash
everworld --config config.local.yaml approve-plan my_story --instruction "Walk into the kitchen and sit down." --duration 15
```

After watching the generated video, accept it or request a revision:

```bash
everworld --config config.local.yaml review my_story --accept
# Or:
everworld --config config.local.yaml review my_story --feedback "The doorway changes shape at 6 seconds. Keep its original shape."
```

Acceptance updates the observed world and presents the next plan. A revision returns to video review.

## Find results and resume

Results are saved under `run/my_story/`:

- `cuts/cut_XXXX/generated.mp4` — original segment.
- `cuts/cut_XXXX/stitched.mp4` — full-quality cumulative video, from the second segment onward.
- `cuts/cut_XXXX/references/` — selected reference materials.

Segment durations describe new story content. Later original segments include a continuation prefix (normally 1 second). Assembly selects the most similar frame around that prefix (normally 0.8–1.2 seconds) using SSIM, then directly joins from the following frame with synchronized audio trimming. Retained frames are unchanged, with no optical-flow blending. The selected trim can slightly change the final duration.

Review `generated.mp4` for each segment and `stitched.mp4` for the cumulative video. Keep the case's assets and internal records to resume safely.

Use `--case NAME` on `run` to name a case. To store outputs elsewhere, add the same `--workdir /path/to/work` before the command on every invocation; this also sets the base for relative model paths.

```bash
everworld --config config.local.yaml status my_story
everworld --config config.local.yaml continue my_story
```

After resolving an API or account error, use `continue` or rerun the original command. Existing task IDs are reused, and debug approval gates remain in place.

## Citation

```bibtex
@misc{ye2026everworldexploreinteractrevisit,
  title={EverWorld: Explore, Interact, and Revisit a Persistent World in Long-Horizon Video Generation},
  author={Zongli Ye and Youyu Chen and Mingyuan Zhang and Dave Zhenyu Chen and Xiangyu Yue},
  year={2026},
  eprint={2612.08518},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.08518},
}
```
