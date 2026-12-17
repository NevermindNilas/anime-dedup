# anime-dedup

Learned duplicate-frame detector for anime: given frame A and frame B, decide whether B is a repeat of A
(same picture, only compression noise differs) or a new frame. One fixed decision, no sensitivity setting.

Status: work in progress (dataset build + first training runs).

## Layout
- `dedup/` library: decoding and working-resolution preprocessing (`video.py`), multi-encode consensus statistics
  (`consensus.py`), label policy (`labels.py`), model (`model.py`), baselines (`baselines.py`), data and evaluation.
- `scripts/` dataset pipeline: candidate search, format probing, fetch + segment cut, labelling, re-encodes, shards.
- `data/meta/` video lists, split and fetch plan (ids only; no frames are stored in this repository).

## Labels
Each source video is downloaded in several independent encodes (H.264 / VP9 / AV1 at 1080p and 720p).
For a frame pair the signed differences of the encodes share the true change but not the compression noise,
so the mean product over encode pairs estimates the true change energy with the noise cancelled.
