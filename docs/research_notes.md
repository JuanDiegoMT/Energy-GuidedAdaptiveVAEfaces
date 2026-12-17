# Research notes: data sources and assumptions

Checked 2026-12-17 (UTC). Recheck before download.

## CelebA-HQ in TensorFlow Datasets
Source: https://www.tensorflow.org/datasets/catalog/celeb_a_hq
- Version 2.0.0. Configs 1, 2, …, 1024; the default is 1024. We need `celeb_a_hq/64` explicitly.
- `celeb_a_hq/64` features: `image` uint8 (64, 64, 3) and `image/filename` (text). **No attribute labels.**
- One split, `train`, 30,000 examples. Prepared size listed: 310.94 MiB. Download size: unknown.
- Manual download required: `data2x2.tar … data1024x1024.tar` in the TFDS manual folder, made with the
  progressive_growing_of_gans `dataset_tool.py create_celebahq` (needs original CelebA in-the-wild images
  plus the CelebA-HQ delta files). This path needs much more disk than we have now.
- TensorFlow on this PC is broken (`No module named tensorflow.python`). We do not need it: the
  `prepare-celebahq` command reads image files directly.

## Label join (needed for Stages 3+)
- `dataset_tool.py` reads `image_list.txt` with fields `idx, orig_idx, orig_file, proc_md5, final_md5`.
  `idx` = CelebA-HQ index 0–29,999. `orig_file` = CelebA source JPEG name (e.g. `000001.jpg`).
  `orig_idx` = 0-based row in CelebA landmark file. Direction: HQ idx → CelebA file.
- CelebA labels: `list_attr_celeba.txt` (40 attributes, −1/+1) and `identity_CelebA.txt` from the
  official CelebA page https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html. Original catalog: https://www.tensorflow.org/datasets/catalog/celeb_a
- CelebAMask-HQ (https://github.com/switchablenorms/CelebAMask-HQ) distributes the 30k HQ images.
  Its README does not name a mapping file; the archive is reported to hold
  `CelebA-HQ-to-CelebA-mapping.txt` (idx, orig_idx, orig_file). **Not verified yet**: we verify the
  columns and one-to-one property with `parse_hq_mapping` when the file exists.
- Terms: CelebA and CelebAMask-HQ allow non-commercial research and education only, no redistribution.
  The person must accept these terms. Documentation licenses do not grant image rights.

## Modelling assumptions
- Observation model: fixed-variance Gaussian, σ = 0.1 on pixels in [0,1] (decision 0002).
- `Young` is a CelebA annotation, not an age.
- CelebA attributes are correlated and incomplete factors; label probes are proxies.
- Background: latent EBM prior https://arxiv.org/abs/2006.08205 ; disentanglement limits https://arxiv.org/abs/1811.12359 .
