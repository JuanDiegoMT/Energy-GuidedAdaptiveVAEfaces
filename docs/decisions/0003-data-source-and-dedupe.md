# 0003 — Real data source, label join, cross-split duplicates

Date: 2026-12-17. Status: accepted.

## Source
- Official Google Drive links refused automated download (gdown). We used Hugging Face mirrors of the
  original files. Terms: CelebA / CelebAMask-HQ non-commercial research and education only, no redistribution.
  The student accepted them on 2026-12-17.
- Images + mapping: `liusq/CelebAMask-HQ` → `CelebAMask-HQ.zip` (3,153,930,546 bytes). Holds 30,000
  `CelebA-HQ-img/{idx}.jpg` (1024²), `CelebA-HQ-to-CelebA-mapping.txt` (columns `idx orig_idx orig_file`),
  `CelebAMask-HQ-attribute-anno.txt`. Zip paths audited (no absolute or `..` paths). Masks not extracted.
- Labels: `Yuehao/celeba` → `list_attr_celeba.txt`, `identity_CelebA.txt`, `list_eval_partition.txt`
  (202,599 rows each, CRLF). sha256: attr `f0e5da28…a324d0`, identity `c6143857…a6158c0`.
- Mirrors are not the official host. Check: labels joined through the mapping agree with
  CelebAMask-HQ's own HQ attribute file on 90,000 of 90,000 values (Smiling, Eyeglasses, Young).

## Preparation
`prepare-celebahq` (parallel, 8 processes, 2 min): RGB, Lanczos 1024→64, PNG. Mapping one-to-one;
30,000 joined; all have identity → identity-disjoint split 80/10/10, seed 0.

## Cross-split duplicates
`validate-manifest` found 27 groups (54 images) with pixel-identical 64×64 images from different
CelebA files and identities. 8 groups cross splits (leak). `dedupe-manifest` drops the val/test
copy and keeps the train copy: 8 rows dropped → 29,992 rows (train 24,184, val 2,955, test 2,853).
The pre-dedupe manifest stays as `manifest_before_dedupe.csv` (local).
Final manifest sha256: `ec6d4406…56b2c3`.
