# 0001: Data join, manifest and splits

Status: accepted (2026-12-17).

- One CSV manifest per dataset: `sample_id, image_path, split, original_id, identity, attr:<Name>...`.
  Labels are 1/0; missing is empty, never 0. CelebA −1/+1 is converted (−1→0, +1→1).
- Join CelebA-HQ to CelebA only through an authoritative mapping (`idx → orig_file`). The parser
  rejects duplicate `idx` and duplicate `orig_file` (one-to-one). Unmatched rows are reported, not dropped silently.
- Split: identity-disjoint 80/10/10 (seeded shuffle of sorted identities) when every row has an identity.
  Otherwise image-disjoint, and the report states possible identity leakage.
- Images are cached as 64×64 RGB PNG. Source images that are not 64×64 are resized with Lanczos.
- The manifest is hashed (SHA-256). Runs and checkpoints store the hash; resume refuses a mismatch.
- TensorFlow is not used. Rationale: broken install, GPU-memory risk, and the files are readable directly.
