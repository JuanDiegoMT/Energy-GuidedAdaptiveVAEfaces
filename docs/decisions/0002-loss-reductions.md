# 0002: Likelihood and loss reductions

Status: accepted (2026-12-17).

- Decoder outputs a mean in [0,1] (sigmoid). Observation model: p(x|z) = N(x; x_mean, σ²I), σ = `loss.obs_std` = 0.1.
- recon_nll_i = Σ_pixels [ (x − x_mean)² / (2σ²) + log σ + ½ log 2π ]  (sum over 3·64·64 = 12,288 values).
- KL_i = ½ Σ_j (μ² + e^{logvar} − 1 − logvar)  (sum over latent dims).
- Loss = mean_i (recon_nll_i + β · KL_i). Units: nats per image. NLL can be negative (it is a density).
- Effect of σ: the reconstruction weight is 1/(2σ²) = 50. Halving σ is like dividing β by 4.
  So "β" only has meaning together with σ and the reductions. We log `mse_pixel` separately for reading.
- logvar is clamped to [−30, 20] for numerical safety only; we log logvar min/max to see if it is hit.
