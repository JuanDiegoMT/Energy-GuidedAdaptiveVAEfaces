"""Adversarial decoder fine-tune (VQGAN / LDM autoencoder recipe): PatchGAN discriminator, hinge loss,
adaptive weight. Synthetic data and a tiny random feature net: no download, CPU only."""
import torch

from test_stage9_perceptual import _small_cvae, _tiny_features


def test_patch_discriminator_gives_a_map_of_patch_scores():
    from facevae.adversarial import PatchDiscriminator
    d = PatchDiscriminator(width=8)
    x = torch.rand(2, 3, 64, 64, requires_grad=True)
    s = d(x)
    assert s.dim() == 4 and s.shape[:2] == (2, 1) and s.shape[2] > 1 and s.shape[3] > 1  # one score per patch
    s.mean().backward()
    assert x.grad.abs().sum() > 0


def test_hinge_losses():
    from facevae.adversarial import hinge_d_loss
    real, fake = torch.tensor([2.0, 0.5]), torch.tensor([-2.0, 0.5])
    # relu(1 - real) = [0, 0.5], relu(1 + fake) = [0, 1.5]
    torch.testing.assert_close(hinge_d_loss(real, fake), torch.tensor(0.5 * (0.25 + 0.75)))  # VQGAN: 0.5 * sum


def test_adaptive_weight_balances_gradient_norms():
    from facevae.adversarial import adaptive_weight
    w = torch.nn.Parameter(torch.ones(3))
    rec, adv = (2 * w).sum(), (0.5 * w).sum()  # gradient norms 2*sqrt(3) and 0.5*sqrt(3)
    torch.testing.assert_close(adaptive_weight(rec, adv, w), torch.tensor(4.0), rtol=1e-3, atol=0)
    assert adaptive_weight(rec, adv, w, max_weight=1.0).item() == 1.0


def test_adversarial_finetune_changes_decoder_only(tmp_path):
    import json
    from facevae.cli import _load_model
    from facevae.training.decoder_finetune import FinetuneConfig, finetune_decoder
    ck = _small_cvae(tmp_path)
    run = finetune_decoder(FinetuneConfig(cvae_checkpoint=str(ck), output_dir=str(tmp_path / "r"), max_steps=4,
                                          batch_size=4, perceptual_weight=1.0, adversarial_weight=0.5,
                                          adversarial_start=2, log_every=1), features=_tiny_features())
    (old, _), (new, _) = _load_model(ck), _load_model(run / "checkpoint.pt")
    for k, v in old.encoder.state_dict().items():
        torch.testing.assert_close(v, new.encoder.state_dict()[k], rtol=0, atol=0)
    logs = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["d_loss"] for r in logs[:2]] == [0.0, 0.0]  # discriminator off before adversarial_start
    assert all(r["d_loss"] > 0 for r in logs[2:]) and all("adv_lambda" in r for r in logs)
    assert (run / "discriminator.pt").is_file()
