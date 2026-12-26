"""Raw (non-EMA) weights of the multi-scale / detail EBM. Evaluation loads the EMA weights by default; the EMA
(decay 0.999) still holds about e^-2 = 13.5 % of the random initial net after 2,000 steps, which biases a
2,000-vs-10,000-step comparison. `--no-ema` must reach the detail EBM of the two-level model."""
import torch


def _energy_flow(tmp_path):
    from test_stage15_ncp import _pipeline
    return _pipeline(tmp_path)  # base CVAE, spatial CVAE, base EBM, detail EBM (synthetic)


def test_load_multiscale_raw_weights(tmp_path):
    from facevae.training.multiscale_ebm import load_multiscale
    _, _, _, fp = _energy_flow(tmp_path)
    ck = torch.load(fp, map_location="cpu", weights_only=True)
    ema_net, _ = load_multiscale(fp)
    raw_net, _ = load_multiscale(fp, ema=False)
    for k, v in raw_net.state_dict().items():
        torch.testing.assert_close(v, ck["velocity_raw"][k])
    for k, v in ema_net.state_dict().items():
        torch.testing.assert_close(v, ck["velocity"][k])
    assert any((ck["velocity"][k] - ck["velocity_raw"][k]).abs().max() > 0 for k in ck["velocity"])


def test_cascade_prior_fine_ema_switch(tmp_path):
    from facevae.evaluation.protocol import cascade_prior
    base, _, bp, fp = _energy_flow(tmp_path)
    z, y = torch.randn(3, 512), torch.zeros(3, 2)
    ema = cascade_prior(fp, base, bp, steps=2, guidance=1.0, seed=0)
    raw = cascade_prior(fp, base, bp, steps=2, guidance=1.0, seed=0, fine_ema=False)
    assert raw.info["fine_ema"] is False and ema.info.get("fine_ema", True) is True
    assert (raw(z, y) - ema(z, y)).abs().max() > 0
