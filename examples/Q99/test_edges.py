import torch
from solution import AudioVisualFusion


def test_delay_changes_both_attention_directions():
    model = AudioVisualFusion(1, 1, 1, 1, "add")
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.audio_proj.weight.fill_(1.)
        model.video_proj.weight.fill_(1.)
        for layer in (model.audio_to_video_attn, model.video_to_audio_attn):
            layer.in_proj_weight[2].fill_(1.)
            layer.out_proj.weight.fill_(1.)
    a = torch.tensor([[[2.], [6.], [10.]]])
    v = torch.tensor([[[4.], [8.]]])
    for end, expected in [(40, [8., 10., 16.]), (41, [8., 8., 18.])]:
        y = model(a, v, audio_times=[[0, 20, 40]], video_times=[[0, end]], radius=20)
        torch.testing.assert_close(y.flatten(), torch.tensor(expected))
