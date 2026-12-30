"""Private evaluation for E103"""
import pytest
import torch
from solution import MultiModalityAdapterModel, create_modality_adapter_model


class TestModalityAdaptersPrivate:
    def test_gradient_flow_to_adapters(self):
        """Verify gradients flow to adapters when backbone is frozen."""
        input_dims = {'image': 256, 'text': 256}
        model = create_modality_adapter_model(input_dims, hidden_dim=256, adapter_rank=4)

        model.freeze_backbone_layers()

        inputs = {
            'image': torch.randn(1, 5, 256),
            'text': torch.randn(1, 5, 256)
        }

        output = model(inputs)
        loss = output.sum()
        loss.backward()

        # Adapters should have gradients
        adapter_params = model.get_adapter_parameters()
        assert all(p.grad is not None for p in adapter_params)

        # Backbone should not have gradients
        for layer in model.adapter_layers:
            for param in layer.backbone.parameters():
                assert param.grad is None or torch.all(param.grad == 0)

    def test_different_modalities_different_outputs(self):
        """Verify different modalities produce different adaptations."""
        input_dims = {'image': 256, 'text': 256}
        model = create_modality_adapter_model(input_dims, hidden_dim=256, adapter_rank=8)
        model.eval()

        x = torch.randn(1, 5, 256)

        with torch.no_grad():
            img_encoded = model.encode_modality(x, 'image')
            txt_encoded = model.encode_modality(x, 'text')

        # Same input, different modalities should give different outputs
        assert not torch.allclose(img_encoded, txt_encoded, atol=1e-3)

    def test_fusion_modes(self):
        """Test all fusion modes work correctly."""
        input_dims = {'img': 256, 'txt': 256}

        for fusion_mode in ['concat', 'average', 'attention', 'weighted']:
            model = MultiModalityAdapterModel(
                input_dims=input_dims,
                hidden_dim=256,
                fusion_mode=fusion_mode
            )

            inputs = {
                'img': torch.randn(2, 10, 256),
                'txt': torch.randn(2, 8, 256)
            }

            output = model(inputs)
            assert output.shape[0] == 2
            assert not torch.isnan(output).any()

    def test_adapter_rank_efficiency(self):
        """Verify lower rank uses fewer parameters."""
        input_dims = {'image': 512}

        model_rank4 = create_modality_adapter_model(input_dims, hidden_dim=512, adapter_rank=4)
        model_rank16 = create_modality_adapter_model(input_dims, hidden_dim=512, adapter_rank=16)

        params_rank4 = sum(p.numel() for p in model_rank4.get_adapter_parameters())
        params_rank16 = sum(p.numel() for p in model_rank16.get_adapter_parameters())

        assert params_rank4 < params_rank16


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
