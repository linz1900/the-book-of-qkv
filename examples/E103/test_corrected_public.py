"""Public tests for E103"""
import pytest
import torch
from solution import (
    LoRAAdapter,
    ModalitySpecificAdapterLayer,
    MultiModalityAdapterModel,
    create_modality_adapter_model
)


class TestModalityAdapters:
    def test_lora_adapter(self):
        """Test basic LoRA adapter."""
        adapter = LoRAAdapter(input_dim=512, output_dim=512, rank=8)
        x = torch.randn(2, 10, 512)
        delta = adapter(x)
        assert delta.shape == (2, 10, 512)

    def test_single_adapter_layer(self):
        """Test single layer with modality adapters."""
        layer = ModalitySpecificAdapterLayer(
            hidden_dim=256,
            modalities=['image', 'text'],
            adapter_rank=8
        )

        x = torch.randn(2, 10, 256)
        output_img = layer(x, 'image')
        output_txt = layer(x, 'text')

        assert output_img.shape == (2, 10, 256)
        assert output_txt.shape == (2, 10, 256)
        # Both branches start with a zero B factor. Only train the image branch.
        assert torch.equal(output_img, output_txt)
        assert torch.equal(output_img, layer.backbone(x))
        layer.freeze_backbone()
        assert all(not p.requires_grad for p in layer.backbone.parameters())
        opt = torch.optim.SGD(layer.adapters["image"].parameters(), lr=1.)
        opt.zero_grad()
        layer(x,"image").sum().backward()
        opt.step()
        assert not torch.allclose(layer(x, "image"), output_img)
        assert torch.equal(layer(x, "text"), output_txt)
        assert not torch.allclose(layer(x, "image"), layer(x, "text"))

    def test_multi_modality_model(self):
        """Test complete multi-modality adapter model."""
        input_dims = {'image': 768, 'text': 512, 'audio': 256}
        model = create_modality_adapter_model(input_dims, hidden_dim=512, adapter_rank=8)

        inputs = {
            'image': torch.randn(2, 10, 768),
            'text': torch.randn(2, 20, 512),
            'audio': torch.randn(2, 15, 256)
        }

        output = model(inputs)
        assert output.shape[0] == 2  # Batch size preserved

    def test_freeze_backbone(self):
        """Test freezing backbone while keeping adapters trainable."""
        input_dims = {'image': 512, 'text': 512}
        model = create_modality_adapter_model(input_dims, hidden_dim=256, adapter_rank=4)

        model.freeze_backbone_layers()

        # Check backbone is frozen
        for layer in model.adapter_layers:
            for param in layer.backbone.parameters():
                assert not param.requires_grad

        # Check adapters are trainable
        adapter_params = model.get_adapter_parameters()
        assert all(p.requires_grad for p in adapter_params)

    def test_parameter_efficiency(self):
        """Test that adapters use fewer parameters than full fine-tuning."""
        input_dims = {'image': 512}
        model = create_modality_adapter_model(input_dims, hidden_dim=512, adapter_rank=8)

        adapter_params = sum(p.numel() for p in model.get_adapter_parameters())
        total_params = sum(p.numel() for p in model.parameters())

        # Adapters should be a small fraction of total parameters
        assert adapter_params < total_params * 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
