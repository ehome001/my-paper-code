"""CHGNet calculator construction without import-time model loading."""

from ase import units


def load_chgnet_calculator(device=None, stress_weight=units.GPa):
    """Return the pretrained CHGNet calculator, selecting CUDA when available."""
    import torch
    from chgnet.model.dynamics import CHGNetCalculator
    from chgnet.model.model import CHGNet

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading pretrained CHGNet on {device}")
    model = CHGNet.load(model_name="0.3.0")
    return CHGNetCalculator(
        model=model,
        use_device=device,
        stress_weight=stress_weight,
    )
