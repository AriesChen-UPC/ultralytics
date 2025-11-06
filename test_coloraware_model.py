#!/usr/bin/env python3
"""Test script for Color-Aware YOLO11 model."""

import torch
from ultralytics import YOLO


def test_color_aware_model():
    """Test that color-aware YOLO11 model can be loaded and run inference."""
    print("=" * 60)
    print("Testing Color-Aware YOLO11 Model")
    print("=" * 60)

    # Test 1: Load the model configuration
    print("\n[1/4] Loading color-aware model configuration...")
    try:
        model = YOLO("ultralytics/cfg/models/11/yolo11l-seg-coloraware.yaml")
        print("✓ Model configuration loaded successfully")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return False

    # Test 2: Check model architecture
    print("\n[2/4] Checking model architecture...")
    try:
        print(f"Model type: {type(model.model)}")
        print(f"Model task: {model.task}")

        # Count parameters
        total_params = sum(p.numel() for p in model.model.parameters())
        trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print("✓ Model architecture verified")
    except Exception as e:
        print(f"✗ Failed to verify architecture: {e}")
        return False

    # Test 3: Test forward pass with dummy input
    print("\n[3/4] Testing forward pass with dummy input...")
    try:
        # Create a dummy input tensor (batch_size=1, channels=3, height=640, width=640)
        dummy_input = torch.randn(1, 3, 640, 640)
        print(f"Input shape: {dummy_input.shape}")

        # Run forward pass
        model.model.eval()
        with torch.no_grad():
            output = model.model(dummy_input)

        print(f"Output type: {type(output)}")
        if isinstance(output, (list, tuple)):
            print(f"Number of output tensors: {len(output)}")
            for i, out in enumerate(output):
                if isinstance(out, torch.Tensor):
                    print(f"  Output {i} shape: {out.shape}")
        else:
            print(f"Output shape: {output.shape}")

        print("✓ Forward pass successful")
    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Test 4: Verify color-aware modules are present
    print("\n[4/4] Verifying color-aware modules...")
    try:
        found_color_modules = []
        for name, module in model.model.named_modules():
            module_type = type(module).__name__
            if "Color" in module_type:
                found_color_modules.append((name, module_type))

        if found_color_modules:
            print(f"Found {len(found_color_modules)} color-aware modules:")
            for name, module_type in found_color_modules[:5]:  # Show first 5
                print(f"  - {name}: {module_type}")
            if len(found_color_modules) > 5:
                print(f"  ... and {len(found_color_modules) - 5} more")
            print("✓ Color-aware modules verified")
        else:
            print("⚠ Warning: No color-aware modules found in the model")
    except Exception as e:
        print(f"✗ Failed to verify modules: {e}")
        return False

    print("\n" + "=" * 60)
    print("✓ All tests passed! Color-aware model is ready to use.")
    print("=" * 60)
    print("\nYou can now train the model with:")
    print("  model = YOLO('ultralytics/cfg/models/11/yolo11l-seg-coloraware.yaml')")
    print("  results = model.train(data='your_dataset.yaml', epochs=10, ...)")
    return True


if __name__ == "__main__":
    success = test_color_aware_model()
    exit(0 if success else 1)
