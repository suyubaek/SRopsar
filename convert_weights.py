import os
import torch
import numpy as np
from transformers import ViTImageProcessor, ViTModel


def convert_deit_to_npz(output_path="vit_small_16.npz"):
    print("Downloading/Loading DeiT-Small from HuggingFace...")
    # DeiT-Small has the same architecture as ViT-Small (dim=384, heads=6, layers=12)
    model = ViTModel.from_pretrained("facebook/deit-small-patch16-224")
    state_dict = model.state_dict()

    weights = {}

    # Map HuggingFace/PyTorch keys to Google/JAX style keys used in your code

    # 1. Patch Embeddings
    # Note: Your code treats conv weights as (H, W, In, Out) probably?
    # Let's check model.py: np2th(..., conv=True) does transpose(3, 2, 0, 1) to get (Out, In, H, W)
    # The .npz usually stores (Out, In, H, W) or (H, W, In, Out).
    # Google ViT .npz: (Out, In, K, K) -> (K, K, In, Out).
    # HF: (Out, In, 16, 16)

    # Standard Google .npz mapping logic found in many conversion scripts:
    # embedding/kernel -> (16, 16, 3, 384)
    # embedding/bias -> (384,)

    w = state_dict["embeddings.patch_embeddings.projection.weight"].numpy()  # (384, 3, 16, 16)
    # Target: (16, 16, 3, 384)
    w = w.transpose(2, 3, 1, 0)
    weights["embedding/kernel"] = w

    weights["embedding/bias"] = state_dict["embeddings.patch_embeddings.projection.bias"].numpy()

    # 2. Position Embeddings
    # HF: (1, 197, 384) include cls token
    # Code Code expects: Transformer/posembed_input/pos_embedding -> (1, 197, 384)
    weights["Transformer/posembed_input/pos_embedding"] = state_dict["embeddings.position_embeddings"].numpy()

    # 3. Transformer Blocks
    for i in range(12):  # 12 layers
        # Key Mapping
        # HF: encoder.layer.{i}.
        # Target: Transformer/encoderblock_{i}/

        prefix = f"encoder.layer.{i}."
        target_prefix = f"Transformer/encoderblock_{i}/"

        # Layer Norms
        # HF: layernorm_before -> LayerNorm_0
        weights[f"{target_prefix}LayerNorm_0/scale"] = state_dict[f"{prefix}layernorm_before.weight"].numpy()
        weights[f"{target_prefix}LayerNorm_0/bias"] = state_dict[f"{prefix}layernorm_before.bias"].numpy()

        # HF: layernorm_after -> LayerNorm_2 (In your code it seems MLP norm is LayerNorm_2)
        weights[f"{target_prefix}LayerNorm_2/scale"] = state_dict[f"{prefix}layernorm_after.weight"].numpy()
        weights[f"{target_prefix}LayerNorm_2/bias"] = state_dict[f"{prefix}layernorm_after.bias"].numpy()

        # Attention
        # HF: attention.attention.query.weight -> MultiHeadDotProductAttention_1/query/kernel
        # Note: Your code expects (Hidden, Hidden) for query kernel?
        # np2th in model.py loads (Hidden, Hidden).t()
        # HF weights are (Hidden, Hidden).
        # We need to save them such that np2th works.
        # np2th: returns torch.from_numpy(weights)
        # load_from: query_weight = np2th(...).view(H,H).t()
        # So if we save HF weight (Out, In) directly, np2th returns (Out, In). view is fine. .t() makes it (In, Out).
        # Wait, linear layer weight in PyTorch is (Out, In).
        # .t() implies we want (In, Out) ? No, F.linear uses (Out, In).
        # Let's check load_from again:
        # self.attn.query.weight.copy_(query_weight)
        # self.attn.query.weight shape is (AllHead, Hidden) -> (384, 384).

        # Implementation in model.py:
        # query_weight = np2th(weights[...]).view(self.hidden_size, self.hidden_size).t()
        # This implies standard Google checkpoints store weights as (In, Out) or (Out, In) but transposed?
        # Google Jax weights usually (In, Out).
        # HF PyTorch weights are (Out, In).
        # If we take HF (Out, In) and save it.
        # np2th loads (Out, In). .t() becomes (In, Out).
        # We copy to .weight which is (Out, In).
        # ERROR: We would be putting (In, Out) into (Out, In).
        # So we should save (In, Out) into the npz file, so .t() makes it (Out, In).

        # So: Take HF weight (Out, In), transpose to (In, Out), save to npz.

        # Query
        w = state_dict[f"{prefix}attention.attention.query.weight"].numpy()  # (384, 384)
        weights[f"{target_prefix}MultiHeadDotProductAttention_1/query/kernel"] = w.T  # Save (In, Out)
        weights[f"{target_prefix}MultiHeadDotProductAttention_1/query/bias"] = state_dict[f"{prefix}attention.attention.query.bias"].numpy()

        # Key
        w = state_dict[f"{prefix}attention.attention.key.weight"].numpy()
        weights[f"{target_prefix}MultiHeadDotProductAttention_1/key/kernel"] = w.T
        weights[f"{target_prefix}MultiHeadDotProductAttention_1/key/bias"] = state_dict[f"{prefix}attention.attention.key.bias"].numpy()

        # Value
        w = state_dict[f"{prefix}attention.attention.value.weight"].numpy()
        weights[f"{target_prefix}MultiHeadDotProductAttention_1/value/kernel"] = w.T
        weights[f"{target_prefix}MultiHeadDotProductAttention_1/value/bias"] = state_dict[f"{prefix}attention.attention.value.bias"].numpy()

        # Out
        w = state_dict[f"{prefix}attention.output.dense.weight"].numpy()
        weights[f"{target_prefix}MultiHeadDotProductAttention_1/out/kernel"] = w.T
        weights[f"{target_prefix}MultiHeadDotProductAttention_1/out/bias"] = state_dict[f"{prefix}attention.output.dense.bias"].numpy()

        # MLP
        # HF: intermediate.dense -> MlpBlock_3/Dense_0
        w = state_dict[f"{prefix}intermediate.dense.weight"].numpy()
        weights[f"{target_prefix}MlpBlock_3/Dense_0/kernel"] = w.T
        weights[f"{target_prefix}MlpBlock_3/Dense_0/bias"] = state_dict[f"{prefix}intermediate.dense.bias"].numpy()

        # HF: output.dense -> MlpBlock_3/Dense_1
        w = state_dict[f"{prefix}output.dense.weight"].numpy()
        weights[f"{target_prefix}MlpBlock_3/Dense_1/kernel"] = w.T
        weights[f"{target_prefix}MlpBlock_3/Dense_1/bias"] = state_dict[f"{prefix}output.dense.bias"].numpy()

    # 4. Encoder Norm (Final norm)
    # HF: layernorm.weight
    # Target: Transformer/encoder_norm/scale
    weights["Transformer/encoder_norm/scale"] = state_dict["layernorm.weight"].numpy()
    weights["Transformer/encoder_norm/bias"] = state_dict["layernorm.bias"].numpy()

    print(f"Saving converted weights to {output_path}...")
    np.savez(output_path, **weights)
    print("Done!")


if __name__ == "__main__":
    convert_deit_to_npz()
