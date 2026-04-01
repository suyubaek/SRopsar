import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt


def create_sample_images(model, vis_loader, device, epoch, num_samples=4):
    """
    生成高级预测可视化图像。
    Layout:
    Row 1: Optical (RGB)
    Row 2: SAR (VV)
    Row 3: Ground Truth
    Row 4: Prediction
    Row 5: Bridge Gate (SAR->Opt, Layer 3) - How much SAR info flows to Optical
    Row 6: Bridge Gate (Opt->SAR, Layer 3) - How much Optical info flows to SAR
    Row 7: Transformer Attention (Avg Head, Last Layer)
    """
    model.eval()

    actual_num_samples = num_samples
    if actual_num_samples == 0:
        return None

    samples_data = []

    with torch.no_grad():
        count = 0
        for batch in vis_loader:
            if count >= actual_num_samples:
                break

            opt_imgs_batch, sar_imgs_batch, labels_batch, _ = batch

            opt_imgs_batch = opt_imgs_batch.to(device)
            sar_imgs_batch = sar_imgs_batch.to(device)
            labels_batch = labels_batch.to(device)

            ret = model(opt_imgs_batch, sar_imgs_batch, return_viz=True)

            if len(ret) == 2:
                outputs, viz_data = ret
            elif len(ret) == 3:
                outputs, _, viz_data = ret
            elif len(ret) == 4:
                outputs, _, _, viz_data = ret
            else:
                outputs = ret[0]
                viz_data = None

            batch_size = opt_imgs_batch.size(0)
            for i in range(batch_size):
                if count >= actual_num_samples:
                    break

                # --- 1. Basic Images ---
                # Optical
                opt_img = opt_imgs_batch[i, :3, :, :].cpu()
                opt_img = (opt_img - opt_img.min()) / (opt_img.max() - opt_img.min() + 1e-8)
                opt_img = opt_img.permute(1, 2, 0).numpy()

                # SAR
                sar_img = sar_imgs_batch[i, 0, :, :].cpu()
                sar_img = (sar_img - sar_img.min()) / (sar_img.max() - sar_img.min() + 1e-8)
                sar_img = sar_img.numpy()

                # GT
                label = labels_batch[i].cpu().numpy()
                if label.ndim == 3 and label.shape[0] == 1:
                    label = label.squeeze(0)

                # Pred
                logit = outputs[i]
                if logit.shape[0] == 2:
                    pred_prob = torch.sigmoid(logit[1, :, :])
                else:
                    pred_prob = torch.sigmoid(logit[0, :, :])
                pred_mask = (pred_prob > 0.5).long().cpu().numpy()

                # --- 2. Advanced Viz Data ---
                g_so3 = viz_data["Bridge/Gates"]["so3"][i].cpu()  # (1, H', W')
                g_so3 = (
                    F.interpolate(
                        g_so3.unsqueeze(0),
                        size=label.shape,
                        mode="bilinear",
                        align_corners=False,
                    )
                    .squeeze()
                    .numpy()
                )

                # g_os3: Optical -> SAR Gate
                g_os3 = viz_data["Bridge/Gates"]["os3"][i].cpu()
                g_os3 = (
                    F.interpolate(
                        g_os3.unsqueeze(0),
                        size=label.shape,
                        mode="bilinear",
                        align_corners=False,
                    )
                    .squeeze()
                    .numpy()
                )

                # Transformer Attention
                attn_map = np.zeros_like(label, dtype=np.float32)
                if viz_data.get("Attention/weights"):
                    last_attn = viz_data["Attention/weights"][-1][i]  # (Heads, N, N)
                    # Average heads
                    avg_attn = last_attn.mean(dim=0)  # (N, N)

                    pixel_importance = avg_attn.sum(dim=0)  # (N,)
                    # Reshape to (H', W')
                    n_patches = pixel_importance.shape[0]
                    h_p = int(np.sqrt(n_patches))
                    pixel_importance = pixel_importance.view(h_p, h_p).cpu()

                    attn_map = (
                        F.interpolate(
                            pixel_importance.unsqueeze(0).unsqueeze(0),
                            size=label.shape,
                            mode="bilinear",
                            align_corners=False,
                        )
                        .squeeze()
                        .numpy()
                    )

                samples_data.append(
                    (
                        opt_img,
                        sar_img,
                        label,
                        pred_mask,
                        g_so3,
                        g_os3,
                        attn_map,
                    )
                )
                count += 1

    if not samples_data:
        return None

    # --- Plotting ---
    num_rows = 7
    num_cols = actual_num_samples

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(num_cols * 3, num_rows * 3))
    fig.suptitle(f"Epoch {epoch} - Advanced Diagnostics", fontsize=24)

    if num_cols == 1:
        axes = axes.reshape(-1, 1)
    if num_rows == 1:
        axes = axes.reshape(1, -1)

    # Handle single sample reshape again just in case
    if axes.ndim == 1:
        axes = axes.reshape(num_rows, num_cols)

    row_titles = [
        "Optical (RGB)",
        "SAR (VV)",
        "Ground Truth",
        "Prediction",
        "Gate:SAR->Opt(L3)",
        "Gate:Opt->SAR(L3)",
        "ViT Attn Overlay",
    ]

    for r in range(num_rows):
        axes[r, 0].set_ylabel(row_titles[r], fontsize=14, fontweight="bold")

    for i in range(actual_num_samples):
        # Unpack 7 items
        (opt, sar, label, pred, gso, gos, attn) = samples_data[i]

        # 1. Opt
        axes[0, i].imshow(opt)

        # 2. SAR
        axes[1, i].imshow(sar, cmap="gray")

        # 3. GT
        axes[2, i].imshow(label, cmap="gray", vmin=0, vmax=1)

        # 4. Pred
        axes[3, i].imshow(pred, cmap="gray", vmin=0, vmax=1)

        # 5. Gate SO (Heatmap)
        axes[4, i].imshow(gso, cmap="jet", vmin=0, vmax=1)

        # 6. Gate OS (Heatmap)
        axes[5, i].imshow(gos, cmap="jet", vmin=0, vmax=1)

        # 7. Attn Overlay
        axes[6, i].imshow(opt)
        axes[6, i].imshow(attn, cmap="jet", alpha=0.3)

        for r in range(num_rows):
            axes[r, i].set_xticks([])
            axes[r, i].set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    return fig


if __name__ == "__main__":
    import os
    from model import Model

    class MockConfig:
        def __getitem__(self, key):
            return {
                "in_channels": 3,
                "num_classes": 1,
                "embed_dim": 64,
            }.get(key, 0)

    def mock_loader(num_batches=1):
        for _ in range(num_batches):
            opt = torch.randn(4, 4, 256, 256)
            sar = torch.randn(4, 2, 256, 256)
            lbl = torch.randint(0, 2, (4, 256, 256)).float()
            yield opt, sar, lbl, None

    print("Initializing Model...")

    try:
        model = Model()
    except Exception as e:
        print(f"Model init failed: {e}. Trying with explicit minimal config.")
        cfg = {
            "sar_channels": 2,
            "img_size": 256,
            "dropout": 0.1,
            "branch_width": 24,
        }
        model = Model()

    device = "cpu"
    model.to(device)

    print("Generating Mock Data...")
    loader = mock_loader()

    print("Running Visualization...")
    fig = create_sample_images(model, loader, device, epoch=999, num_samples=4)

    if fig:
        save_path = "vis_test_output.png"
        fig.savefig(save_path)
        print(f"Visualization saved to {os.path.abspath(save_path)}")
        plt.close(fig)
    else:
        print("Visualization failed (returned None).")
