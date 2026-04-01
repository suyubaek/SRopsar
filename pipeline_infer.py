import os
import numpy as np
import torch
import rasterio
import cv2
from tqdm import tqdm

from model import Model
from config import config
from metrics import calculate_metrics

SAR_MEAN = np.array([0.5071, 0.2955], dtype=np.float32).reshape(2, 1, 1)
SAR_STD = np.array([0.1347, 0.1676], dtype=np.float32).reshape(2, 1, 1)
OPT_MEAN = np.array([0.1847, 0.1962, 0.2166, 0.3942], dtype=np.float32).reshape(4, 1, 1)
OPT_STD = np.array([0.1108, 0.0678, 0.0524, 0.1868], dtype=np.float32).reshape(4, 1, 1)

SAR_PATH = "/root/autodl-tmp/Infer/Taihu/sar/Taihu_2019_01.tif"
OPT_PATH = "/root/autodl-tmp/Infer/Taihu/opt/Taihu_S2_2019_01.tif"
LABEL_PATH = "/root/autodl-tmp/Infer/Taihu/lbl/Taihu_2019_01.tif"
OUTPUT_PATH = "/root/autodl-tmp/Infer/Taihu/result/Taihu_2019_01.tif"
CKPT_PATH = "/root/autodl-tmp/ckpts/MyModel_0114_BD_LossWeight/best_model.pth"


def get_gaussian_weight_map(size, sigma_scale=0.125):
    center = size // 2
    sigma = size * sigma_scale
    y, x = np.ogrid[:size, :size]

    weight_map = np.exp(-((x - center) ** 2 + (y - center) ** 2) / (2 * sigma**2))

    weight_map = (weight_map - weight_map.min()) / (weight_map.max() - weight_map.min())

    return weight_map.astype(np.float32)


def predict_large_image(model, sar_path, opt_path, output_path, patch_size=256, stride=128, device="cuda"):
    print(f"Propcessing: {sar_path}")

    # 1. Read Data (Base: Optical)
    print(f"Reading Optical (Base): {opt_path}")
    with rasterio.open(opt_path) as src:
        opt_img = src.read()
        profile = src.profile
        h, w = src.height, src.width
        # Check if Optical has multiple bands (Expect 4)
        if src.count != 4:
            print(f"Warning: Optical image has {src.count} bands, expected 4.")

    print(f"Reading SAR: {sar_path}")
    with rasterio.open(sar_path) as src:
        # Check alignment
        if src.height != h or src.width != w or src.transform != profile["transform"]:
            print("Aligning SAR to Optical (Resampling)...")
            # Resample SAR to match Optical
            sar_img = src.read(out_shape=(src.count, h, w), resampling=rasterio.enums.Resampling.bilinear)
        else:
            sar_img = src.read()

    # 2. Add padding to handle edges
    pad_h = (patch_size - h % patch_size) % patch_size
    pad_w = (patch_size - w % patch_size) % patch_size

    # Use reflect padding
    sar_img = np.pad(sar_img, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    opt_img = np.pad(opt_img, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")

    new_h, new_w = sar_img.shape[1], sar_img.shape[2]

    # 3. Initialize buffers
    prob_map = np.zeros((new_h, new_w), dtype=np.float32)
    weight_map_accum = np.zeros((new_h, new_w), dtype=np.float32)

    # Gaussian window
    gaussian_weights = get_gaussian_weight_map(patch_size)

    model.eval()

    # 4. Sliding Window Loop
    y_steps = range(0, new_h - patch_size + 1, stride)
    x_steps = range(0, new_w - patch_size + 1, stride)

    total_steps = len(y_steps) * len(x_steps)

    with torch.no_grad():
        pbar = tqdm(total=total_steps, desc="Inference")
        for y in y_steps:
            for x in x_steps:
                # Extract patch
                sar_patch = sar_img[:, y : y + patch_size, x : x + patch_size]
                opt_patch = opt_img[:, y : y + patch_size, x : x + patch_size]

                # Preprocess
                sar_t = torch.from_numpy(sar_patch.astype(np.float32)).unsqueeze(0)  # (1, C, H, W)
                opt_t = torch.from_numpy(opt_patch.astype(np.float32)).unsqueeze(0)

                # --- Specific Preprocessing ---

                # SAR: Clip [-30, 5] -> Norm to [0, 1] -> Standardize
                sar_t = torch.clamp(sar_t, -30, 5)
                sar_t = (sar_t - (-30)) / (5 - (-30))
                sar_t = (sar_t - torch.from_numpy(SAR_MEAN).to(sar_t.device)) / torch.from_numpy(SAR_STD).to(sar_t.device)

                # Optical: *10000 -> Clip [0, 5000] -> Norm to [0, 1] -> Standardize
                opt_t = opt_t * 10000.0
                opt_t = torch.clamp(opt_t, 0, 5000)
                opt_t = opt_t / 5000.0
                opt_t = (opt_t - torch.from_numpy(OPT_MEAN).to(opt_t.device)) / torch.from_numpy(OPT_STD).to(opt_t.device)

                sar_t = sar_t.to(device)
                opt_t = opt_t.to(device)

                # Inference
                # Model output is (1, num_classes, H, W) -> we want water probability (class 1 or softmax)
                logits_seg, _, _, _ = model(opt_t, sar_t)  # Assuming format (opt, sar)

                if config["num_classes"] == 1:
                    probs = torch.sigmoid(logits_seg)
                    water_prob = probs[:, 0, :, :].cpu().numpy().squeeze()
                else:
                    probs = torch.softmax(logits_seg, dim=1)
                    water_prob = probs[:, 1, :, :].cpu().numpy().squeeze()  # Class 1 is water

                # Accumulate
                prob_map[y : y + patch_size, x : x + patch_size] += water_prob * gaussian_weights
                weight_map_accum[y : y + patch_size, x : x + patch_size] += gaussian_weights

                pbar.update(1)
        pbar.close()

    # 5. Normalize and Crop Padding
    final_prob = prob_map / (weight_map_accum + 1e-8)
    final_prob = final_prob[:h, :w]

    # 6. Save Result
    # Output Probability
    # profile.update(count=1, dtype=rasterio.float32)
    # with rasterio.open(output_path.replace(".tif", "_prob.tif"), 'w', **profile) as dst:
    #     dst.write(final_prob, 1)

    # Output Binary Mask
    binary_mask = (final_prob > 0.5).astype(np.uint8)
    profile.update(count=1, dtype=rasterio.uint8, nodata=None)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(binary_mask, 1)

    return binary_mask


def evaluate(pred_mask, label_path):
    print(f"Evaluating against: {label_path}")
    with rasterio.open(label_path) as src:
        label = src.read(1)

    # Ensure shapes match
    if pred_mask.shape != label.shape:
        print("Resizing label to match prediction...")
        label = cv2.resize(label, (pred_mask.shape[1], pred_mask.shape[0]), interpolation=cv2.INTER_NEAREST)

    # Convert to tensors for metric calculation
    pred_t = torch.from_numpy(pred_mask).long().unsqueeze(0)  # (1, H, W)
    label_t = torch.from_numpy(label).long().unsqueeze(0)

    iou, precision, recall, f1 = calculate_metrics(pred_t.unsqueeze(1).float(), label_t.unsqueeze(1).float())  # metrics expects logits or probs usually, or binary?
    # Let's check calculate_metrics implementation.
    # Usually it takes (preds, targets). If preds is binary, it works.

    print("=" * 40)
    print("Evaluation Results:")
    print(f"IoU:       {iou:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")

    # OA (Overall Accuracy)
    correct = (pred_mask == label).sum()
    total = pred_mask.size
    oa = correct / total
    print(f"OA:        {oa:.4f}")
    print("=" * 40)

    return iou, f1, precision, recall, oa


def main():
    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    # Load Model
    print(f"Loading model from {CKPT_PATH}...")
    model = Model(num_classes=config["num_classes"], sar_channels=config["sar_channels"], optical_channels=config["opt_channels"], vis=False).to(device)

    try:
        checkpoint = torch.load(CKPT_PATH, map_location=device, weights_only=True)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return

    # Check paths
    if not os.path.exists(SAR_PATH):
        print(f"Error: SAR file not found at {SAR_PATH}")
        return
    if not os.path.exists(OPT_PATH):
        print(f"Error: Optical file not found at {OPT_PATH}")
        return

    # Run Inference
    pred_mask = predict_large_image(model, SAR_PATH, OPT_PATH, OUTPUT_PATH, patch_size=config["image_size"], stride=config["image_size"] // 2, device=device)

    # Evaluate if label is provided
    if LABEL_PATH and os.path.exists(LABEL_PATH):
        evaluate(pred_mask, LABEL_PATH)
    elif LABEL_PATH:
        print(f"Warning: Label file path provided but not found: {LABEL_PATH}")


if __name__ == "__main__":
    main()
