import torch
from torch.utils.data import Dataset, DataLoader
import rasterio
import numpy as np
from pathlib import Path
import warnings
import torchvision.transforms.functional as TF
import torchvision.transforms as T
import random
from tqdm import tqdm


class S12WaterDataset(Dataset):
    def __init__(
        self,
        data_dir,
        split,
        neg_sample_ratio=1.0,
        seed=42,
        override_stats=None,
        preload=True,
        global_sample_ratio=1.0,
        # [SCHEME_A] 是否实际使用 SAR；Exp-0 可以置为 False 实现 "S1 全零"
        use_sar=True,
    ):
        """
        Args:
            data_dir (Path or str): 数据集根目录 (S12_Water_512)
            split (str): "train", "val", "test", 或 "vis"
            neg_sample_ratio (float): (仅用于 'train') 保留的纯陆地样本比例。
            seed (int): (仅用于 'train') 随机采样的种子。
            override_stats (tuple): (仅用于 'val'/'test')
                                    包含 (sar_mean, sar_std, opt_mean, opt_std) 的元组。
            preload (bool): 是否将数据预加载到内存。建议 Train/Val 为 True，Test 为 False。
        """
        self.split = split
        self.data_dir = Path(data_dir)
        self.global_sample_ratio = global_sample_ratio
        # [SCHEME_A] 标记本次实验是否启用 SAR
        self.use_sar = use_sar

        # 更新目录结构
        self.sar_dir = self.data_dir / split / "sarimg"
        self.opt_dir = self.data_dir / split / "optimg"
        self.mask_dir = self.data_dir / split / "mask"
        self.preload = preload

        self.sar_channels = 2  # (VV, VH)
        self.opt_channels = 4  # (R, G, B, NIR)

        warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

        if split == "train":
            cache_filename = f"train_cache_s12_ratio_{neg_sample_ratio}_seed_{seed}_gsr_{global_sample_ratio}.pt"
            cache_file = self.data_dir / cache_filename

            if cache_file.exists():
                print(f"--- 正在从缓存加载训练数据: {cache_filename} ---")
                cache_data = torch.load(cache_file, weights_only=False)
                self.file_list = cache_data["file_list"]
                self.sar_mean = cache_data["sar_mean"]
                self.sar_std = cache_data["sar_std"]
                self.opt_mean = cache_data["opt_mean"]
                self.opt_std = cache_data["opt_std"]
            else:
                print(f"--- 未找到缓存，正在为 {split} split 创建新数据... ---")
                print("--- (这在第一次运行时会比较慢) ---")
                self.file_list = self._get_sampled_file_list(self.mask_dir, neg_sample_ratio, seed, global_sample_ratio)
                # 计算双模态统计数据
                stats = self._calculate_stats(self.file_list)
                self.sar_mean, self.sar_std, self.opt_mean, self.opt_std = stats

                print(f"--- 计算完成，保存到缓存: {cache_file} ---")
                torch.save(
                    {
                        "file_list": self.file_list,
                        "sar_mean": self.sar_mean,
                        "sar_std": self.sar_std,
                        "opt_mean": self.opt_mean,
                        "opt_std": self.opt_std,
                    },
                    cache_file,
                )

        else:
            print(f"--- 正在为 {split} split 加载完整数据... ---")
            if override_stats is None:
                raise ValueError(f"{split} split 必须提供 'override_stats' (来自训练集)")

            self.file_list = sorted(list(self.mask_dir.glob("*.tif")))
            # 解包统计数据
            self.sar_mean, self.sar_std, self.opt_mean, self.opt_std = override_stats

        if not self.file_list:
            raise FileNotFoundError(f"在 {self.mask_dir} 中未找到 .tif 文件。")

        # 调整形状以便广播 (C, 1, 1)
        self.sar_mean = self.sar_mean.view(self.sar_channels, 1, 1)
        self.sar_std = self.sar_std.view(self.sar_channels, 1, 1)
        self.opt_mean = self.opt_mean.view(self.opt_channels, 1, 1)
        self.opt_std = self.opt_std.view(self.opt_channels, 1, 1)

        # --- Data Preloading ---
        self.sar_images = []
        self.opt_images = []
        self.masks = []

        if self.preload:
            print(f"--- Preloading {len(self.file_list)} images into RAM for {split} split... ---")
            for mask_path in tqdm(self.file_list, desc=f"Loading {split} data"):
                sar_path = self.sar_dir / mask_path.name
                opt_path = self.opt_dir / mask_path.name

                try:
                    # Load SAR
                    with rasterio.open(sar_path) as src:
                        sar_img = src.read().astype(np.float32)

                    # Load Optical
                    with rasterio.open(opt_path) as src:
                        opt_img = src.read().astype(np.float32)

                    # Load Mask
                    with rasterio.open(mask_path) as src:
                        mask = src.read(1).astype(np.int64)

                    # Convert to tensor
                    sar_t = torch.from_numpy(sar_img)
                    opt_t = torch.from_numpy(opt_img)
                    mask_t = torch.from_numpy(mask)

                    # Normalize immediately
                    sar_t = (sar_t - self.sar_mean) / self.sar_std
                    opt_t = (opt_t - self.opt_mean) / self.opt_std

                    self.sar_images.append(sar_t)
                    self.opt_images.append(opt_t)
                    self.masks.append(mask_t)

                except Exception as e:
                    print(f"Error loading {mask_path.name}: {e}")
                    pass

        if len(self.sar_images) != len(self.file_list):
            print(f"Warning: Only loaded {len(self.sar_images)}/{len(self.file_list)} images.")
        else:
            print(f"--- {split} split: Lazy loading mode (Reading from disk on-the-fly) ---")

    def _get_sampled_file_list(self, mask_dir, ratio, seed, global_sample_ratio=1.0):
        print(f"正在扫描 {mask_dir} 以构建文件列表...")
        all_mask_files = sorted(list(mask_dir.glob("*.tif")))

        # 0. Global Subsampling (Efficiency Optimization)
        if global_sample_ratio < 1.0:
            random.seed(seed)
            random.shuffle(all_mask_files)
            num_samples = int(len(all_mask_files) * global_sample_ratio)
            all_mask_files = all_mask_files[:num_samples]
            print(f"--- Global Subsampling: Using {len(all_mask_files)} samples ({global_sample_ratio * 100:.1f}%) ---")

        positive_files = []  # 包含任何水体 (water_percent > 0)
        negative_files = []  # 纯陆地 (water_percent == 0)

        if not all_mask_files:
            raise FileNotFoundError(f"在 {mask_dir} 中未找到 .tif 文件。")

        for mask_path in tqdm(all_mask_files, desc="扫描掩膜分布"):
            try:
                with rasterio.open(mask_path) as src:
                    # 快速检查是否为空文件
                    if src.width == 0 or src.height == 0:
                        continue
                    # 读取数据
                    data = src.read(1)
                    if np.any(data):
                        positive_files.append(mask_path)
                    else:
                        negative_files.append(mask_path)
            except Exception as e:
                print(f"  [警告] 读取 {mask_path.name} 失败: {e}")

        print(f"扫描完成：找到 {len(positive_files)} 个正/混合样本，{len(negative_files)} 个负样本（纯陆地）。")

        if ratio >= 1.0:
            print("NEG_SAMPLE_RATIO >= 1.0，保留所有样本。")
            return all_mask_files

        random.seed(seed)
        n_neg_to_keep = int(len(negative_files) * ratio)
        downsampled_neg_files = random.sample(negative_files, n_neg_to_keep)
        print(f"降采样：保留 {ratio * 100:.1f}% 的负样本 ({n_neg_to_keep} / {len(negative_files)} 个)")

        final_file_list = positive_files + downsampled_neg_files
        random.shuffle(final_file_list)

        print(f"最终训练集大小: {len(final_file_list)} 个图块。")
        return final_file_list

    def _calculate_stats(self, file_list):
        print(f"开始计算 {len(file_list)} 个训练图块的均值和标准差 (SAR & Optical)...")

        sar_sum = np.zeros(self.sar_channels, dtype=np.float64)
        sar_sum_sq = np.zeros(self.sar_channels, dtype=np.float64)
        sar_pixel_count = 0

        opt_sum = np.zeros(self.opt_channels, dtype=np.float64)
        opt_sum_sq = np.zeros(self.opt_channels, dtype=np.float64)
        opt_pixel_count = 0

        for mask_path in tqdm(file_list, desc="Calculating Stats"):
            sar_path = self.sar_dir / mask_path.name
            opt_path = self.opt_dir / mask_path.name

            if not sar_path.exists() or not opt_path.exists():
                continue

            try:
                # Process SAR
                with rasterio.open(sar_path) as src:
                    sar_data = src.read().astype(np.float64)
                    if sar_data.shape[0] == self.sar_channels:
                        sar_sum += np.sum(sar_data, axis=(1, 2))
                        sar_sum_sq += np.sum(np.square(sar_data), axis=(1, 2))
                        sar_pixel_count += sar_data.shape[1] * sar_data.shape[2]

                # Process Optical
                with rasterio.open(opt_path) as src:
                    opt_data = src.read().astype(np.float64)
                    if opt_data.shape[0] == self.opt_channels:
                        opt_sum += np.sum(opt_data, axis=(1, 2))
                        opt_sum_sq += np.sum(np.square(opt_data), axis=(1, 2))
                        opt_pixel_count += opt_data.shape[1] * opt_data.shape[2]

            except Exception as e:
                print(f"Error reading stats for {mask_path.name}: {e}")

        if sar_pixel_count == 0 or opt_pixel_count == 0:
            raise RuntimeError("未能处理任何文件来计算统计数据。")

        # Calculate SAR stats
        sar_mean = torch.tensor(sar_sum / sar_pixel_count, dtype=torch.float32)
        sar_var = (sar_sum_sq / sar_pixel_count) - np.square(sar_mean.numpy())
        sar_std = torch.tensor(np.sqrt(sar_var), dtype=torch.float32)

        # Calculate Optical stats
        opt_mean = torch.tensor(opt_sum / opt_pixel_count, dtype=torch.float32)
        opt_var = (opt_sum_sq / opt_pixel_count) - np.square(opt_mean.numpy())
        opt_std = torch.tensor(np.sqrt(opt_var), dtype=torch.float32)

        return sar_mean, sar_std, opt_mean, opt_std

    def _infer_cls_label(self, mask: torch.Tensor) -> torch.Tensor:
        has_water = torch.any(mask > 0)
        has_land = torch.any(mask == 0)
        if has_water and has_land:
            cls_id = 1  # 混合
        elif has_water:
            cls_id = 2  # 纯水
        else:
            cls_id = 0  # 纯陆地
        return torch.tensor(cls_id, dtype=torch.long)

    def __len__(self):
        if self.preload:
            return len(self.sar_images)
        return len(self.file_list)

    def __getitem__(self, idx):
        try:
            if self.preload:
                # Retrieve from memory
                sar_img = self.sar_images[idx]
                opt_img = self.opt_images[idx]
                mask = self.masks[idx]
            else:
                # Lazy load from disk
                mask_path = self.file_list[idx]
                sar_path = self.sar_dir / mask_path.name
                opt_path = self.opt_dir / mask_path.name

                with rasterio.open(sar_path) as src:
                    sar_img = src.read().astype(np.float32)
                with rasterio.open(opt_path) as src:
                    opt_img = src.read().astype(np.float32)

                # DEBUG: Inspect Raw Values (First 20 calls only)
                if not hasattr(self, "_debug_print_count"):
                    self._debug_print_count = 0

                if self._debug_print_count < 20 and self.split == "train":
                    self._debug_print_count += 1
                    print(f"[DEBUG_DATA] Raw Item {idx} ({self.split})")
                    print(f"  Opt Raw Min/Max: {opt_img.min():.4f} / {opt_img.max():.4f}")
                    print(f"  Using Opt Mean: {self.opt_mean.view(-1)}")
                    print(f"  Using Opt Std : {self.opt_std.view(-1)}")

                with rasterio.open(mask_path) as src:
                    mask = src.read(1).astype(np.int64)

                sar_img = torch.from_numpy(sar_img)
                opt_img = torch.from_numpy(opt_img)
                mask = torch.from_numpy(mask)

                # Normalize
                sar_img = (sar_img - self.sar_mean) / self.sar_std
                opt_img = (opt_img - self.opt_mean) / self.opt_std

            # [SCHEME_A] Exp-0 baseline：关闭 SAR 时，直接置零但保持张量形状
            if not self.use_sar:
                sar_img = torch.zeros_like(sar_img)

            cls_label = self._infer_cls_label(mask)

            # 训练集数据增强，随机亮度、对比度，水平翻转
            if self.split == "train":
                brightness_factor = random.uniform(0.9, 1.1)
                contrast_factor = random.uniform(0.9, 1.1)

                brightness_delta = random.uniform(-0.1, 0.1)
                # opt_img = torch.clamp(opt_img + brightness_delta, 0, 10000)

                opt_img = opt_img + brightness_delta
                opt_img = opt_img * contrast_factor

                # 随机水平翻转
                if torch.rand(1) > 0.5:
                    sar_img = TF.hflip(sar_img)
                    opt_img = TF.hflip(opt_img)
                    mask = TF.hflip(mask)

                _, h, w = sar_img.shape

                i, j, h_crop, w_crop = T.RandomResizedCrop.get_params(sar_img, scale=(0.9, 1.1), ratio=(0.9, 1.1))

                # 应用裁剪
                sar_img = TF.resized_crop(sar_img, i, j, h_crop, w_crop, size=(256, 256))
                opt_img = TF.resized_crop(opt_img, i, j, h_crop, w_crop, size=(256, 256))
                # Mask 插值需要是 Nearest，防止引入新类别
                mask = TF.resized_crop(
                    mask.unsqueeze(0),
                    i,
                    j,
                    h_crop,
                    w_crop,
                    size=(256, 256),
                    interpolation=T.InterpolationMode.NEAREST,
                ).squeeze(0)
            else:
                # Val/Test/Vis: Resize to 256 if needed
                sar_img = TF.resize(
                    sar_img,
                    [256, 256],
                    interpolation=T.InterpolationMode.BILINEAR,
                )
                opt_img = TF.resize(
                    opt_img,
                    [256, 256],
                    interpolation=T.InterpolationMode.BILINEAR,
                )
                mask = TF.resize(
                    mask.unsqueeze(0),
                    [256, 256],
                    interpolation=T.InterpolationMode.NEAREST,
                ).squeeze(0)

            # 返回顺序: opt, sar, mask, label
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)
            return opt_img, sar_img, mask, cls_label

        except Exception as e:
            print(f"Error loading sample {idx}: {e}")
            return None, None, None, None


def set_seed(seed):
    """Set seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_loaders(
    data_dir,
    batch_size,
    num_workers,
    neg_sample_ratio=1.0,
    seed=42,
    preload=False,
    global_sample_ratio=1.0,
    # [SCHEME_A] 通过 config 控制是否在本次实验中使用 SAR
    use_sar=True,
):
    # Set seed for reproducibility
    set_seed(seed)
    """
    创建 train 和 val Dataloaders。
    """

    def collate_fn_skip_none(batch):
        # batch item: (opt, sar, mask, label)
        batch = list(filter(lambda x: x[0] is not None, batch))
        if not batch:
            empty = torch.empty(0)
            empty_long = torch.empty(0, dtype=torch.long)
            return empty, empty, empty_long, empty_long
        return torch.utils.data.dataloader.default_collate(batch)

    data_dir = Path(data_dir)

    train_dataset = S12WaterDataset(
        data_dir=data_dir,
        split="train",
        neg_sample_ratio=neg_sample_ratio,
        seed=seed,
        preload=preload,
        global_sample_ratio=global_sample_ratio,
        use_sar=use_sar,
    )

    # 传递所有统计数据
    train_stats = (
        train_dataset.sar_mean.squeeze(),
        train_dataset.sar_std.squeeze(),
        train_dataset.opt_mean.squeeze(),
        train_dataset.opt_std.squeeze(),
    )

    val_dataset = S12WaterDataset(
        data_dir=data_dir,
        split="val",
        override_stats=train_stats,
        preload=preload,
        use_sar=use_sar,
    )

    # 3. 创建 Dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn_skip_none,
        persistent_workers=True,
        prefetch_factor=2,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn_skip_none,
        persistent_workers=True,
        prefetch_factor=2,
    )

    test_dataset = S12WaterDataset(
        data_dir=data_dir,
        split="test",
        override_stats=train_stats,
        preload=False,
        use_sar=use_sar,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn_skip_none,
        persistent_workers=True,
        prefetch_factor=2,
    )

    vis_dataset = S12WaterDataset(
        data_dir=data_dir,
        split="vis",
        override_stats=train_stats,
        preload=False,
        use_sar=use_sar,
    )

    vis_loader = DataLoader(
        vis_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn_skip_none,
        persistent_workers=True,
        prefetch_factor=2,
    )

    return train_loader, val_loader, test_loader, vis_loader


if __name__ == "__main__":
    print("--- 开始创建 Dataloaders (S12 双模态) ---")

    DATA_ROOT = "/mnt/data1/suyubaek/dataset/S12_Water_256/"
    BATCH_SIZE = 32
    NUM_WORKERS = 10
    NEG_RATIO = 0.5

    # 1. 获取 Loader
    train_loader, val_loader, test_loader, vis_loader = get_loaders(
        data_dir=DATA_ROOT,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        neg_sample_ratio=NEG_RATIO,
        seed=42,
    )

    # 2. 获取 Dataset 对象
    train_dataset = train_loader.dataset

    # 3. 提取并打印 Mean 和 Std
    sar_mean = train_dataset.sar_mean.view(-1).tolist()
    sar_std = train_dataset.sar_std.view(-1).tolist()
    opt_mean = train_dataset.opt_mean.view(-1).tolist()
    opt_std = train_dataset.opt_std.view(-1).tolist()

    print("\n" + "=" * 60)
    print(">>> 数据集统计信息 (请复制到推理脚本) <<<")
    print("=" * 60)
    print("SAR (VV, VH):")
    print(f"  SAR_MEAN = [{sar_mean[0]:.4f}, {sar_mean[1]:.4f}]")
    print(f"  SAR_STD  = [{sar_std[0]:.4f}, {sar_std[1]:.4f}]")
    print("-" * 60)
    print("Optical (R, G, B, NIR):")
    print(f"  OPT_MEAN = [{opt_mean[0]:.4f}, {opt_mean[1]:.4f}, {opt_mean[2]:.4f}, {opt_mean[3]:.4f}]")
    print(f"  OPT_STD  = [{opt_std[0]:.4f}, {opt_std[1]:.4f}, {opt_std[2]:.4f}, {opt_std[3]:.4f}]")
    print("=" * 60 + "\n")

    print(f"\nTrain Dataloader: {len(train_loader)} 批次")
    print(f"Val Dataloader:   {len(val_loader)} 批次")
    print(f"Test Dataloader:  {len(test_loader)} 批次")
    print(f"Vis Dataloader:   {len(vis_loader)} 批次")

    print("\n--- 测试加载一个批次 (Train) ---")
    try:
        # 注意：__getitem__ 返回 4 个值
        batch_data = next(iter(train_loader))
        opt_imgs, sar_imgs, masks, cls_labels = batch_data

        print(f"Optical 批次形状: {opt_imgs.shape} (B, 4, H, W)")
        print(f"SAR 批次形状:     {sar_imgs.shape} (B, 2, H, W)")
        print(f"Mask 批次形状:    {masks.shape}")
        print(f"Label 批次形状:   {cls_labels.shape}")

        # 简单检查
        if torch.isnan(opt_imgs).any() or torch.isnan(sar_imgs).any():
            print("  [警告] 图像数据中包含 NaN！")
        else:
            print("  数值有效性检查通过 (无 NaN)")

    except Exception as e:
        print(f"加载批次时出错: {e}")

    import traceback

    traceback.print_exc()
