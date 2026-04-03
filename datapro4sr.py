"""Landsat-S1-S2 数据集离线裁剪脚本

从原始 Sentinel_Water 与 Landsat mosaic 影像中，按需求生成用于
Model4SR 训练的 patch 级数据集。

数据来源结构 (示例 id=1):

  Sentinel_Water 根目录: /mnt/data1/datasets/Sentinel_Water/
	1/
	  sentinel12_s1_1_img.tif    # S1 图像 (2 通道)
	  sentinel12_s1_1_valid.tif  # S1 有效掩码
	  sentinel12_s2_1_img.tif    # S2 图像
	  sentinel12_s2_1_msk.tif    # S2 水体掩码 (10m)
	  sentinel12_s2_1_valid.tif  # S2 有效掩码 (本脚本暂未使用)

  Landsat 对应 id 影像:
	影像:   /mnt/data1/suyubaek/mosaic/aligned/landsat_rgbnir_{id}_aligned.tif
	有效掩码: /mnt/data1/suyubaek/mosaic/aligned_mask/landsat_rgbnir_{id}_valid.tif

裁剪要求:
  - Landsat patch: [4, 64, 64]
  - S1 patch:      [2, 192, 192]
  - S2 patch:      [C, 192, 192]  (按原始波段数)
  - Mask patch:    [192, 192]

假定 S1 / S2 / 掩码 与 Landsat 在空间上严格共址，且分辨率比为 3:1
即 H_s1 ≈ 3 * H_landsat, W_s1 ≈ 3 * W_landsat。

滑动 + 随机裁剪策略 (在 Landsat 低分辨率网格上):
  1. 以给定 stride 在 Landsat 上生成窗口左上角 (y, x).
  2. 对每个窗口加入 [-jitter, +jitter] 像素随机扰动 (并裁剪到合法范围)。
  3. 将 (y, x) 映射到 S1/S2/Mask 网格: (y*scale, x*scale)。
  4. 仅当 Landsat 有效掩码与 S1 有效掩码在对应 patch 内全部有效时，才保留该 patch。

输出目录结构 (root = /mnt/data2/suyubaek/LandsatS1S2_SRDataset 例):

  root/
	train/
	  landsat/  *.npy  shape [4,64,64]
	  s1/       *.npy  shape [2,192,192]
	  s2/       *.npy
	  mask/     *.npy  shape [192,192]
	val/
	  ... 同上 ...
	test/
	  ... 同上 ...

注意：这里使用 .npy 以简化 I/O 与训练加载；若后续需要 geotransform
等地理信息，可在本脚本基础上扩展为写出 GeoTIFF。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from tqdm import tqdm


def list_landsat_ids(landsat_root: Path) -> List[str]:
	"""从 Landsat 影像文件名中解析 id 列表。

	仅使用以 "landsat_rgbnir_" 开头、"_aligned.tif" 结尾的文件，
	中间部分视为 id，例如 landsat_rgbnir_123_aligned.tif → id="123"。
	"""

	ids: List[str] = []
	for p in sorted(landsat_root.glob("landsat_rgbnir_*_aligned.tif")):
		stem = p.stem  # landsat_rgbnir_{id}_aligned
		prefix = "landsat_rgbnir_"
		suffix = "_aligned"
		if not (stem.startswith(prefix) and stem.endswith(suffix)):
			continue
		id_part = stem[len(prefix) : -len(suffix)]
		if not id_part:
			continue
		ids.append(id_part)

	# 去重，保持顺序
	seen = set()
	unique_ids: List[str] = []
	for _id in ids:
		if _id in seen:
			continue
		seen.add(_id)
		unique_ids.append(_id)
	return unique_ids


def build_paths_for_id(
	sentinel_root: Path,
	landsat_root: Path,
	landsat_valid_root: Path,
	_id: str,
) -> Dict[str, Path] | None:
	"""给定 id 构建所有需要的路径，若缺失则返回 None。"""

	s_dir = sentinel_root / _id
	paths = {
		"s1_img": s_dir / f"sentinel12_s1_{_id}_img.tif",
		"s1_valid": s_dir / f"sentinel12_s1_{_id}_valid.tif",
		"s2_img": s_dir / f"sentinel12_s2_{_id}_img.tif",
		"s2_mask": s_dir / f"sentinel12_s2_{_id}_msk.tif",
		# S2 valid 如有需要可在此加入
		"landsat_img": landsat_root / f"landsat_rgbnir_{_id}_aligned.tif",
		"landsat_valid": landsat_valid_root / f"landsat_rgbnir_{_id}_valid.tif",
	}

	for k, p in paths.items():
		if not p.exists():
			print(f"[WARN] id={_id}: 缺少 {k}: {p}, 跳过该 id")
			return None
	return paths


def compute_scale_and_check_shapes(
	s1_shape: Tuple[int, int], landsat_shape: Tuple[int, int]
) -> int:
	"""检查空间尺寸，并返回 S1/Landsat 像元尺度比 (整数)。"""

	h_s1, w_s1 = s1_shape
	h_l, w_l = landsat_shape

	if h_l == 0 or w_l == 0:
		raise ValueError("Landsat 影像尺寸为 0，无法裁剪。")

	scale_y = h_s1 / h_l
	scale_x = w_s1 / w_l

	if not np.isclose(scale_y, round(scale_y)) or not np.isclose(scale_x, round(scale_x)):
		raise ValueError(
			f"S1 与 Landsat 尺度比不是整数: scale_y={scale_y:.3f}, scale_x={scale_x:.3f}"
		)

	scale_y = int(round(scale_y))
	scale_x = int(round(scale_x))

	if scale_y != scale_x:
		raise ValueError(f"S1 与 Landsat 尺度比在 x/y 方向不一致: {scale_y} vs {scale_x}")

	return scale_y


def generate_landsat_windows(
	h: int,
	w: int,
	patch: int,
	stride: int,
	jitter: int,
) -> List[Tuple[int, int]]:
	"""在 Landsat 网格上生成带随机扰动的窗口左上角列表。"""

	coords: List[Tuple[int, int]] = []
	max_y = h - patch
	max_x = w - patch
	if max_y < 0 or max_x < 0:
		return coords

	for y in range(0, max_y + 1, stride):
		for x in range(0, max_x + 1, stride):
			if jitter > 0:
				dy = np.random.randint(-jitter, jitter + 1)
				dx = np.random.randint(-jitter, jitter + 1)
			else:
				dy = dx = 0

			yy = int(np.clip(y + dy, 0, max_y))
			xx = int(np.clip(x + dx, 0, max_x))
			coords.append((yy, xx))

	# 打乱顺序，使不同 id 之间的样本更随机
	np.random.shuffle(coords)
	return coords


def crop_patches_for_id(
	_id: str,
	paths: Dict[str, Path],
	split: str,
	out_root: Path,
	landsat_patch: int = 64,
	s1_patch: int = 192,
	stride: int = 32,
	jitter: int = 8,
	max_patches_per_id: int | None = None,
) -> int:
	"""为单个 id 生成 patch，并保存到对应 split 目录。

	返回生成 patch 数量。
	"""

	# 输出子目录
	split_root = out_root / split
	(split_root / "landsat").mkdir(parents=True, exist_ok=True)
	(split_root / "s1").mkdir(parents=True, exist_ok=True)
	(split_root / "s2").mkdir(parents=True, exist_ok=True)
	(split_root / "mask").mkdir(parents=True, exist_ok=True)

	# 读取影像
	with rasterio.open(paths["landsat_img"]) as src_ls:
		landsat = src_ls.read().astype(np.float32)  # [C_l, H_l, W_l]
		h_l, w_l = src_ls.height, src_ls.width

	with rasterio.open(paths["landsat_valid"]) as src_ls_v:
		ls_valid = src_ls_v.read(1)

	# S1 影像及有效掩码
	with rasterio.open(paths["s1_img"]) as src_s1:
		s1 = src_s1.read().astype(np.float32)
		h_s1, w_s1 = src_s1.height, src_s1.width
		s1_transform = src_s1.transform
		s1_crs = src_s1.crs

	with rasterio.open(paths["s1_valid"]) as src_s1_v:
		s1_valid = src_s1_v.read(1)
		s1_valid_transform = src_s1_v.transform
		s1_valid_crs = src_s1_v.crs

	# S2 影像及水体掩码（作为目标几何）
	with rasterio.open(paths["s2_img"]) as src_s2:
		s2 = src_s2.read().astype(np.float32)
		h_s2, w_s2 = src_s2.height, src_s2.width
		s2_transform = src_s2.transform
		s2_crs = src_s2.crs

	with rasterio.open(paths["s2_mask"]) as src_msk:
		mask = src_msk.read(1).astype(np.int16)
		h_m, w_m = src_msk.height, src_msk.width

	# --- 将 S1 影像和 valid 掩码重投影到 S2 像素网格 ---
	# 条件：如果尺寸或仿射变换 / CRS 与 S2 不同，则按 S2 重采样
	need_reproj_s1 = (h_s1, w_s1) != (h_s2, w_s2) or s1_transform != s2_transform or s1_crs != s2_crs
	need_reproj_s1_valid = (
		(s1_valid.shape[0], s1_valid.shape[1]) != (h_s2, w_s2)
		or s1_valid_transform != s2_transform
		or s1_valid_crs != s2_crs
	)

	if need_reproj_s1:
		s1_reproj = np.zeros((s1.shape[0], h_s2, w_s2), dtype=np.float32)
		for b in range(s1.shape[0]):
			reproject(
				source=s1[b],
				destination=s1_reproj[b],
				src_transform=s1_transform,
				src_crs=s1_crs,
				dst_transform=s2_transform,
				dst_crs=s2_crs,
				resampling=Resampling.bilinear,
			)
		s1 = s1_reproj
		h_s1, w_s1 = h_s2, w_s2

	if need_reproj_s1_valid:
		s1_valid_reproj = np.zeros((h_s2, w_s2), dtype=s1_valid.dtype)
		reproject(
			source=s1_valid,
			destination=s1_valid_reproj,
			src_transform=s1_valid_transform,
			src_crs=s1_valid_crs,
			dst_transform=s2_transform,
			dst_crs=s2_crs,
			resampling=Resampling.nearest,
		)
		s1_valid = s1_valid_reproj

	# 基本空间一致性检查（此时 S1 已按 S2 对齐）
	if (h_s1, w_s1) != (h_s2, w_s2) or (h_s1, w_s1) != (h_m, w_m):
		raise ValueError(
			f"id={_id}: S1/S2/Mask 空间尺寸不一致(重投影后仍不一致): "
			f"S1={h_s1}x{w_s1}, S2={h_s2}x{w_s2}, Mask={h_m}x{w_m}"
		)

	if landsat.shape[1:] != (h_l, w_l):
		raise ValueError(f"id={_id}: Landsat 读取尺寸与 meta 不一致。")

	# 计算尺度比
	scale = compute_scale_and_check_shapes((h_s1, w_s1), (h_l, w_l))

	if s1_patch != landsat_patch * scale:
		raise ValueError(
			f"给定 patch 尺寸与尺度比不匹配: s1_patch={s1_patch}, "
			f"landsat_patch={landsat_patch}, scale={scale}"
		)

	coords = generate_landsat_windows(h_l, w_l, landsat_patch, stride, jitter)
	if not coords:
		print(f"[WARN] id={_id}: 无可用窗口 (影像尺寸过小)。")
		return 0

	patch_count = 0
	for yy, xx in coords:
		if max_patches_per_id is not None and patch_count >= max_patches_per_id:
			break

		# Landsat patch (LR)
		ls_patch = landsat[:, yy : yy + landsat_patch, xx : xx + landsat_patch]
		ls_v_patch = ls_valid[yy : yy + landsat_patch, xx : xx + landsat_patch]

		if ls_patch.shape[1:] != (landsat_patch, landsat_patch):
			continue

		# 对应到 S1/S2/Mask 网格
		y_hr = yy * scale
		x_hr = xx * scale
		s1_patch_arr = s1[:, y_hr : y_hr + s1_patch, x_hr : x_hr + s1_patch]
		s1_v_patch = s1_valid[y_hr : y_hr + s1_patch, x_hr : x_hr + s1_patch]
		s2_patch_arr = s2[:, y_hr : y_hr + s1_patch, x_hr : x_hr + s1_patch]
		mask_patch_arr = mask[y_hr : y_hr + s1_patch, x_hr : x_hr + s1_patch]

		if s1_patch_arr.shape[1:] != (s1_patch, s1_patch):
			continue

		# 有效掩码条件: Landsat & S1 patch 内全为有效像元 (>0)
		if not (ls_v_patch > 0).all():
			continue
		if not (s1_v_patch > 0).all():
			continue

		# 保存 patch, 命名中保留 id 与局部索引
		patch_idx = patch_count
		fname = f"{_id}_{patch_idx:05d}.npy"

		np.save(split_root / "landsat" / fname, ls_patch)
		np.save(split_root / "s1" / fname, s1_patch_arr)
		np.save(split_root / "s2" / fname, s2_patch_arr)
		np.save(split_root / "mask" / fname, mask_patch_arr)

		patch_count += 1

	return patch_count


def split_ids(ids: List[str], ratios: Tuple[float, float, float], seed: int) -> Dict[str, List[str]]:
	"""按照给定比例将 id 划分为 train/val/test。"""

	rng = np.random.default_rng(seed)
	ids_shuffled = list(ids)
	rng.shuffle(ids_shuffled)

	n = len(ids_shuffled)
	r_train, r_val, r_test = ratios
	if not np.isclose(r_train + r_val + r_test, 1.0):
		raise ValueError("split_ratios 之和必须为 1.0")

	n_train = int(n * r_train)
	n_val = int(n * r_val)
	n_test = n - n_train - n_val

	ids_train = ids_shuffled[:n_train]
	ids_val = ids_shuffled[n_train : n_train + n_val]
	ids_test = ids_shuffled[n_train + n_val :]

	return {"train": ids_train, "val": ids_val, "test": ids_test}


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="构建 Landsat-S1-S2 patch 数据集")

	parser.add_argument(
		"--sentinel-root",
		type=str,
		default="/mnt/data1/datasets/Sentinel_Water",
		help="原始 Sentinel_Water 根目录 (按 id 子文件夹组织)",
	)
	parser.add_argument(
		"--landsat-root",
		type=str,
		default="/mnt/data1/suyubaek/mosaic/aligned",
		help="Landsat RGBNIR 影像目录",
	)
	parser.add_argument(
		"--landsat-valid-root",
		type=str,
		default="/mnt/data1/suyubaek/mosaic/aligned_mask",
		help="Landsat 有效掩码目录",
	)
	parser.add_argument(
		"--output-root",
		type=str,
		default="/mnt/data2/suyubaek/LandsatS1S2_SRDataset",
		help="输出数据集根目录 (会自动创建 train/val/test 子目录)",
	)

	parser.add_argument("--landsat-patch", type=int, default=64, help="Landsat patch 尺寸")
	parser.add_argument("--s1-patch", type=int, default=192, help="S1/S2/Mask patch 尺寸")
	parser.add_argument("--stride", type=int, default=32, help="在 Landsat 网格上的滑动窗口步长")
	parser.add_argument("--jitter", type=int, default=8, help="窗口左上角随机扰动范围 (像素)")
	parser.add_argument(
		"--max-patches-per-id",
		type=int,
		default=None,
		help="每个 id 最多生成的 patch 数 (None 表示不限制)",
	)

	parser.add_argument(
		"--split-ratios",
		type=float,
		nargs=3,
		default=(0.7, 0.15, 0.15),
		metavar=("TRAIN", "VAL", "TEST"),
		help="train/val/test 划分比例，三者之和需为 1.0",
	)
	parser.add_argument("--seed", type=int, default=42, help="随机种子 (用于划分与抖动)")

	return parser.parse_args()


def main() -> None:
	args = parse_args()

	# 统一随机性
	np.random.seed(args.seed)

	sentinel_root = Path(args.sentinel_root)
	landsat_root = Path(args.landsat_root)
	landsat_valid_root = Path(args.landsat_valid_root)
	out_root = Path(args.output_root)
	out_root.mkdir(parents=True, exist_ok=True)

	# 以 Landsat 影像为基准获取 id 列表，保证每个 id 至少有 Landsat
	ids = list_landsat_ids(landsat_root)
	print(f"共在 Landsat 目录中发现 {len(ids)} 个 id。")
	if not ids:
		print("[WARN] 未找到任何 Landsat 对齐影像，结束。")
		return

	# 划分 train/val/test
	splits = split_ids(ids, tuple(args.split_ratios), seed=args.seed)
	for split, split_ids_list in splits.items():
		print(f"  {split}: {len(split_ids_list)} 个 id")

	total_patches = {"train": 0, "val": 0, "test": 0}

	for split, split_ids_list in splits.items():
		print(f"\n=== 处理 split={split} ===")
		for _id in tqdm(split_ids_list, desc=f"{split} ids"):
			# 对每个 Landsat id 去查找对应 Sentinel_Water 目录
			paths = build_paths_for_id(sentinel_root, landsat_root, landsat_valid_root, _id)
			if paths is None:
				# 任何一个必需文件缺失即跳过该 id
				continue

			try:
				n_patches = crop_patches_for_id(
					_id=_id,
					paths=paths,
					split=split,
					out_root=out_root,
					landsat_patch=args.landsat_patch,
					s1_patch=args.s1_patch,
					stride=args.stride,
					jitter=args.jitter,
					max_patches_per_id=args.max_patches_per_id,
				)
			except Exception as e:
				print(f"[ERROR] id={_id} 裁剪失败: {e}")
				continue

			total_patches[split] += n_patches

	print("\n=== 统计结果 ===")
	for split, n in total_patches.items():
		print(f"  {split}: {n} 个 patch")


if __name__ == "__main__":
	main()

