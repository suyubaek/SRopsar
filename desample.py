"""Landsat 退化（降采样）脚本

从已经对齐到 S2 网格的高分辨率 Landsat 影像
（例如 mosaic/aligned/landsat_rgbnir_xx_aligned.tif）
生成低分辨率的 Landsat 影像，用于构造 LR/HR=1:scale 的超分训练对。

注意：
- 这是从对齐结果向下采样的“退化”，不是恢复到最原始的传感器数据；
- 但可以保证 LR 与 S1/S2 在地理范围上完全一致，且像元严格整数倍关系。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling


def downsample_raster(
	input_path: Path,
	output_path: Path,
	scale: int,
	resampling: Resampling,
) -> None:
	"""将输入 GeoTIFF 在行列上按整数因子 `scale` 降采样并写出。

	保持 CRS 不变，仅将分辨率扩大 `scale` 倍、宽高缩小 `scale` 倍。
	"""

	output_path.parent.mkdir(parents=True, exist_ok=True)

	with rasterio.open(input_path) as src:
		src_data = src.read()  # (bands, H, W)
		h, w = src.height, src.width
		crs = src.crs
		transform = src.transform
		dtype = src.dtypes[0]
		count = src.count
		src_nodata = src.nodata

		if h < scale or w < scale:
			raise ValueError(f"影像尺寸太小，无法按 scale={scale} 降采样: {h}x{w}")

		# 目标尺寸（向下取整，保证是整数倍关系）
		new_h = h // scale
		new_w = w // scale

		# 新的仿射变换: 像元大小扩大 scale 倍，原点不变
		new_transform = rasterio.Affine(
			transform.a * scale,
			transform.b,
			transform.c,
			transform.d,
			transform.e * scale,
			transform.f,
		)

		dst_data = np.zeros((count, new_h, new_w), dtype=dtype)

		# 若 nodata 未设置，则用 0 作为 nodata（与 alignment.py 逻辑保持一致）
		if src_nodata is None:
			if np.issubdtype(dtype, np.floating):
				src_nodata = np.nan
			else:
				src_nodata = 0

		for b in range(count):
			reproject(
				source=src_data[b],
				destination=dst_data[b],
				src_transform=transform,
				src_crs=crs,
				dst_transform=new_transform,
				dst_crs=crs,
				src_nodata=src_nodata,
				dst_nodata=src_nodata,
				resampling=resampling,
			)

		meta = src.meta.copy()
		meta.update(
			{
				"height": new_h,
				"width": new_w,
				"transform": new_transform,
				"nodata": src_nodata,
			}
		)

		with rasterio.open(output_path, "w", **meta) as dst:
			dst.write(dst_data)


def downsample_valid_mask(
	input_path: Path,
	output_path: Path,
	scale: int,
) -> None:
	"""对对齐后的 Landsat 有效掩码进行降采样。

	使用 nearest 重采样，输出仍为 uint8，1 表示有效，0 表示无效。
	"""

	output_path.parent.mkdir(parents=True, exist_ok=True)

	with rasterio.open(input_path) as src:
		src_data = src.read(1)  # (H, W)
		h, w = src.height, src.width
		crs = src.crs
		transform = src.transform

		if h < scale or w < scale:
			raise ValueError(f"掩码尺寸太小，无法按 scale={scale} 降采样: {h}x{w}")

		new_h = h // scale
		new_w = w // scale
		new_transform = rasterio.Affine(
			transform.a * scale,
			transform.b,
			transform.c,
			transform.d,
			transform.e * scale,
			transform.f,
		)

		dst_data = np.zeros((new_h, new_w), dtype="uint8")

		reproject(
			source=src_data,
			destination=dst_data,
			src_transform=transform,
			src_crs=crs,
			dst_transform=new_transform,
			dst_crs=crs,
			resampling=Resampling.nearest,
		)

		meta = src.meta.copy()
		meta.update(
			{
				"height": new_h,
				"width": new_w,
				"transform": new_transform,
				"dtype": "uint8",
				"count": 1,
				"nodata": 0,
			}
		)

		with rasterio.open(output_path, "w", **meta) as dst:
			dst.write(dst_data, 1)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="对齐后的 Landsat 退化为低分辨率 LR")
	parser.add_argument(
		"--aligned-root",
		type=str,
		default="/mnt/data1/suyubaek/mosaic/aligned",
		help="对齐后的 Landsat 目录 (landsat_rgbnir_XXX_aligned.tif)",
	)
	parser.add_argument(
		"--aligned-mask-root",
		type=str,
		default="/mnt/data1/suyubaek/mosaic/aligned_mask",
		help="对齐后的 Landsat 有效掩码目录 (landsat_rgbnir_XXX_valid.tif)",
	)
	parser.add_argument(
		"--out-root",
		type=str,
		default="/mnt/data1/suyubaek/mosaic/aligned_lr3",
		help="降采样后的 Landsat 输出目录",
	)
	parser.add_argument(
		"--out-mask-root",
		type=str,
		default="/mnt/data1/suyubaek/mosaic/aligned_lr3_mask",
		help="降采样后的有效掩码输出目录",
	)
	parser.add_argument("--scale", type=int, default=3, help="降采样比例 (例如 3 表示尺寸 /3)")
	return parser.parse_args()


def main() -> None:
	args = parse_args()

	aligned_root = Path(args.aligned_root)
	aligned_mask_root = Path(args.aligned_mask_root)
	out_root = Path(args.out_root)
	out_mask_root = Path(args.out_mask_root)

	out_root.mkdir(parents=True, exist_ok=True)
	out_mask_root.mkdir(parents=True, exist_ok=True)

	for in_path in sorted(aligned_root.glob("landsat_rgbnir_*_aligned.tif")):
		stem = in_path.stem  # landsat_rgbnir_{id}_aligned
		id_part = stem[len("landsat_rgbnir_") : -len("_aligned")]
		out_landsat = out_root / f"landsat_rgbnir_{id_part}_lr.tif"

		mask_in = aligned_mask_root / f"landsat_rgbnir_{id_part}_valid.tif"
		mask_out = out_mask_root / f"landsat_rgbnir_{id_part}_lr_valid.tif"

		print(f"处理 id={id_part} ...")
		downsample_raster(in_path, out_landsat, scale=args.scale, resampling=Resampling.bilinear)
		if mask_in.exists():
			downsample_valid_mask(mask_in, mask_out, scale=args.scale)
		else:
			print(f"  [WARN] 找不到有效掩码: {mask_in}")

	print("完成所有 Landsat 退化。")


if __name__ == "__main__":
	main()
