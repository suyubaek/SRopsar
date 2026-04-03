"""影像对齐工具

读取一幅 Sentinel-2 参考影像和一幅 Landsat 影像，将 Landsat 重投影并
重采样到与 Sentinel-2 完全相同的像元网格，同时生成 Landsat 有效数据
的二值掩码，方便后续滑动窗口裁剪时使用。

用法示例（命令行）::

	python -m opSAR.utils.alignment \
		--s2 D:/DL/opSAR/dataset/93/sentinel12_s2_93_img.tif \
		--landsat D:/dataset/SRlandsat/mosaic/landsat_rgbnir_93.tif \
		--out-landsat D:/dataset/SRlandsat/aligned/landsat_rgbnir_93_aligned.tif \
		--out-mask D:/dataset/SRlandsat/aligned/landsat_rgbnir_93_valid.tif

注意：
- 对齐结果的 CRS、transform 和尺寸完全拷贝自 Sentinel-2 参考影像；
- 掩码为单波段 uint8，1 表示 Landsat 在该像元位置有有效值，0 表示无效。
"""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling


def _open_raster(path: str) -> rasterio.io.DatasetReader:
	if not os.path.exists(path):
		raise FileNotFoundError(path)
	return rasterio.open(path)


def align_landsat_to_s2(
	s2_path: str,
	landsat_path: str,
	out_landsat_path: str,
	out_mask_path: str,
	resampling: Resampling = Resampling.bilinear,
) -> Tuple[str, str]:
	"""将 Landsat 影像重投影/重采样到与 S2 完全同一网格。

	参数
	------
	s2_path : str
		Sentinel-2 参考影像路径（通常是你已有的数据集中的 s2_img）。
	landsat_path : str
		需要对齐的 Landsat 影像路径（如 mosaic/landsat_rgbnir_xx.tif）。
	out_landsat_path : str
		重投影后的 Landsat 输出路径。
	out_mask_path : str
		对齐后的 Landsat 有效数据二值掩码输出路径。
	resampling : rasterio.warp.Resampling
		连续波段建议用双线性/三次（bilinear/cubic），离散分类则用 nearest。
	"""

	os.makedirs(os.path.dirname(out_landsat_path), exist_ok=True)
	os.makedirs(os.path.dirname(out_mask_path), exist_ok=True)

	with _open_raster(s2_path) as s2_ds, _open_raster(landsat_path) as l_ds:
		dst_crs = s2_ds.crs
		dst_transform = s2_ds.transform
		dst_height = s2_ds.height
		dst_width = s2_ds.width

		src_crs = l_ds.crs
		src_transform = l_ds.transform
		src_nodata = l_ds.nodata

		if dst_crs is None or src_crs is None:
			raise ValueError("输入影像缺少 CRS 信息，无法进行重投影对齐。")

		# 读取所有波段到内存
		src_data = l_ds.read()  # (bands, h, w)

		# 准备目标数组
		dst_data = np.zeros((src_data.shape[0], dst_height, dst_width), dtype=src_data.dtype)

		# 若 nodata 未设置，则使用 NaN/0 区分有效像元
		if src_nodata is None:
			# 对浮点类型用 NaN，整数类型暂用 0 作为 nodata
			if np.issubdtype(src_data.dtype, np.floating):
				src_nodata = np.nan
			else:
				src_nodata = 0

		for band_idx in range(src_data.shape[0]):
			reproject(
				source=src_data[band_idx],
				destination=dst_data[band_idx],
				src_transform=src_transform,
				src_crs=src_crs,
				dst_transform=dst_transform,
				dst_crs=dst_crs,
				src_nodata=src_nodata,
				dst_nodata=src_nodata,
				resampling=resampling,
			)

		# 写出对齐后的 Landsat 影像
		out_meta = s2_ds.meta.copy()
		out_meta.update(
			{
				"count": src_data.shape[0],
				"dtype": dst_data.dtype,
				"nodata": src_nodata,
				"compress": "lzw",
			}
		)

		with rasterio.open(out_landsat_path, "w", **out_meta) as dst:
			dst.write(dst_data)

		# 构建有效数据掩码：任一波段不等于 nodata 即视为有效
		if np.isnan(src_nodata):
			valid_mask = ~np.isnan(dst_data).all(axis=0)
		else:
			valid_mask = ~(dst_data == src_nodata).all(axis=0)

		mask_arr = np.zeros((dst_height, dst_width), dtype=np.uint8)
		mask_arr[valid_mask] = 1

		mask_meta = s2_ds.meta.copy()
		mask_meta.update(
			{
				"count": 1,
				"dtype": "uint8",
				"nodata": 0,
				"compress": "lzw",
			}
		)

		with rasterio.open(out_mask_path, "w", **mask_meta) as mds:
			mds.write(mask_arr, 1)

	return out_landsat_path, out_mask_path


def _build_argparser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="对齐 Landsat 到 Sentinel-2 并生成有效掩码")
	parser.add_argument("--s2", required=True, help="Sentinel-2 参考影像路径")
	parser.add_argument("--landsat", required=True, help="待对齐的 Landsat 影像路径")
	parser.add_argument("--out-landsat", required=True, help="输出: 对齐后的 Landsat 路径")
	parser.add_argument("--out-mask", required=True, help="输出: Landsat 有效数据掩码路径")
	parser.add_argument(
		"--resampling",
		choices=["nearest", "bilinear", "cubic"],
		default="bilinear",
		help="重采样方式 (默认 bilinear)",
	)
	return parser


def _parse_resampling(name: str) -> Resampling:
	if name == "nearest":
		return Resampling.nearest
	if name == "bilinear":
		return Resampling.bilinear
	if name == "cubic":
		return Resampling.cubic
	raise ValueError(f"Unsupported resampling: {name}")


def main() -> None:
	parser = _build_argparser()
	args = parser.parse_args()

	resampling = _parse_resampling(args.resampling)

	align_landsat_to_s2(
		s2_path=args.s2,
		landsat_path=args.landsat,
		out_landsat_path=args.out_landsat,
		out_mask_path=args.out_mask,
		resampling=resampling,
	)


if __name__ == "__main__":
	main()

