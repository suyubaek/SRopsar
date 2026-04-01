import json
import math
from pathlib import Path


BASE_DIR = Path("/mnt/data1/datasets/Sentinel_Water")
SAVE_DIR=Path("/home/suyubaek")
OUTPUT_JSON = SAVE_DIR / "sentinel_water_geometry_datetime_index.json"


def web_mercator_to_wgs84(x: float, y: float) -> tuple[float, float]:
	"""将 Web Mercator (EPSG:3857) 坐标转换为 WGS84 经纬度 (EPSG:4326).

	返回 (lon, lat)，单位为度。
	"""

	# Web Mercator 标准半径
	R = 6378137.0
	lon = x / R * 180.0 / math.pi
	lat = (2.0 * math.atan(math.exp(y / R)) - math.pi / 2.0) * 180.0 / math.pi
	return lon, lat


def transform_polygon_3857_to_wgs84(geometry: dict | None) -> dict | None:
	"""将 Polygon/MultiPolygon 的坐标从 EPSG:3857 转为 EPSG:4326.

	只处理 "Polygon" 和 "MultiPolygon"，其他类型直接返回原值。
	"""

	if not geometry:
		return None

	geom_type = geometry.get("type")
	coords = geometry.get("coordinates")
	if not coords:
		return None

	if geom_type == "Polygon":
		new_coords = []
		for ring in coords:
			new_ring = []
			for x, y in ring:
				lon, lat = web_mercator_to_wgs84(x, y)
				new_ring.append([lon, lat])
			new_coords.append(new_ring)
		return {"type": "Polygon", "coordinates": new_coords}

	if geom_type == "MultiPolygon":
		new_polys = []
		for poly in coords:
			new_coords = []
			for ring in poly:
				new_ring = []
				for x, y in ring:
					lon, lat = web_mercator_to_wgs84(x, y)
					new_ring.append([lon, lat])
				new_coords.append(new_ring)
			new_polys.append(new_coords)
		return {"type": "MultiPolygon", "coordinates": new_polys}

	# 其他类型直接原样返回
	return geometry


def build_sentinel_index(base_dir: Path = BASE_DIR, output_json: Path = OUTPUT_JSON) -> None:
	"""遍历 Sentinel_Water 目录，将每个 patch 的 geometry 和 datetime 汇总到一个 json 中。

	输出格式大致为：

	{
		"1": {
			"geometry": { ... },
			"datetime": "2020-01-01T00:00:00.000000Z"
		},
		"5": {
			"geometry": { ... },
			"datetime": "..."
		},
		...
	}
	"""

	base_dir = Path(base_dir)
	result = {}

	for entry in sorted(base_dir.iterdir()):
		if not entry.is_dir():
			continue

		patch_id = entry.name  # 例如 "1", "5", "10" 等
		meta_path = entry / f"sentinel12_{patch_id}_meta.json"

		if not meta_path.is_file():
			# 某些目录可能没有 meta 文件，跳过
			continue

		try:
			with meta_path.open("r", encoding="utf-8") as f:
				meta = json.load(f)
		except Exception as exc:  # 解析失败也跳过
			print(f"[WARN] 无法读取 {meta_path}: {exc}")
			continue

		geometry = meta.get("geometry")
		bbox_3857 = meta.get("bbox")
		properties = meta.get("properties", {})
		dt = properties.get("datetime")
		geom_wgs84 = transform_polygon_3857_to_wgs84(geometry)

		bbox_wgs84 = None
		if geom_wgs84 and geom_wgs84.get("coordinates"):
			lons: list[float] = []
			lats: list[float] = []
			coords = geom_wgs84["coordinates"]
			# Polygon: [rings]; MultiPolygon: [polygons][rings]
			if geom_wgs84["type"] == "Polygon":
				for ring in coords:
					for lon, lat in ring:
						lons.append(lon)
						lats.append(lat)
			elif geom_wgs84["type"] == "MultiPolygon":
				for poly in coords:
					for ring in poly:
						for lon, lat in ring:
							lons.append(lon)
							lats.append(lat)
			if lons and lats:
				bbox_wgs84 = [min(lons), min(lats), max(lons), max(lats)]

		result[patch_id] = {
			"geometry": geometry,  # 原始 EPSG:3857
			"bbox": bbox_3857,
			"geometry_wgs84": geom_wgs84,
			"bbox_wgs84": bbox_wgs84,
			"datetime": dt,
			"crs": {
				"original": "EPSG:3857",
				"wgs84": "EPSG:4326",
			},
		}

	with output_json.open("w", encoding="utf-8") as f:
		json.dump(result, f, ensure_ascii=False, indent=2)

	print(f"汇总完成，写入: {output_json}")


if __name__ == "__main__":
	build_sentinel_index()

