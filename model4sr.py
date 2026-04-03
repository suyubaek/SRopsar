import math
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import (
	ResNetEncoder,
	SEFusion,
	CBAM,
	DecoderBlock,
	SegmentationHead,
	BoundaryHead,
	ConvBlock,
	CUSModule,
	EncoderBlock,
	DecoderCup,
	CrossModalBridge,
)


class HRInjectionGate(nn.Module):
	"""单向 HR 特征门控注入模块

	- 输入: hr_feat  来自 S1 HR 编码器的特征 [B, C_hr, H_hr, W_hr]
			target  SRM 解码器当前特征 [B, C_t, H_t, W_t]
	- 处理: 将 hr_feat 对齐到 target 尺寸, 通过 1x1 Conv + BN + ReLU + 1x1 Conv 生成门控权重
	- 输出: gated = target * (1 + gate), 同时返回 gate 便于可视化
	"""

	def __init__(self, hr_channels: int, target_channels: int):
		super().__init__()
		self.conv_hr = nn.Conv2d(hr_channels, target_channels, kernel_size=1, bias=False)
		self.bn = nn.BatchNorm2d(target_channels)
		self.relu = nn.ReLU(inplace=True)
		self.conv_gate = nn.Conv2d(target_channels, target_channels, kernel_size=1, bias=False)
		self.sigmoid = nn.Sigmoid()

	def forward(self, hr_feat: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
		# 对齐空间尺寸
		hr_resized = F.interpolate(
			hr_feat,
			size=target.shape[-2:],
			mode="bilinear",
			align_corners=True,
		)
		gate = self.conv_hr(hr_resized)
		gate = self.bn(gate)
		gate = self.relu(gate)
		gate = self.conv_gate(gate)
		gate = self.sigmoid(gate)

		# 残差式门控: target * (1 + gate)
		gated = target * (1.0 + gate)
		return gated, gate


class SuperResolutionMappingGated(nn.Module):
	"""基于论文描述 + 现有 SuperResolutionMapping 的带 S1 门控版本

	数据流 (SRM 内部):

	fraction[B,1,64,64]
		└─ Upsample(scale=3) → [B,1,192,192]
			 └─ conv_in → enc1 → enc2 → enc3 → enc4
					 └─ bottleneck + CBAM → x_bottleneck [B,16C,12,12]
							 └─(dec1_gate, 用 S1 stage4 注入)→ dec1
							 └─(dec2_gate, 用 S1 stage3 注入)→ dec2
							 └─(dec3_gate, 用 S1 stage2 注入)→ dec3
							 └─(dec4_gate, 用 S1 stage1 注入)→ dec4
										 └─ CUS ×3 多尺度融合 → fusion_conv → final_conv
												 └─ water_map[B,2,192,192]

	hr_feats 期望来自 S1 ResNet 编码器的 5 个尺度:
		hr_feats = (s1_0, s1_1, s1_2, s1_3, s1_4)
		其中空间尺寸约为: 96, 48, 24, 12, 12 (输入 192×192 时)
	"""

	def __init__(self, in_channels: int = 1, base_channels: int = 64, scale_factor: int = 3):
		super().__init__()
		self.scale_factor = scale_factor

		# 初始上采样到 10m 分辨率
		self.initial_upsample = nn.Upsample(
			scale_factor=scale_factor,
			mode="bilinear",
			align_corners=True,
		)

		# Encoder: conv_in + 4 个下采样块
		self.conv_in = ConvBlock(in_channels, base_channels)
		self.enc1 = EncoderBlock(base_channels, base_channels * 2)   # 96×96, 128C
		self.enc2 = EncoderBlock(base_channels * 2, base_channels * 4)  # 48×48, 256C
		self.enc3 = EncoderBlock(base_channels * 4, base_channels * 8)  # 24×24, 512C
		self.enc4 = EncoderBlock(base_channels * 8, base_channels * 16)  # 12×12, 1024C

		# Bottleneck + CBAM 注意力
		self.bottleneck = ConvBlock(base_channels * 16, base_channels * 16)
		self.attention = CBAM(base_channels * 16)

		# Decoder: 4 个卷积 + 上采样块, 显式 skip 通道适配
		self.dec1 = DecoderBlock(base_channels * 16, base_channels * 8, skip_channels=base_channels * 8)
		self.skip1_adjust = nn.Conv2d(base_channels * 16, base_channels * 8, kernel_size=1)

		self.dec2 = DecoderBlock(base_channels * 8, base_channels * 4, skip_channels=base_channels * 4)
		self.skip2_adjust = nn.Conv2d(base_channels * 8, base_channels * 4, kernel_size=1)

		self.dec3 = DecoderBlock(base_channels * 4, base_channels * 2, skip_channels=base_channels * 2)
		self.skip3_adjust = nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=1)

		self.dec4 = DecoderBlock(base_channels * 2, base_channels, skip_channels=base_channels)
		self.skip4_adjust = nn.Conv2d(base_channels * 2, base_channels, kernel_size=1)

		# S1 HR 特征门控注入到每个 Decoder stage
		# 使用 S1 ResNet 四个尺度特征: s1_4, s1_3, s1_2, s1_1
		self.dec1_gate = HRInjectionGate(hr_channels=512, target_channels=base_channels * 16)
		self.dec2_gate = HRInjectionGate(hr_channels=256, target_channels=base_channels * 8)
		self.dec3_gate = HRInjectionGate(hr_channels=128, target_channels=base_channels * 4)
		self.dec4_gate = HRInjectionGate(hr_channels=64, target_channels=base_channels * 2)

		# 多尺度特征融合: CUS (Conv + Upsample)
		self.cus1 = CUSModule(base_channels * 8, base_channels, scale_factor=8)
		self.cus2 = CUSModule(base_channels * 4, base_channels, scale_factor=4)
		self.cus3 = CUSModule(base_channels * 2, base_channels, scale_factor=2)

		self.fusion_conv = ConvBlock(base_channels * 4, base_channels)
		# 输出单通道水体 logits, 训练时配合 BCEWithLogitsLoss, 推理时经 sigmoid 后阈值化
		self.final_conv = nn.Conv2d(base_channels, 1, kernel_size=1)

	def forward(
		self,
		fraction: torch.Tensor,
		hr_feats: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
	) -> Tuple[torch.Tensor, dict]:
		"""前向传播

		Args:
			fraction: LR 水体丰度图 [B,1,H_lr,W_lr], 例如 [B,1,64,64]
			hr_feats: 来自 S1 编码器的五个尺度特征 (s1_0,...,s1_4)

		Returns:
			water_map: 超分后水体 logits [B,1,H_hr,W_hr], 例如 [B,1,192,192]
			gate_stats: 每个解码 stage 的门控权重, 便于分析/可视化
		"""

		s1_0, s1_1, s1_2, s1_3, s1_4 = hr_feats

		# 1) 上采样到 HR 空间 (10m)
		x = self.initial_upsample(fraction)

		# 2) Encoder 路径
		x = self.conv_in(x)
		skip1, x = self.enc1(x)  # 96×96
		skip2, x = self.enc2(x)  # 48×48
		skip3, x = self.enc3(x)  # 24×24
		skip4, x = self.enc4(x)  # 12×12

		# 3) Bottleneck + CBAM 注意力
		x = self.bottleneck(x)
		x = self.attention(x)

		gate_stats = {}

		# 4) Decoder + S1 HR 门控注入 (自上而下)
		# dec1: 使用最深层 S1 特征 s1_4 (12×12, 512C)
		x, gate1 = self.dec1_gate(s1_4, x)
		gate_stats["dec1_gate_mean"] = gate1.mean()
		gate_stats["dec1_gate_std"] = gate1.std()
		gate_stats["dec1_gate_raw"] = gate1
		x = self.dec1(x, self.skip1_adjust(skip4))
		dec1_out = x  # 24×24, 8C

		# dec2: 使用 S1 stage3 特征 s1_3 (约 12×12, 256C)
		x, gate2 = self.dec2_gate(s1_3, x)
		gate_stats["dec2_gate_mean"] = gate2.mean()
		gate_stats["dec2_gate_std"] = gate2.std()
		gate_stats["dec2_gate_raw"] = gate2
		x = self.dec2(x, self.skip2_adjust(skip3))
		dec2_out = x  # 48×48, 4C

		# dec3: 使用 S1 stage2 特征 s1_2 (约 24×24, 128C)
		x, gate3 = self.dec3_gate(s1_2, x)
		gate_stats["dec3_gate_mean"] = gate3.mean()
		gate_stats["dec3_gate_std"] = gate3.std()
		gate_stats["dec3_gate_raw"] = gate3
		x = self.dec3(x, self.skip3_adjust(skip2))
		dec3_out = x  # 96×96, 2C

		# dec4: 使用 S1 stage1 特征 s1_1 (约 48×48, 64C)
		x, gate4 = self.dec4_gate(s1_1, x)
		gate_stats["dec4_gate_mean"] = gate4.mean()
		gate_stats["dec4_gate_std"] = gate4.std()
		gate_stats["dec4_gate_raw"] = gate4
		x = self.dec4(x, self.skip4_adjust(skip1))
		dec4_out = x  # 192×192, C

		# 5) 多尺度融合 (CUS)
		ms1 = self.cus1(dec1_out)
		ms2 = self.cus2(dec2_out)
		ms3 = self.cus3(dec3_out)
		ms4 = dec4_out

		multi_scale = torch.cat([ms1, ms2, ms3, ms4], dim=1)
		fused = self.fusion_conv(multi_scale)
		water_map = self.final_conv(fused)

		return water_map, gate_stats


class Model4SR(nn.Module):
	"""Landsat LR + S1 HR 的联合编码 + 超分水体映射模型

	整体数据流 (与需求中示意图对应):

	Landsat  [B,4,64,64]                 S1 [B,2,192,192]
		   │                                   │
	 ResNet34(stride16)                ResNet34(stride16)
		   │                                   │
	 LS pyramid:                       S1 pyramid:
	   ls_0 [B,64,32,32]                 s1_0 [B,64,96,96]
	   ls_1 [B,64,16,16]                 s1_1 [B,64,48,48]
	   ls_2 [B,128,8,8]                  s1_2 [B,128,24,24]
	   ls_3 [B,256,4,4]                  s1_3 [B,256,12,12]
	   ls_4 [B,512,4,4]                  s1_4 [B,512,12,12]

		   └──── CrossModalBridge ×3 (S1 池化到 LR 尺度) ────┘
						│
					 SEFusion ×3
						│
				 fused skip feats
						│
		DecoderCup(仅 CNN) + CBAM → [B,16,32,32]
						│
		 SegmentationHead ×2 → fraction [B,1,64,64]
						│                 ↑ 监督: S2 聚合 fraction
		  SuperResolutionMappingGated(scale=3)
				 ↑ S1 HR 特征门控注入
						│
			  water_map [B,1,192,192]
										 ↑ 监督: S2 10m mask
	"""

	def __init__(
		self,
		landsat_channels: int = 4,
		s1_channels: int = 2,
		decoder_channels: Tuple[int, int, int, int] = (256, 128, 64, 16),
		skip_channels: List[int] = [256, 128, 64, 0],
		n_skip: int = 3,
	) -> None:
		super().__init__()

		# --- 编码器: Landsat (LR) + S1 (HR), 均为 ResNet34 ---
		self.landsat_encoder = ResNetEncoder(in_channels=landsat_channels)
		self.landsat_backbone = self.landsat_encoder.encoder

		self.s1_encoder = ResNetEncoder(in_channels=s1_channels)
		self.s1_backbone = self.s1_encoder.encoder

		# --- Cross-Modal Bridge + SEFusion (在 LR 尺度上交互 + 融合) ---
		self.bridge1 = CrossModalBridge(64)   # 对应 ResNet layer1
		self.bridge2 = CrossModalBridge(128)  # 对应 ResNet layer2
		self.bridge3 = CrossModalBridge(256)  # 对应 ResNet layer3

		self.fusion1 = SEFusion(64)
		self.fusion2 = SEFusion(128)
		self.fusion3 = SEFusion(256)

		# --- DecoderCup: 去掉 ViT, 直接接 LS 的 512C, 4×4 token ---
		hidden_size = 512  # 直接使用 ResNet layer4 通道数
		self.decoder = DecoderCup(
			hidden_size=hidden_size,
			decoder_channels=decoder_channels,
			n_skip=n_skip,
			skip_channels=skip_channels,
			scale_factors=[1, 2, 2, 2],  # 4→4→8→16→32, 最终 32×32
		)

		# --- 分割头: fraction & boundary, 输出 64×64 ---
		self.segmentation_head = SegmentationHead(
			in_channels=decoder_channels[-1],
			out_channels=1,
			kernel_size=3,
			upsampling=2,
		)
		self.boundary_head = BoundaryHead(
			in_channels=decoder_channels[-1],
			out_channels=1,
			kernel_size=3,
			upsampling=2,
		)

		# --- SRM: 3× 超分 + S1 HR 门控注入 ---
		self.srm = SuperResolutionMappingGated(
			in_channels=1,
			base_channels=64,
			scale_factor=3,
		)

	@staticmethod
	def _forward_resnet_pyramid(x: torch.Tensor, backbone: nn.Module) -> Tuple[torch.Tensor, ...]:
		"""按照 ResNet34 的 stage 划分返回 5 级特征

		Returns:
			(x0, x1, x2, x3, x4):
				x0: conv1 输出,   H/2
				x1: layer1 输出,  H/4
				x2: layer2 输出,  H/8
				x3: layer3 输出,  H/16
				x4: layer4 输出,  H/16 (因 stride 被改为 1)
		"""

		x0 = backbone.conv1(x)
		x0 = backbone.bn1(x0)
		x0 = backbone.relu(x0)

		x1 = backbone.maxpool(x0)
		x1 = backbone.layer1(x1)

		x2 = backbone.layer2(x1)
		x3 = backbone.layer3(x2)
		x4 = backbone.layer4(x3)

		return x0, x1, x2, x3, x4

	def forward(
		self,
		landsat: torch.Tensor,
		s1: torch.Tensor,
		return_viz: bool = False,
	) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[dict]]:
		"""前向传播

		Args:
			landsat: LR 光学影像, 形状 [B,4,64,64]
			s1: HR SAR 影像,     形状 [B,2,192,192]
			return_viz: 是否返回中间可视化/统计信息

		Returns:
			logits:         LR 水体 logits, [B,1,64,64]
			boundary_logits: 边界 logits,   [B,1,64,64]
			water_map:      SR 水体 logits, [B,1,192,192]
			viz_data:       (可选) 中间权重/特征, 用于可视化与分析
		"""

		# 1) ResNet34 编码: 得到 Landsat / S1 的多尺度特征金字塔
		ls_0, ls_1, ls_2, ls_3, ls_4 = self._forward_resnet_pyramid(landsat, self.landsat_backbone)
		s1_0, s1_1, s1_2, s1_3, s1_4 = self._forward_resnet_pyramid(s1, self.s1_backbone)

		# 2) CrossModalBridge: 在 LR 尺度上用池化后的 S1 与 Landsat 交互
		# stage1: 64C, 16×16
		s1_1_pooled = F.adaptive_avg_pool2d(s1_1, ls_1.shape[-2:])
		ls_1_b, s1_1_b, g_so1, g_os1 = self.bridge1(ls_1, s1_1_pooled)

		# stage2: 128C, 8×8
		s1_2_pooled = F.adaptive_avg_pool2d(s1_2, ls_2.shape[-2:])
		ls_2_b, s1_2_b, g_so2, g_os2 = self.bridge2(ls_2, s1_2_pooled)

		# stage3: 256C, 4×4
		s1_3_pooled = F.adaptive_avg_pool2d(s1_3, ls_3.shape[-2:])
		ls_3_b, s1_3_b, g_so3, g_os3 = self.bridge3(ls_3, s1_3_pooled)

		# 3) SEFusion: 在 LR 尺度上对 (Landsat + pooled S1) 做通道注意力融合, 得到 decoder 的 skip
		f1, s_f1 = self.fusion1(ls_1_b, s1_1_b)  # 64C, 16×16
		f2, s_f2 = self.fusion2(ls_2_b, s1_2_b)  # 128C, 8×8
		f3, s_f3 = self.fusion3(ls_3_b, s1_3_b)  # 256C, 4×4

		# Decoder 期望的 features 顺序与原模型一致: [layer3, layer2, layer1, conv1]
		fused_features = [f3, f2, f1, ls_0]

		# 4) DecoderCup: 直接把 ResNet layer4 的 4×4 feature 展开成 token, 不再经过 ViT
		B, C, H4, W4 = ls_4.shape  # C=512, H4=W4=4
		hidden_states = ls_4.view(B, C, H4 * W4).permute(0, 2, 1)  # [B,16,512]
		x = self.decoder(hidden_states, fused_features)  # [B,16,32,32]

		# 5) 分割头: LR fraction + boundary
		logits = self.segmentation_head(x)          # [B,1,64,64]
		boundary_logits = self.boundary_head(x)    # [B,1,64,64]

		# 按论文设置: fraction 激活改为 [1 + tanh(·)] / 2 ∈ [0,1]
		fraction = (1.0 + torch.tanh(logits)) / 2.0

		# 6) SRM: 3× 超分 + S1 HR 特征门控注入
		water_map, srm_gate_stats = self.srm(
			fraction,
			hr_feats=(s1_0, s1_1, s1_2, s1_3, s1_4),
		)

		if not return_viz:
			return logits, boundary_logits, water_map, None

		# 7) 可视化/分析用中间结果
		viz_data = {
			"Bridge/Gates": {
				"so1": g_so1,
				"os1": g_os1,
				"so2": g_so2,
				"os2": g_os2,
				"so3": g_so3,
				"os3": g_os3,
			},
			"Fusion/weights": {
				"stage3": s_f3,
				"stage2": s_f2,
				"stage1": s_f1,
			},
			"SRM/gates": srm_gate_stats,
			"landsat_features": (ls_0, ls_1, ls_2, ls_3, ls_4),
			"s1_features": (s1_0, s1_1, s1_2, s1_3, s1_4),
		}

		return logits, boundary_logits, water_map, viz_data


if __name__ == "__main__":
	# 简单自检: 输入尺寸与各模块数据流是否匹配
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model = Model4SR().to(device)

	landsat = torch.randn(1, 4, 64, 64, device=device)
	s1 = torch.randn(1, 2, 192, 192, device=device)

	with torch.no_grad():
		logits, boundary_logits, water_map, _ = model(landsat, s1, return_viz=True)
	print("fraction logits:", logits.shape)
	print("boundary logits:", boundary_logits.shape)
	print("water_map:", water_map.shape)

