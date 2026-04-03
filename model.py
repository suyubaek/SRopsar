import copy
import logging
import math
import os
from os.path import join as pjoin

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair
import numpy as np
from scipy import ndimage
import torchvision.models as models

from config import config

logger = logging.getLogger(__name__)


def np2th(weights, conv=False):
    if conv:
        weights = weights.transpose([3, 2, 0, 1])
    return torch.from_numpy(weights)


class   ResNetEncoder(nn.Module):
    def __init__(self, in_channels=2):
        super().__init__()
        backbone = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        # Manually change stride of layer4 to 1 to maintain 16x16 output for 256 input
        # BasicBlock doesn't support dilation > 1 natively in torchvision definition
        backbone.layer4[0].conv1.stride = (1, 1)
        backbone.layer4[0].downsample[0].stride = (1, 1)

        if in_channels != 3:
            self.first_conv = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                if in_channels > 3:
                    self.first_conv.weight[:, :3] = backbone.conv1.weight
                elif in_channels == 1:
                    self.first_conv.weight[:, 0] = backbone.conv1.weight.sum(dim=1, keepdim=True).squeeze(1)
                else:
                    self.first_conv.weight[:, :in_channels] = backbone.conv1.weight[:, :in_channels]
            backbone.conv1 = self.first_conv

        self.encoder = backbone

    def forward(self, x):
        features = []
        x = self.encoder.conv1(x)
        x = self.encoder.bn1(x)
        x = self.encoder.relu(x)
        features.append(x)

        x = self.encoder.maxpool(x)

        x = self.encoder.layer1(x)
        features.append(x)

        x = self.encoder.layer2(x)
        features.append(x)

        x = self.encoder.layer3(x)
        features.append(x)

        x = self.encoder.layer4(x)

        return x, features[::-1]


class SEFusion(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channel * 2, channel, 1),
            nn.BatchNorm2d(channel),
            nn.ReLU(inplace=True),
        )

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.constant_(self.fc[2].weight, 0)
        if self.fc[2].bias is not None:
            nn.init.constant_(self.fc[2].bias, 0)

    def forward(self, x, y):
        feat = self.conv(torch.cat([x, y], dim=1))

        b, c, _, _ = feat.size()
        y_se = self.avg_pool(feat).view(b, c)
        y_se = self.fc(y_se).view(b, c, 1, 1)

        stats = {}
        stats["fusion_weight_mean"] = y_se.mean()
        stats["fusion_weight_std"] = y_se.std()
        stats["fusion_weight_raw"] = y_se

        return feat * y_se, stats


class CrossModalBridge(nn.Module):
    def __init__(self, channels):
        super().__init__()
        reduction = 4
        mid_channels = max(channels // reduction, 16)

        self.conv_sar_q = nn.Conv2d(channels, mid_channels, 1)
        self.conv_gate_so = nn.Conv2d(mid_channels, 1, 1)#SAR->OPT
        # Alignment layer for feature injection
        self.conv_sar_align = nn.Conv2d(channels, channels, 1)

        self.conv_opt_q = nn.Conv2d(channels, mid_channels, 1)
        self.conv_gate_os = nn.Conv2d(mid_channels, 1, 1)
        # Alignment layer for feature injection
        self.conv_opt_align = nn.Conv2d(channels, channels, 1)

        self.sigmoid = nn.Sigmoid()
        self._init_weights()

    def _init_weights(self):
        nn.init.constant_(self.conv_gate_so.weight, 0)
        nn.init.constant_(self.conv_gate_so.bias, 0)
        nn.init.constant_(self.conv_gate_os.weight, 0)
        nn.init.constant_(self.conv_gate_os.bias, 0)

    def forward(self, opt, sar):
        sar_feat = self.conv_sar_q(sar)
        gate_so = self.sigmoid(self.conv_gate_so(F.relu(sar_feat)))
        sar_aligned = self.conv_sar_align(sar)
        opt_out = sar_aligned * gate_so + opt

        opt_feat = self.conv_opt_q(opt)
        gate_os = self.sigmoid(self.conv_gate_os(F.relu(opt_feat)))
        opt_aligned = self.conv_opt_align(opt)
        sar_out = opt_aligned * gate_os + sar

        return opt_out, sar_out, gate_so, gate_os


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class CBAM(nn.Module):
    def __init__(self, planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        out = x * self.ca(x)
        result = out * self.sa(out)
        return result


class Attention(nn.Module):
    def __init__(self, hidden_size, num_heads, attention_dropout_rate, vis):
        super(Attention, self).__init__()
        self.vis = vis
        self.num_attention_heads = num_heads
        self.attention_head_size = int(hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)
        self.out = nn.Linear(hidden_size, hidden_size)

        self.attn_dropout = nn.Dropout(attention_dropout_rate)
        self.proj_dropout = nn.Dropout(attention_dropout_rate)

        self.softmax = nn.Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (
            self.num_attention_heads,
            self.attention_head_size,
        )
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)
        weights = attention_probs if self.vis else None

        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)

        return attention_output, weights


class Mlp(nn.Module):
    def __init__(self, hidden_size, mlp_dim, dropout_rate):
        super(Mlp, self).__init__()
        self.fc1 = nn.Linear(hidden_size, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, hidden_size)
        self.act_fn = nn.GELU()
        self.dropout = nn.Dropout(dropout_rate)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class Embeddings(nn.Module):
    def __init__(
        self,
        img_size,
        patch_size,
        in_channels,
        hidden_size,
        dropout_rate,
        hybrid=True,
    ):
        super(Embeddings, self).__init__()
        self.hybrid = hybrid
        img_size = _pair(img_size)

        if hybrid:
            # Stride of 16 for ResNet34 with dilation
            patch_size_val = (1, 1)
            n_patches = (img_size[0] // 16) * (img_size[1] // 16)
            self.hybrid_model = ResNetEncoder(in_channels=in_channels)
            in_channels = 512  # ResNet34 layer4 channels
        else:
            patch_size_val = _pair(patch_size)
            n_patches = (img_size[0] // patch_size_val[0]) * (img_size[1] // patch_size_val[1])
            self.hybrid_model = None

        self.patch_embeddings = nn.Conv2d(
            in_channels=in_channels,
            out_channels=hidden_size,
            kernel_size=patch_size_val,
            stride=patch_size_val,
        )
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patches, hidden_size))
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x, precomputed_feature=None):
        if self.hybrid and precomputed_feature is None:
            x, features = self.hybrid_model(x)
        elif precomputed_feature is not None:
            # Use precomputed feature from Interactive Encoder
            x = precomputed_feature
            features = None  # Not used here as they are handled in Model
        else:
            features = None
        x = self.patch_embeddings(x)
        x = x.flatten(2)
        x = x.transpose(-1, -2)
        embeddings = x + self.position_embeddings
        embeddings = self.dropout(embeddings)
        return embeddings, features


class Block(nn.Module):
    def __init__(
        self,
        hidden_size,
        mlp_dim,
        num_heads,
        dropout_rate,
        attention_dropout_rate,
        vis,
    ):
        super(Block, self).__init__()
        self.hidden_size = hidden_size
        self.attention_norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.ffn_norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.ffn = Mlp(hidden_size, mlp_dim, dropout_rate)
        self.attn = Attention(hidden_size, num_heads, attention_dropout_rate, vis)

    def forward(self, x):
        hx = x
        x = self.attention_norm(x)
        x, weights = self.attn(x)
        x = x + hx

        hx = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = x + hx
        return x, weights

    def load_from(self, weights, n_block):
        ROOT = f"Transformer/encoderblock_{n_block}"
        ATTENTION_Q = "MultiHeadDotProductAttention_1/query"
        ATTENTION_K = "MultiHeadDotProductAttention_1/key"
        ATTENTION_V = "MultiHeadDotProductAttention_1/value"
        ATTENTION_OUT = "MultiHeadDotProductAttention_1/out"
        FC_0 = "MlpBlock_3/Dense_0"
        FC_1 = "MlpBlock_3/Dense_1"
        ATTENTION_NORM = "LayerNorm_0"
        MLP_NORM = "LayerNorm_2"
        with torch.no_grad():
            query_weight = np2th(weights[pjoin(ROOT, ATTENTION_Q, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            key_weight = np2th(weights[pjoin(ROOT, ATTENTION_K, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            value_weight = np2th(weights[pjoin(ROOT, ATTENTION_V, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            out_weight = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "kernel")]).view(self.hidden_size, self.hidden_size).t()

            query_bias = np2th(weights[pjoin(ROOT, ATTENTION_Q, "bias")]).view(-1)
            key_bias = np2th(weights[pjoin(ROOT, ATTENTION_K, "bias")]).view(-1)
            value_bias = np2th(weights[pjoin(ROOT, ATTENTION_V, "bias")]).view(-1)
            out_bias = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "bias")]).view(-1)

            self.attn.query.weight.copy_(query_weight)
            self.attn.key.weight.copy_(key_weight)
            self.attn.value.weight.copy_(value_weight)
            self.attn.out.weight.copy_(out_weight)
            self.attn.query.bias.copy_(query_bias)
            self.attn.key.bias.copy_(key_bias)
            self.attn.value.bias.copy_(value_bias)
            self.attn.out.bias.copy_(out_bias)

            mlp_weight_0 = np2th(weights[pjoin(ROOT, FC_0, "kernel")]).t()
            mlp_weight_1 = np2th(weights[pjoin(ROOT, FC_1, "kernel")]).t()
            mlp_bias_0 = np2th(weights[pjoin(ROOT, FC_0, "bias")]).t()
            mlp_bias_1 = np2th(weights[pjoin(ROOT, FC_1, "bias")]).t()

            self.ffn.fc1.weight.copy_(mlp_weight_0)
            self.ffn.fc2.weight.copy_(mlp_weight_1)
            self.ffn.fc1.bias.copy_(mlp_bias_0)
            self.ffn.fc2.bias.copy_(mlp_bias_1)

            self.attention_norm.weight.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "scale")]))
            self.attention_norm.bias.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "bias")]))
            self.ffn_norm.weight.copy_(np2th(weights[pjoin(ROOT, MLP_NORM, "scale")]))
            self.ffn_norm.bias.copy_(np2th(weights[pjoin(ROOT, MLP_NORM, "bias")]))


class Encoder(nn.Module):
    def __init__(
        self,
        num_layers,
        hidden_size,
        mlp_dim,
        num_heads,
        dropout_rate,
        attention_dropout_rate,
        vis,
    ):
        super(Encoder, self).__init__()
        self.vis = vis
        self.layer = nn.ModuleList()
        self.encoder_norm = nn.LayerNorm(hidden_size, eps=1e-6)
        for i in range(num_layers):
            layer = Block(
                hidden_size,
                mlp_dim,
                num_heads,
                dropout_rate,
                attention_dropout_rate,
                vis,
            )
            self.layer.append(copy.deepcopy(layer))

    def forward(self, hidden_states):
        attn_weights = []
        for layer_block in self.layer:
            hidden_states, weights = layer_block(hidden_states)
            if self.vis:
                attn_weights.append(weights)
        encoded = self.encoder_norm(hidden_states)
        return encoded, attn_weights


class Transformer(nn.Module):
    def __init__(
        self,
        img_size,
        patch_size,
        in_channels,
        hidden_size,
        mlp_dim,
        num_heads,
        num_layers,
        dropout_rate,
        attention_dropout_rate,
        vis,
        hybrid,
    ):
        super(Transformer, self).__init__()
        self.embeddings = Embeddings(
            img_size,
            patch_size,
            in_channels,
            hidden_size,
            dropout_rate,
            hybrid,
        )
        self.encoder = Encoder(
            num_layers,
            hidden_size,
            mlp_dim,
            num_heads,
            dropout_rate,
            attention_dropout_rate,
            vis,
        )

    def forward(self, input_ids, precomputed_feature=None):
        embedding_output, features = self.embeddings(input_ids, precomputed_feature)
        encoded, attn_weights = self.encoder(embedding_output)
        return encoded, attn_weights, features


class Conv2dReLU(nn.Sequential):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        padding=0,
        stride=1,
        use_batchnorm=True,
    ):
        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=not (use_batchnorm),
        )
        relu = nn.ReLU(inplace=True)

        bn = nn.BatchNorm2d(out_channels)

        super(Conv2dReLU, self).__init__(conv, bn, relu)


class DecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        skip_channels=0,
        use_batchnorm=True,
        scale_factor=2,
    ):
        super().__init__()
        self.conv1 = Conv2dReLU(
            in_channels + skip_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        self.conv2 = Conv2dReLU(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )

        self.cbam = CBAM(out_channels)

        if scale_factor > 1:
            self.up = nn.UpsamplingBilinear2d(scale_factor=scale_factor)
        else:
            self.up = nn.Identity()

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.cbam(x)
        return x


class SegmentationHead(nn.Sequential):#所以这个分割直接就是卷积加上双线性上采样
    def __init__(self, in_channels, out_channels, kernel_size=3, upsampling=1):
        conv2d = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        upsampling = nn.UpsamplingBilinear2d(scale_factor=upsampling) if upsampling > 1 else nn.Identity()
        super().__init__(conv2d, upsampling)


class BoundaryHead(nn.Sequential):
    def __init__(self, in_channels, out_channels=1, kernel_size=3, upsampling=1):
        conv2d = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        #等下这是在干嘛
        upsampling = nn.UpsamplingBilinear2d(scale_factor=upsampling) if upsampling > 1 else nn.Identity()
        super().__init__(conv2d, upsampling)

class ConvBlock(nn.Module):
    """
    Basic convolutional block: Conv2d → BatchNorm → ReLU
    Used for non-residual operations
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class DecoderCup(nn.Module):
    def __init__(
        self,
        hidden_size,
        decoder_channels,
        n_skip,
        skip_channels,
        scale_factors=[2, 2, 2, 2],
    ):
        super(DecoderCup, self).__init__()
        self.hidden_size = hidden_size
        self.decoder_channels = decoder_channels
        self.n_skip = n_skip
        self.skip_channels = skip_channels

        head_channels = 512
        self.conv_more = Conv2dReLU(
            hidden_size,
            head_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=True,
        )

        in_channels = [head_channels] + list(decoder_channels[:-1])
        out_channels = decoder_channels

        if n_skip != 0:
            skip_channels = skip_channels
            for i in range(4 - n_skip):
                skip_channels[3 - i] = 0
        else:
            skip_channels = [0, 0, 0, 0]

        blocks = [DecoderBlock(in_ch, out_ch, sk_ch, scale_factor=sf) for in_ch, out_ch, sk_ch, sf in zip(in_channels, out_channels, skip_channels, scale_factors)]
        self.blocks = nn.ModuleList(blocks)

    def forward(self, hidden_states, features=None):
        B, n_patch, hidden = hidden_states.size()
        h, w = int(np.sqrt(n_patch)), int(np.sqrt(n_patch))
        x = hidden_states.permute(0, 2, 1)
        x = x.contiguous().view(B, hidden, h, w)
        x = self.conv_more(x)
        for i, decoder_block in enumerate(self.blocks):
            if features is not None:
                skip = features[i] if (i < self.n_skip) else None
            else:
                skip = None
            x = decoder_block(x, skip=skip)
        return x
class CUSModule(nn.Module):
    """
    CUS (Conv + UpSampling) Module
    Conv followed by bilinear upsampling for multi-scale feature fusion
    """
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super(CUSModule, self).__init__()
        self.conv = ConvBlock(in_channels, out_channels)
        self.upsample = nn.Upsample(
            scale_factor=scale_factor, 
            mode='bilinear', 
            align_corners=True
        )
    
    def forward(self, x):
        x = self.conv(x)
        x = self.upsample(x)
        return x
class EncoderBlock(nn.Module):
    """
    Encoder block: ConvBlock followed by Max Pooling
    """
    def __init__(self, in_channels, out_channels):
        super(EncoderBlock, self).__init__()
        self.conv = ConvBlock(in_channels, out_channels)
        self.pool = nn.MaxPool2d(2, 2)
    
    def forward(self, x):
        features = self.conv(x)
        pooled = self.pool(features)
        return features, pooled

class SuperResolutionMapping(nn.Module):
    """
    Super-Resolution Water Body Mapping Module
    
    Paper description:
    "This process utilizes a multilevel feature fusion CNN model, employing 
    an encoder-decoder module as its backbone. The encoder initiates with a 
    convolutional layer followed by five blocks, each followed by a max pooling 
    layer... A module that combines spatial and channel attention follows the 
    last convolutional block... The decoder, consisting of four convolutional 
    blocks with transpose convolution for upsampling... The decoder's output 
    feature maps are integrated through convolutional layers and upsampling 
    units to leverage multiscale features effectively."
    """
    def __init__(self, in_channels=1, base_channels=64, scale_factor=4):
        super(SuperResolutionMapping, self).__init__()
        self.scale_factor = scale_factor
        
        # Initial upsampling to target resolution
        self.initial_upsample = nn.Upsample(
            scale_factor=scale_factor, 
            mode='bilinear', 
            align_corners=True
        )
        
        # Encoder: "convolutional layer followed by five blocks"
        self.conv_in = ConvBlock(in_channels, base_channels)
        self.enc1 = EncoderBlock(base_channels, base_channels * 2)
        self.enc2 = EncoderBlock(base_channels * 2, base_channels * 4)
        self.enc3 = EncoderBlock(base_channels * 4, base_channels * 8)
        self.enc4 = EncoderBlock(base_channels * 8, base_channels * 16)
        
        # Bottleneck with attention
        self.bottleneck = ConvBlock(base_channels * 16, base_channels * 16)
        self.attention = CBAM(base_channels * 16)#打个标记，应该能用
        
        # Decoder: "four convolutional blocks with transpose convolution"
        # 显式指定每个解码块的 skip_channels，使 concat 后通道数与卷积权重匹配
        self.dec1 = DecoderBlock(base_channels * 16, base_channels * 8, skip_channels=base_channels * 8)
        self.skip1_adjust = nn.Conv2d(base_channels * 16, base_channels * 8, kernel_size=1)

        self.dec2 = DecoderBlock(base_channels * 8, base_channels * 4, skip_channels=base_channels * 4)
        self.skip2_adjust = nn.Conv2d(base_channels * 8, base_channels * 4, kernel_size=1)

        self.dec3 = DecoderBlock(base_channels * 4, base_channels * 2, skip_channels=base_channels * 2)
        self.skip3_adjust = nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=1)

        self.dec4 = DecoderBlock(base_channels * 2, base_channels, skip_channels=base_channels)
        self.skip4_adjust = nn.Conv2d(base_channels * 2, base_channels, kernel_size=1)
        
        # Multi-scale fusion: "convolutional layers and upsampling units"
        self.cus1 = CUSModule(base_channels * 8, base_channels, scale_factor=8)
        self.cus2 = CUSModule(base_channels * 4, base_channels, scale_factor=4)
        self.cus3 = CUSModule(base_channels * 2, base_channels, scale_factor=2)
        
        # Final fusion and classification
        self.fusion_conv = ConvBlock(base_channels * 4, base_channels)
        self.final_conv = nn.Conv2d(base_channels, 2, kernel_size=1)
    
    def forward(self, fraction):
        """
        Forward pass for super-resolution mapping
        
        Args:
            fraction: Water fraction map [B, 1, H, W]
        
        Returns:
            Water map logits [B, 2, H*scale, W*scale]
        """
        # Upsample fraction to target resolution
        x = self.initial_upsample(fraction)
        
        # Encoder path
        x = self.conv_in(x)
        skip1, x = self.enc1(x)
        skip2, x = self.enc2(x)
        skip3, x = self.enc3(x)
        skip4, x = self.enc4(x)
        
        # Bottleneck with attention
        x = self.bottleneck(x)
        x = self.attention(x)
        
        # Decoder path with skip connections
        x = self.dec1(x, self.skip1_adjust(skip4))
        dec1_out = x

        x = self.dec2(x, self.skip2_adjust(skip3))
        dec2_out = x

        x = self.dec3(x, self.skip3_adjust(skip2))
        dec3_out = x

        x = self.dec4(x, self.skip4_adjust(skip1))
        dec4_out = x
        
        # Multi-scale feature fusion
        ms1 = self.cus1(dec1_out)
        ms2 = self.cus2(dec2_out)
        ms3 = self.cus3(dec3_out)
        ms4 = dec4_out
        
        # Concatenate multi-scale features
        multi_scale = torch.cat([ms1, ms2, ms3, ms4], dim=1)
        
        # Final fusion and classification
        fused = self.fusion_conv(multi_scale)
        output = self.final_conv(fused)
        
        return output
class Model(nn.Module):
    def __init__(
        self,
        img_size=256,
        num_classes=2,
        zero_head=False,
        vis=False,
        optical_channels=4,
        sar_channels=2,
        patch_size=16,
        hidden_size=768,#原来是384
        mlp_dim=3072,#1536,
        num_heads=12,#6,
        num_layers=12,
        dropout_rate=0.2,
        attention_dropout_rate=0.0,
        decoder_channels=(256, 128, 64, 16),
        skip_channels=[256, 128, 64, 0],
        n_skip=3,
        classifier="seg",
        hybrid=True,
    ):
        super(Model, self).__init__()
        self.num_classes = num_classes
        self.zero_head = zero_head
        self.classifier = classifier
        self.hidden_size = hidden_size
        self.dropout_rate = dropout_rate
        self.attention_dropout_rate = attention_dropout_rate

        self.sar_encoder = ResNetEncoder(in_channels=sar_channels)
        self.sar_backbone = self.sar_encoder.encoder

        self.transformer = Transformer(
            img_size,
            patch_size,
            optical_channels,
            hidden_size,
            mlp_dim,
            num_heads,
            num_layers,
            dropout_rate,
            attention_dropout_rate,
            vis,
            hybrid,
        )
        self.opt_backbone = self.transformer.embeddings.hybrid_model.encoder

        self.bridge1 = CrossModalBridge(64)
        self.bridge2 = CrossModalBridge(128)
        self.bridge3 = CrossModalBridge(256)

        self.fusion1 = SEFusion(64)
        self.fusion2 = SEFusion(128)
        self.fusion3 = SEFusion(256)

        self.decoder = DecoderCup(
            hidden_size,
            decoder_channels,
            n_skip,
            skip_channels,
            scale_factors=[1, 2, 2, 2],
        )
        self.segmentation_head = SegmentationHead(
            in_channels=decoder_channels[-1],
            out_channels=1,#num_classes,标记，这里改了
            kernel_size=3,
            upsampling=2,
        )
        self.boundary_head = BoundaryHead(
            in_channels=decoder_channels[-1],
            out_channels=1,
            kernel_size=3,
            upsampling=2,
        )
        self.srm=SuperResolutionMapping(
            in_channels=1,
            base_channels=64,
            scale_factor=4,
        )

    def forward_resnet_stage(self, x, backbone, stage_idx):
        if stage_idx == 0:
            x = backbone.conv1(x)
            x = backbone.bn1(x)
            x = backbone.relu(x)
            return x
        elif stage_idx == 1:
            x = backbone.maxpool(x)
            x = backbone.layer1(x)
        elif stage_idx == 2:
            x = backbone.layer2(x)
        elif stage_idx == 3:
            x = backbone.layer3(x)
        elif stage_idx == 4:
            x = backbone.layer4(x)
        return x

    def forward(
        self,
        opt,
        sar,
        return_stats=False,
        return_viz=False,
    ):
        # 1. Stage 0: Conv1
        sar_0 = self.forward_resnet_stage(sar, self.sar_backbone, 0)
        opt_0 = self.forward_resnet_stage(opt, self.opt_backbone, 0)

        sar_feat_list = [sar_0]
        opt_feat_list = [opt_0]

        # 2. Stage 1: MaxPool + Layer1
        sar_1 = self.forward_resnet_stage(sar_0, self.sar_backbone, 1)
        opt_1 = self.forward_resnet_stage(opt_0, self.opt_backbone, 1)

        # Bridge 1 (64ch)
        opt_1, sar_1, g_so1, g_os1 = self.bridge1(opt_1, sar_1)

        sar_feat_list.append(sar_1)
        opt_feat_list.append(opt_1)

        # 3. Stage 2: Layer2
        sar_2 = self.forward_resnet_stage(sar_1, self.sar_backbone, 2)
        opt_2 = self.forward_resnet_stage(opt_1, self.opt_backbone, 2)

        # Bridge 2 (128ch)
        opt_2, sar_2, g_so2, g_os2 = self.bridge2(opt_2, sar_2)

        sar_feat_list.append(sar_2)
        opt_feat_list.append(opt_2)

        # 4. Stage 3: Layer3
        sar_3 = self.forward_resnet_stage(sar_2, self.sar_backbone, 3)
        opt_3 = self.forward_resnet_stage(opt_2, self.opt_backbone, 3)

        # Bridge 3 (256ch)
        opt_3, sar_3, g_so3, g_os3 = self.bridge3(opt_3, sar_3)

        sar_feat_list.append(sar_3)
        opt_feat_list.append(opt_3)

        # 5. Stage 4: Layer4
        opt_4 = self.forward_resnet_stage(opt_3, self.opt_backbone, 4)

        # Input to Transformer (using precomputed opt_4)
        x, attn_weights, _ = self.transformer(opt, precomputed_feature=opt_4)

        fused_features = []

        # Fusion Part
        f3, s3 = self.fusion3(opt_feat_list[3], sar_feat_list[3])
        fused_features.append(f3)

        f2, s2 = self.fusion2(opt_feat_list[2], sar_feat_list[2])
        fused_features.append(f2)

        f1, s1 = self.fusion1(opt_feat_list[1], sar_feat_list[1])
        fused_features.append(f1)

        fused_features.append(opt_feat_list[0])

        # Decoder Part
        x = self.decoder(x, fused_features)
        #在这加超分映射还是在下面
        logits = self.segmentation_head(x)
        boundary_logits = self.boundary_head(x)#双线性上采样
        #由这里再做超分映射，这里存疑  需要向师兄确认能不能直接加这个，如果通过修改损失函数变更监督信号的话
        fraction = (1 + torch.tanh(logits)) / 2  # 激活函数按论文改为 [1 + tanh(·)] / 2  原来是torch.sigmoid(logits)
        water_map=self.srm(fraction)
        stats = {}
        if return_stats:
            # Encoder Output
            stats["Encoder/opt_emb_mean"] = opt_feat_list[3].abs().mean()
            stats["Encoder/opt_emb_std"] = opt_feat_list[3].abs().std()
            stats["Encoder/opt_emb_raw"] = opt_feat_list[3].abs()

            stats["Encoder/sar_emb_mean"] = sar_feat_list[3].abs().mean()
            stats["Encoder/sar_emb_std"] = sar_feat_list[3].abs().std()
            stats["Encoder/sar_emb_raw"] = sar_feat_list[3].abs()

            # Bridge Gates Stats
            stats["CMB/gate_so1"] = g_so1.mean()
            stats["CMB/gate_so1_std"] = g_so1.std()
            stats["CMB/gate_so1_raw"] = g_so1

            stats["CMB/gate_os1"] = g_os1.mean()
            stats["CMB/gate_os1_std"] = g_os1.std()
            stats["CMB/gate_os1_raw"] = g_os1

            stats["CMB/gate_so2"] = g_so2.mean()
            stats["CMB/gate_so2_std"] = g_so2.std()
            stats["CMB/gate_so2_raw"] = g_so2

            stats["CMB/gate_os2"] = g_os2.mean()
            stats["CMB/gate_os2_std"] = g_os2.std()
            stats["CMB/gate_os2_raw"] = g_os2

            stats["CMB/gate_so3"] = g_so3.mean()
            stats["CMB/gate_so3_std"] = g_so3.std()
            stats["CMB/gate_so3_raw"] = g_so3

            stats["CMB/gate_os3"] = g_os3.mean()
            stats["CMB/gate_os3_std"] = g_os3.std()
            stats["CMB/gate_os3_raw"] = g_os3

            # SEFusion Stats
            stats["Fusion/layer3_weight_mean"] = s3["fusion_weight_mean"]
            stats["Fusion/layer3_weight_std"] = s3["fusion_weight_std"]
            stats["Fusion/layer3_weight_raw"] = s3["fusion_weight_raw"]

            stats["Fusion/layer2_weight_mean"] = s2["fusion_weight_mean"]
            stats["Fusion/layer2_weight_std"] = s2["fusion_weight_std"]
            stats["Fusion/layer2_weight_raw"] = s2["fusion_weight_raw"]

            stats["Fusion/layer1_weight_mean"] = s1["fusion_weight_mean"]
            stats["Fusion/layer1_weight_std"] = s1["fusion_weight_std"]
            stats["Fusion/layer1_weight_raw"] = s1["fusion_weight_raw"]

            stats["Fusion/corr_opt"] = torch.nn.functional.cosine_similarity(
                f3.view(f3.size(0), -1),
                opt_feat_list[3].view(f3.size(0), -1),
            ).mean()
            stats["Fusion/corr_sar"] = torch.nn.functional.cosine_similarity(
                f3.view(f3.size(0), -1),
                sar_feat_list[3].view(f3.size(0), -1),
            ).mean()

            # Attention Stats
            stats["Attention/entropy"] = 0.0
            if attn_weights:
                last_attn = attn_weights[-1]
                entropy = -(last_attn * torch.log(last_attn + 1e-9)).sum(dim=-1).mean()
                stats["Attention/entropy"] = entropy

        if return_viz:
            viz_data = {
                "Attention/weights": attn_weights,
                "Bridge/Gates": {
                    "so1": g_so1,
                    "os1": g_os1,
                    "so2": g_so2,
                    "os2": g_os2,
                    "so3": g_so3,
                    "os3": g_os3,
                },
                "Fusion/weights": {"s3": s3, "s2": s2, "s1": s1},
                "opt_features": opt_feat_list,
                "sar_features": sar_feat_list,
            }
        else:
            viz_data = None

        return logits, boundary_logits, water_map, viz_data #

    def load_weight(self, weights_path_resnet, weights_path_vit):
        if weights_path_resnet and os.path.exists(weights_path_resnet):
            logger.info(f"Loading ResNet weights from {weights_path_resnet}")
            pass
        else:
            logger.info("ResNet weights loaded from torchvision (default ImageNet)")

        if weights_path_vit:
            self.load_from(np.load(weights_path_vit))

    def load_from(self, weights):
        with torch.no_grad():
            res_weight = weights
            # Load patch_embeddings only if shapes match (Standard ViT vs Hybrid mismatch)
            pe_weight = np2th(weights["embedding/kernel"], conv=True)
            pe_bias = np2th(weights["embedding/bias"])

            if self.transformer.embeddings.patch_embeddings.weight.shape == pe_weight.shape:
                self.transformer.embeddings.patch_embeddings.weight.copy_(pe_weight)
                self.transformer.embeddings.patch_embeddings.bias.copy_(pe_bias)
            else:
                logger.warning(f"Skipping patch_embeddings loading: Model shape {self.transformer.embeddings.patch_embeddings.weight.shape} != Checkpoint shape {pe_weight.shape}")

            self.transformer.encoder.encoder_norm.weight.copy_(np2th(weights["Transformer/encoder_norm/scale"]))
            self.transformer.encoder.encoder_norm.bias.copy_(np2th(weights["Transformer/encoder_norm/bias"]))

            posemb = np2th(weights["Transformer/posembed_input/pos_embedding"])

            posemb_new = self.transformer.embeddings.position_embeddings
            if posemb.size() == posemb_new.size():
                self.transformer.embeddings.position_embeddings.copy_(posemb)
            elif posemb.size()[1] - 1 == posemb_new.size()[1]:
                posemb = posemb[:, 1:]
                self.transformer.embeddings.position_embeddings.copy_(posemb)
            else:
                logger.info("load_pretrained: resized variant: %s to %s" % (posemb.size(), posemb_new.size()))
                ntok_new = posemb_new.size(1)
                if self.classifier == "seg":
                    _, posemb_grid = posemb[:, :1], posemb[0, 1:]
                gs_old = int(np.sqrt(len(posemb_grid)))
                gs_new = int(np.sqrt(ntok_new))
                print("load_pretrained: grid-size from %s to %s" % (gs_old, gs_new))
                posemb_grid = posemb_grid.reshape(gs_old, gs_old, -1)
                zoom = (gs_new / gs_old, gs_new / gs_old, 1)
                posemb_grid = ndimage.zoom(posemb_grid, zoom, order=1)
                posemb_grid = posemb_grid.reshape(1, gs_new * gs_new, -1)
                posemb = posemb_grid
                self.transformer.embeddings.position_embeddings.copy_(np2th(posemb))

            for bname, block in self.transformer.encoder.named_children():
                for uname, unit in block.named_children():
                    unit.load_from(weights, n_block=uname)

            if self.transformer.embeddings.hybrid:
                if "conv_root/kernel" in res_weight:
                    ws = res_weight["conv_root/kernel"]
                    self.transformer.embeddings.hybrid_model.root.conv.weight.copy_(np2th(ws, conv=True))
                    ws = np.expand_dims(np.mean(ws, axis=2), axis=2)
                    self.transformer.embeddings.hybrid_model.rootd.conv.weight.copy_(np2th(ws, conv=True))
                    gn_weight = np2th(res_weight["gn_root/scale"]).view(-1)
                    gn_bias = np2th(res_weight["gn_root/bias"]).view(-1)
                    self.transformer.embeddings.hybrid_model.root.gn.weight.copy_(gn_weight)
                    self.transformer.embeddings.hybrid_model.root.gn.bias.copy_(gn_bias)
                    self.transformer.embeddings.hybrid_model.rootd.gn.weight.copy_(gn_weight)
                    self.transformer.embeddings.hybrid_model.rootd.gn.bias.copy_(gn_bias)

                    for (
                        bname,
                        block,
                    ) in self.transformer.embeddings.hybrid_model.body.named_children():
                        for uname, unit in block.named_children():
                            unit.load_from(res_weight, n_block=bname, n_unit=uname)
                    for (
                        bname,
                        block,
                    ) in self.transformer.embeddings.hybrid_model.bodyd.named_children():
                        for uname, unit in block.named_children():
                            unit.load_from(res_weight, n_block=bname, n_unit=uname)
                else:
                    logger.info("Skipping hybrid backbone weights loading: 'conv_root/kernel' not found in checkpoint.")
            print("Load pretrained done.")


if __name__ == "__main__":
    import time
    from thop import profile

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Model(num_classes=1, optical_channels=4, sar_channels=2).to(device)
    if config.get("weights_path_vit"):
        vit_config_path = config["weights_path_vit"]
        if os.path.isabs(vit_config_path):
            weights_path = vit_config_path
        else:
            hub_dir = torch.hub.get_dir()
            weights_path = os.path.join(hub_dir, "checkpoints", vit_config_path)

        if not os.path.exists(weights_path):
            logging.info(f"ViT weights not found at {weights_path}, attempting to download...")
            try:
                # Generic URL for ViT-B/16 (ImageNet-21k)
                url = "https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz"
                import wget

                os.makedirs(os.path.dirname(weights_path), exist_ok=True)
                wget.download(url, weights_path)
                logging.info(f"\nDownloaded weights to {weights_path}")
            except Exception as e:
                logging.warning(f"Failed to download ViT weights: {e}. Training will proceed from scratch.")

        if os.path.exists(weights_path):
            model.load_weight(config.get("weights_path_resnet"), weights_path)
    model.eval()
    opt_input = torch.randn(1, 4, 256, 256).to(device)
    sar_input = torch.randn(1, 2, 256, 256).to(device)

    macs, params = profile(model, inputs=(opt_input, sar_input), verbose=False)
    flops = macs * 2
    print(f"{'Theoretical':<20} | {'Metric':<15} | {'Value':<15}")
    print("-" * 60)
    print(f"{'':<20} | {'Params (M)':<15} | {params / 1e6:.2f}")
    print(f"{'':<20} | {'FLOPs (G)':<15} | {flops / 1e9:.2f}")
    print(f"{'':<20} | {'MACs (G)':<15} | {macs / 1e9:.2f}")

    def estimate_memory_access(model, opt, sar):
        total_mem_rw = 0

        def hook(module, input, output):
            nonlocal total_mem_rw
            for i in input:
                if isinstance(i, torch.Tensor):
                    total_mem_rw += i.numel() * i.element_size()
            if isinstance(output, torch.Tensor):
                total_mem_rw += output.numel() * output.element_size()
            for p in module.parameters():
                total_mem_rw += p.numel() * p.element_size()

        hooks = []
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.LayerNorm)):
                hooks.append(m.register_forward_hook(hook))

        with torch.no_grad():
            model(opt, sar)

        for h in hooks:
            h.remove()

        return total_mem_rw

    model = Model(num_classes=1, optical_channels=4, sar_channels=2).to(device)
    mem_rw_bytes = estimate_memory_access(model, opt_input, sar_input)
    print("-" * 60)
    print(f"{'Hardware':<20} | {'Mem Access (MB)':<15} | {mem_rw_bytes / 1e6:.2f}")

    for _ in range(10):
        _ = model(opt_input, sar_input)
    runs = 50
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(runs):
            _ = model(opt_input, sar_input)
        end.record()
        torch.cuda.synchronize()
        avg_latency_ms = start.elapsed_time(end) / runs
    else:
        t0 = time.time()
        for _ in range(runs):
            _ = model(opt_input, sar_input)
        avg_latency_ms = (time.time() - t0) * 1000 / runs

    print("-" * 60)
    print(f"{'Speed (B=1)':<20} | {'Latency (ms)':<15} | {avg_latency_ms:.2f}")

    batch_size_throughput = 4
    opt_batch = torch.randn(batch_size_throughput, 4, 256, 256).to(device)
    sar_batch = torch.randn(batch_size_throughput, 2, 256, 256).to(device)
    runs_throughput = 20
    for _ in range(5):
        _ = model(opt_batch, sar_batch)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(runs_throughput):
            _ = model(opt_batch, sar_batch)
        torch.cuda.synchronize()
        total_time = time.time() - start
    else:
        start = time.time()
        for _ in range(runs_throughput):
            _ = model(opt_batch, sar_batch)
        total_time = time.time() - start

    fps = (runs_throughput * batch_size_throughput) / total_time
    gsd_m = 10
    area_per_img_km2 = (256 * gsd_m / 1000) ** 2
    throughput_km2_s = fps * area_per_img_km2

    print("-" * 60)
    print(f"{'Throughput':<20} | {'FPS (img/s)':<15} | {fps:.2f}")
    print(f"{f'(B={batch_size_throughput})':<20} | {'Area (km²/s)':<15} | {throughput_km2_s:.2f}")
    print("=" * 60)
