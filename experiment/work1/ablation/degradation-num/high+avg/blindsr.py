# --coding:utf-8--
import torch
from torch import nn
import model.common as common
import torch.nn.functional as F
from moco.builder_blind import MoCo
import cv2
import numpy as np
from model.module_util import Mask_s

def make_model(args):
    return BlindSR(args)


class FeatureExtractor(nn.Module):
    def __init__(self, hidden_dim=64):
        super(FeatureExtractor, self).__init__()
        self.hidden_dim = hidden_dim

        # 注意力模块
        self.attention = AttentionModule(hidden_dim)

        # 特征过滤模块
        self.filter = FilterModule(hidden_dim)

        self.conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1)

    def forward(self, x, degradation, clean_fea):
        fea1 = self.filter(x, degradation)
        fea2 = self.attention(fea1, clean_fea)
        fea3 = self.conv(fea2)

        return fea3


class AttentionModule(nn.Module):
    def __init__(self, dim):
        super(AttentionModule, self).__init__()
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1),
            nn.Sigmoid()
        )
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim * 2, dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x, clean_fea):
        # 拼接特征和退化表示
        concat = torch.cat([x, clean_fea], dim=1)

        # 空间注意力
        spatial_weight = self.spatial_attn(concat)

        # 通道注意力
        channel_weight = self.channel_attn(concat)

        # 加权特征
        out = x * spatial_weight + x * \
              channel_weight
        return out


class FilterModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.filter_weight = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x, degradation):
        # 计算过滤权重
        B, C = degradation.shape
        degradation = degradation.view(B, C, 1, 1).expand_as(x)
        concat = torch.cat([x, degradation], dim=1)
        weight = self.filter_weight(concat)

        # 过滤特征
        out = x * weight
        return out


class DA_conv(nn.Module):
    def __init__(self, channels_in, channels_out, kernel_size, reduction):
        super(DA_conv, self).__init__()
        self.channels_out = channels_out
        self.channels_in = channels_in
        self.kernel_size = kernel_size
        self.kernel_1 = nn.Sequential(
            nn.Linear(64, 64, bias=False),
            nn.LeakyReLU(0.1, True),
            nn.Linear(64, 64 * self.kernel_size * self.kernel_size, bias=False)
        )
        self.kernel_2 = nn.Sequential(
            nn.Linear(64, 64, bias=False),
            nn.LeakyReLU(0.1, True),
            nn.Linear(64, 64 * self.kernel_size * self.kernel_size, bias=False)
        )
        self.conv = common.default_conv(channels_in, channels_out, 1)
        self.ca = CA_layer(channels_in, channels_out, reduction)
        self.conv_fuse = nn.Conv2d(channels_in, channels_in, 3, 1, 1)
        self.relu = nn.LeakyReLU(0.1, True)
        #self.mask = MaskPredictor(threshold=0.3)
        self.capture_intermediate = True
        self.out_1_brfore_conv = None
        self.out_1_after_conv = None
        self.out_2_before_conv = None
        self.out_2_after_conv = None
        self.out1_cache = None
    def forward(self, x, mask):
        '''
        :param x[0]: feature map: B * C * H * W
        :param x[1]: degradation representation: B * C
        '''
        b, c, h, w = x[0].size()
        #mask = self.mask(x[0])
        # branch 1
        kernel_1 = self.kernel_1(x[2]).view(-1, 1, self.kernel_size, self.kernel_size)
        '''
        if self.capture_intermediate:
            self.out_1_before_conv = x[0].detach().clone()
        '''
        out_1 = self.relu(F.conv2d(x[0].view(1, -1, h, w), kernel_1, groups=b * c, padding=(self.kernel_size - 1) // 2))
        '''
        if self.capture_intermediate:
            self.out_1_after_conv = out_1.detach().clone()
        '''
        out_1 = self.conv(out_1.view(b, -1, h, w))

        # branch 2
        '''
        kernel_2 = self.kernel_2(x[1]).view(-1, 1, self.kernel_size, self.kernel_size)
        out_2 = self.relu(F.conv2d(x[0].view(1, -1, h, w), kernel_2, groups=b * c, padding=(self.kernel_size - 1) // 2))
        out_2 = self.conv(out_2.view(b, -1, h, w))
        '''
        # branch 3
        #out = out_1 * mask + out_2
        out = out_1 * mask
        out = self.conv_fuse(out) + self.ca(x)
        return out


class CA_layer(nn.Module):
    def __init__(self, channels_in, channels_out, reduction):
        super(CA_layer, self).__init__()
        self.conv_du = nn.Sequential(
            nn.Conv2d(channels_in, channels_in // reduction, 1, 1, 0, bias=False),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(channels_in // reduction, channels_out, 1, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        '''
        :param x[0]: feature map: B * C * H * W
        :param x[1]: degradation representation: B * C
        '''

        att = self.conv_du(x[1][:, :, None, None])

        return x[0] * att


class DAB(nn.Module):
    def __init__(self, conv, n_feat, kernel_size, reduction):
        super(DAB, self).__init__()

        self.da_conv1 = DA_conv(n_feat, n_feat, kernel_size, reduction)
        self.da_conv2 = DA_conv(n_feat, n_feat, kernel_size, reduction)
        self.conv1 = conv(n_feat, n_feat, kernel_size)
        self.conv2 = conv(n_feat, n_feat, kernel_size)

        self.relu = nn.LeakyReLU(0.1, True)
        self.res_b = FeatureExtractor(hidden_dim=n_feat)

        self.mask = Mask_s(n_feat)
    def forward(self, x, mask):
        '''
        :param x[0]: feature map: B * C * H * W
        :param x[1]: degradation representation: B * C
        '''
        #mask = self.mask(x[0])
        out = self.relu(self.da_conv1(x, mask))
        out = self.relu(self.conv1(out))
        out = self.relu(self.da_conv2([out, x[1], x[2]], mask))
        out = self.conv2(out)
        out = self.res_b(x[0], x[1], out) + out

        return out


class DAG(nn.Module):
    def __init__(self, conv, n_feat, kernel_size, reduction, n_blocks):
        super(DAG, self).__init__()
        self.n_blocks = n_blocks
        modules_body = [
            DAB(conv, n_feat, kernel_size, reduction) \
            for _ in range(n_blocks)
        ]
        modules_body.append(conv(n_feat, n_feat, kernel_size))

        self.body = nn.Sequential(*modules_body)
        self.res_b = FeatureExtractor(hidden_dim=n_feat)
        self.mask = MaskPredictor(threshold=0.5, use_soft_mask=True)
    def forward(self, x):
        '''
        :param x[0]: feature map: B * C * H * W
        :param x[1]: degradation representation: B * C
        x[2]: emmb_low :B,C
        x[3]: emmb_high :B,C
        '''
        res = x[0]
        mask = self.mask(res.detach())
        for i in range(self.n_blocks):
            res = self.body[i]([res, x[1], x[2]], mask)
        res = self.body[-1](res)
        res = res + self.res_b(x[0], x[1], res)

        return res


class DASR(nn.Module):
    def __init__(self, args, conv=common.default_conv):
        super(DASR, self).__init__()

        self.n_groups = 5
        n_blocks = 5
        n_feats = 64
        kernel_size = 3
        reduction = 8
        scale = int(args.scale[0])

        # RGB mean for DIV2K
        rgb_mean = (0.4488, 0.4371, 0.4040)
        rgb_std = (1.0, 1.0, 1.0)
        self.sub_mean = common.MeanShift(255.0, rgb_mean, rgb_std)
        self.add_mean = common.MeanShift(255.0, rgb_mean, rgb_std, 1)

        # head module
        modules_head = [conv(3, n_feats, kernel_size)]
        self.head = nn.Sequential(*modules_head)

        # compress
        self.compress = nn.Sequential(
            nn.Linear(256, 64, bias=False),
            nn.LeakyReLU(0.1, True)
        )

        # body
        modules_body = [
            DAG(common.default_conv, n_feats, kernel_size, reduction, n_blocks) \
            for _ in range(self.n_groups)
        ]
        modules_body.append(conv(n_feats, n_feats, kernel_size))
        self.body = nn.Sequential(*modules_body)

        # tail
        modules_tail = [common.Upsampler(conv, scale, n_feats, act=False),
                        conv(n_feats, 3, kernel_size)]

        self.tail = nn.Sequential(*modules_tail)
        self.res_b = FeatureExtractor(hidden_dim=n_feats)

    def forward(self, x, k_v,emb_high):
        # k_v = self.compress(k_v)

        # sub mean
        x = self.sub_mean(x)

        # head
        x = self.head(x)

        # body
        res = x

        for i in range(self.n_groups):
            res = self.body[i]([res, k_v, emb_high])
        res = self.body[-1](res)
        res = res + self.res_b(x, k_v, res)

        # tail
        x = self.tail(res)

        # add mean
        x = self.add_mean(x)

        return x


class SpatialAttention(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.conv = nn.Conv2d(channel, 1, 3, padding=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 计算空间方差作为高频响应指标
        var_map = torch.var(x, dim=1, keepdim=True)

        # attn = self.conv(var_map)
        return x * self.sigmoid(var_map)


class MaskPredictor(nn.Module):
    def __init__(self, threshold=0.5, use_soft_mask=False):
        super(MaskPredictor, self).__init__()
        self.threshold = threshold
        self.use_soft_mask = use_soft_mask  # 是否使用软 mask

        # Sobel 算子卷积核 (可学习或固定)
        self.register_buffer('sobel_x', torch.tensor([
            [[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]
        ], dtype=torch.float32))

        self.register_buffer('sobel_y', torch.tensor([
            [[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]
        ], dtype=torch.float32))

        # 可选：添加 1x1 卷积融合多通道边缘信息
        self.edge_fusion = nn.Conv2d(2, 1, 1, bias=False)
        nn.init.constant_(self.edge_fusion.weight, 0.5)

    def forward(self, fea):
        """
        fea: [B, C, H, W] - 输入特征
        return: [B, 1, H, W] - mask
        """
        B, C, H, W = fea.shape

        # 1. 多通道转灰度（简单平均，也可学习权重）
        if C > 1:
            gray = torch.mean(fea, dim=1, keepdim=True)  # [B, 1, H, W]
        else:
            gray = fea

        # 2. Sobel 边缘检测（可微分）
        # 复制单通道到 3x3 卷积可处理的形式
        edge_x = F.conv2d(gray, self.sobel_x.expand(1, 1, 3, 3),
                          padding=1, stride=1)  # 水平梯度
        edge_y = F.conv2d(gray, self.sobel_y.expand(1, 1, 3, 3),
                          padding=1, stride=1)  # 垂直梯度

        # 3. 计算边缘幅度（梯度幅值）
        edge_mag = torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-6)  # [B, 1, H, W]

        # 可选：使用 1x1 卷积融合 xy 方向（替代 torch.sqrt，更灵活）
        # edge_mag = self.edge_fusion(torch.cat([torch.abs(edge_x), torch.abs(edge_y)], dim=1))
        # edge_mag = torch.relu(edge_mag)

        # 4. 归一化到 [0, 1]
        edge_min = edge_mag.min(dim=3, keepdim=True)[0].min(dim=2, keepdim=True)[0]
        edge_max = edge_mag.max(dim=3, keepdim=True)[0].max(dim=2, keepdim=True)[0]
        edge_norm = (edge_mag - edge_min) / (edge_max - edge_min + 1e-6)

        # 5. 生成 mask
        if self.use_soft_mask:
            # 软 mask：根据边缘强度加权（保留更多细节）
            mask = edge_norm
        else:
            # 硬 mask：阈值分割（与原始逻辑一致）
            mask = (edge_norm > self.threshold).float()

        return mask


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.E = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(64, 128),
            nn.LeakyReLU(0.1, True),
            nn.Linear(128, 256),
            nn.LeakyReLU(0.1, True),
            nn.Linear(256, 256),
        )
        self.mask_p = MaskPredictor(threshold=0.5, use_soft_mask=True)

    def forward(self, x):
        fea = self.E(x)
        b,c,h,w = fea.shape
        mask = self.mask_p(fea)
        #mask = torch.ones_like(fea[:,:1])
        #mask = (torch.rand_like(fea[:, :1]) < 0.3).float()
        #print(mask.shape)
        #mask = torch.zeros_like(fea[:,:1])
        #mask = mask1 + mask2
        # emb
        #emb_low = fea * (1 - mask)
        emb_high = fea * mask
        #emb_low = self.pool(emb_low).squeeze(-1).squeeze(-1)
        emb_high = self.pool(emb_high).squeeze(-1).squeeze(-1)

        fea_out = self.pool(fea)
        fea_out = fea_out.squeeze(-1).squeeze(-1)
        out = self.mlp(fea_out)

        #return emb_low, emb_high, fea_out, out
        return emb_high, fea_out, out


class BlindSR(nn.Module):
    def __init__(self, args):
        super(BlindSR, self).__init__()

        # Generator
        self.G = DASR(args)

        # Encoder
        self.E = MoCo(base_encoder=Encoder)

    def forward(self, x):
        if self.training:
            #x_query = x[:, 0, ...]  # b, c, h, w
            #x_key = x[:, 1, ...]  # b, c, h, w
            x_query, x_key, kernel = x  # b, c, h, w

            # degradation-aware represenetion learning
            #emb_low, emb_high, fea, logits, labels = self.E(x_query, x_key, kernel)
            emb_high, fea, logits, labels = self.E(x_query, x_key, kernel)
            # degradation-aware SR
            sr = self.G(x_query, fea, emb_high)

            return sr, logits, labels
        else:
            x, y, kernel = x
            # degradation-aware represenetion learning
            #emb_low, emb_high, fea = self.E(x, x, kernel)
            emb_high, fea = self.E(x, x, kernel)
            # degradation-aware SR
            sr = self.G(x, fea, emb_high)

            return sr
# --coding:utf-8--
