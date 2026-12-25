import torch
import torch.nn as nn
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torchinfo import summary


# class SpectralAttention(nn.Module):
#     def __init__(self, num_channels, reduction_ratio=8):
#         super(SpectralAttention, self).__init__()
#         self.avg_pool = nn.AdaptiveAvgPool2d(output_size=1)
#         self.max_pool = nn.AdaptiveMaxPool2d(output_size=1)
#         self.fc1 = nn.Conv2d(num_channels, num_channels // reduction_ratio, kernel_size=1, bias=False)
#         self.relu = nn.ReLU(inplace=True)
#         self.fc2 = nn.Conv2d(num_channels // reduction_ratio, num_channels, kernel_size=1, bias=False)
#         self.sigmoid = nn.Sigmoid()
#         self._init_params()
#
#     def _init_params(self):
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 nn.init.kaiming_normal_(m.weight.data)
#                 if m.bias is not None:
#                     m.bias.data.zero_()
#
#     def forward(self, x):
#         avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
#         max_out = self.fc2(self.relu(self.fc1(self.max_pool(x))))
#         out = self.sigmoid(avg_out + max_out)
#         return out


class CNNConvBlock(nn.Module):
    def __init__(self, ch_in, ch_out, k):
        super(CNNConvBlock, self).__init__()
        self.BN = nn.BatchNorm2d(ch_in)
        self.conv_in = nn.Conv2d(ch_in, ch_out, kernel_size=1, padding=0, stride=1, groups=1)
        self.conv_out = nn.Conv2d(ch_out, ch_out, kernel_size=k, padding=k // 2, stride=1, groups=ch_out)
        self.pool = nn.AvgPool2d(3, padding=1, stride=1)
        self.act = nn.LeakyReLU()

    def forward(self, x):
        x = self.BN(x)
        x = self.act(self.conv_in(x))
        x = self.pool(x)
        x = self.act(self.conv_out(x))

        return x


# def ChannelShuffle(x, groups):
#     batch, channel, height, width = x.size()
#     channel_per_groups = channel // groups
#     x = x.view(batch, groups, channel_per_groups, height, width)
#     x = torch.transpose(x, 1, 2).contiguous()
#     x = x.view(batch, -1, height, width)
#     return x
#
#
# class ChannelsShuffle(nn.Module):
#     def __init__(self, groups):
#         super(ChannelsShuffle, self).__init__()
#         self.groups = groups
#
#     def forward(self, x):
#         return ChannelShuffle(x, self.groups)


class ChannelWeight(nn.Module):
    def __init__(self, channels, reduction=16):
        super(ChannelWeight, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1, padding=0)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1, padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.avg_pool(x)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        weight = self.sigmoid(out)
        return weight


class Channel3DWeight(nn.Module):
    def __init__(self, channel, reduction=2):
        super(Channel3DWeight, self).__init__()
        self.avg_pl = nn.AdaptiveAvgPool3d(1)
        self.fc1_3D = nn.Conv3d(channel, channel // reduction, kernel_size=1, padding=0)
        self.relu = nn.ReLU(inplace=True)
        self.fc2_3D = nn.Conv3d(channel // reduction, channel, kernel_size=1, padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.avg_pl(x)
        out = self.fc1_3D(out)
        out = self.relu(out)
        out = self.fc2_3D(out)
        weight = self.sigmoid(out)
        return weight


class ThreeMultiscale(nn.Module):
    def __init__(self, in_ch, hid_in, conv_kernels=None, norm_layer=None, groups=4):
        super(ThreeMultiscale, self).__init__()
        if conv_kernels is None:
            conv_kernels = [3, 5, 7]
        # self.mid_dim = in_ch
        # if norm_layer is None:
        #     norm_layer = nn.BatchNorm2d

        # self.conv1 = nn.Conv2d(in_ch, self.mid_dim, kernel_size=1, stride=1, bias=False)
        # self.bn1 = norm_layer(self.mid_dim)

        self.layerA1 = CNNConvBlock(in_ch, hid_in, conv_kernels[2])
        self.layerA2 = CNNConvBlock(hid_in, hid_in, conv_kernels[2])
        self.layerA3 = CNNConvBlock(hid_in, hid_in, conv_kernels[2])

        self.layerB1 = CNNConvBlock(in_ch, hid_in, conv_kernels[1])
        self.layerB2 = CNNConvBlock(hid_in, hid_in, conv_kernels[1])
        self.layerB3 = CNNConvBlock(hid_in, hid_in, conv_kernels[1])

        self.layerC1 = CNNConvBlock(in_ch, hid_in, conv_kernels[0])
        self.layerC2 = CNNConvBlock(hid_in, hid_in, conv_kernels[0])
        self.layerC3 = CNNConvBlock(hid_in, hid_in, conv_kernels[0])

        self.channel_weight = ChannelWeight(channels=hid_in)

        # self.channel_shuffle = ChannelsShuffle(groups=groups)

    def forward(self, x):
        # x = self.conv1(x)
        # x = self.bn1(x)

        mid1_a = self.layerA1(x)
        mid1_b = self.layerB1(x)
        mid1_c = self.layerC1(x)

        cnn_in = mid1_a + mid1_b + mid1_c

        mid2_a = self.layerA2(cnn_in)
        mid2_b = self.layerB2(cnn_in)
        mid2_c = self.layerC2(cnn_in)

        cnn_in = mid2_a + mid2_b + mid2_c

        mid3_a = self.layerA3(cnn_in)
        mid3_b = self.layerB3(cnn_in)
        mid3_c = self.layerC3(cnn_in)

        mid_weight1 = self.channel_weight(mid3_a)
        mid_weight2 = self.channel_weight(mid3_b)
        mid_weight3 = self.channel_weight(mid3_c)

        mid3_a = mid3_a + mid3_a * mid_weight1
        mid3_b = mid3_b + mid3_b * mid_weight2
        mid3_c = mid3_c + mid3_c * mid_weight3

        # out = torch.concat([mid3_a, mid3_b, mid3_c], dim=1)
        out = mid3_a + mid3_b + mid3_c
        # mid_weight = self.channel_weight(out)
        # out = out + mid_weight * out

        # out = self.channel_shuffle(out)

        return out


class ThreeMixCNN3D(nn.Module):
    def __init__(self, ch_in, hid_in):
        super(ThreeMixCNN3D, self).__init__()

        self.cn1 = nn.Conv3d(
                in_channels=ch_in,
                out_channels=8,
                kernel_size=(9, 1, 1),
                stride=1,
                padding=0
            )
        self.relu1 = nn.ReLU(inplace=True)
        self.weight1_3D = Channel3DWeight(8)
        self.cn2 = nn.Conv3d(
                in_channels=8,
                out_channels=16,
                kernel_size=(9, 1, 1),
                stride=1,
                padding=0
            )
        self.relu2 = nn.ReLU(inplace=True)
        self.weight2_3D = Channel3DWeight(16)
        self.cn3 = nn.Conv3d(
                in_channels=16,
                out_channels=hid_in,
                kernel_size=(11, 1, 1),
                stride=1,
                padding=0
            )
        self.relu3 = nn.ReLU(inplace=True)
        self.weight3_3D = Channel3DWeight(hid_in)

    def forward(self, x):

        out = self.cn1(x)
        out = self.relu1(out)
        weight1 = self.weight1_3D(out)
        out = out + out * weight1
        out = self.cn2(out)
        out = self.relu2(out)
        weight2 = self.weight2_3D(out)
        out = out + out * weight2
        out = self.cn3(out)
        out = self.relu3(out)
        weight3 = self.weight3_3D(out)
        out = out + out * weight3

        return out


class PositionalEmbeddings(nn.Module):
    def __init__(self, num_pos, dim):
        super(PositionalEmbeddings, self).__init__()
        self.posEmbedding = nn.Parameter(torch.randn(num_pos, dim))

    def forward(self, x):
        return x + self.posEmbedding


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x1, x2, x3, **kwargs):
        return self.fn(x1, x2, **kwargs) + x3


class Residual1(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class LayerNormalize(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x1, x2, **kwargs):
        return self.fn(self.norm(x1), self.norm(x2), **kwargs)


class LayerNormalize1(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class MlpBlock(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


# class BSA(nn.Module):
#     def __init__(self, dim, heads=8, dim_head=16, group_spatial_size=4, kernel_size=3, dropout=0.1):
#         super(BSA, self).__init__()
#         self.heads = heads
#         self.scale = dim_head ** -0.5
#         self.group_spatial_size = group_spatial_size
#         inner_dim = dim_head * heads
#
#         self.attend = nn.Sequential(
#             nn.Softmax(dim=-1),
#             nn.Dropout(dropout)
#         )
#
#         self.to_qkv = nn.Conv1d(dim, inner_dim * 3, kernel_size=kernel_size,
#                                 padding=kernel_size // 2, groups=4, bias=False)
#
#         self.group_tokens = nn.Parameter(torch.randn(dim))
#
#         self.group_tokens_to_qk = nn.Sequential(
#             nn.LayerNorm(dim_head),
#             nn.GELU(),
#             Rearrange('b h n c -> b (h c) n'),
#             nn.Conv1d(inner_dim, inner_dim * 2, 1),
#             Rearrange('b (h c) n -> b h n c', h=heads),
#         )
#
#         self.group_attend = nn.Sequential(
#             nn.Softmax(dim=-1),
#             nn.Dropout(dropout)
#         )
#
#         self.to_out = nn.Sequential(
#             nn.Linear(inner_dim, dim),
#             nn.Dropout(dropout)
#         )
#
#     def forward(self, x):
#         b, n, c = x.shape
#         heads = self.heads
#         gc = self.group_spatial_size  # 4
#         assert (n % gc) == 0, f'n {n} must be divisible by group spatial size {gc}'
#         gcc = gc * gc  # 16
#         num_groups = n // gcc  # 16
#
#         x = rearrange(x, 'b (n gss) c -> (b n) c gss', gss=gcc)
#
#         w = repeat(self.group_tokens, 'c -> b c 1', b=x.shape[0])
#
#         x = torch.cat((w, x), dim=-1)
#
#         q, k, v = self.to_qkv(x).chunk(3, dim=1)
#
#         q, k, v = map(lambda t: rearrange(t, 'b (h d) ... -> b h (...) d', h=heads), (q, k, v))
#
#         q = q * self.scale
#
#         dots = torch.einsum('b h i d, b h j d -> b h i j', q, k)
#
#         attn = self.attend(dots)
#
#         out = torch.matmul(attn, v)
#
#         group_tokens, grouped_fmap = out[:, :, 0], out[:, :, 1:]
#
#         if num_groups == 1:
#             fmap = rearrange(grouped_fmap, '(b n) h gss d -> b (n gcc) (h d)', n=n // gcc,
#                              gss=gcc)
#             return self.to_out(fmap)
#
#         group_tokens = rearrange(group_tokens, '(b n) h d -> b h n d', n=n // gcc)
#
#         grouped_fmap = rearrange(grouped_fmap, '(b n) h x d -> b h n x d', n=n // gcc)
#
#         w_q, w_k = self.group_tokens_to_qk(group_tokens).chunk(2, dim=-1)
#
#         w_q = w_q * self.scale
#
#         w_dots = torch.einsum('b h i d, b h j d -> b h i j', w_q, w_k)
#
#         w_attn = self.group_attend(w_dots)
#
#         aggregated_grouped_fmap = torch.einsum('b h i j, b h j w d -> b h i w d', w_attn, grouped_fmap)
#
#         fmap = rearrange(aggregated_grouped_fmap, 'b h n gss d -> b (n gss) (h d)', n=n // gcc, gss=gcc)
#
#         return self.to_out(fmap)


class CAW(nn.Module):
    def __init__(self, dim, num_heads=8, dim_head=16, proj_drop=0.1):
        super(CAW, self).__init__()
        inner_dim = dim_head * num_heads
        self.heads = num_heads

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)
        self.drop = nn.Dropout(proj_drop)

    def forward(self, x):
        b, n, c = x.shape
        heads = self.heads

        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=heads), (q, k, v))
        q = q.transpose(2, 3)
        k = k.transpose(2, 3)
        cosine_similarity = torch.einsum('b h d n,b h d n->b h n', q, k) / (
                torch.norm(q, dim=2) * torch.norm(k, dim=2))
        cosine_similarity = cosine_similarity.unsqueeze(-1)
        out = cosine_similarity * v
        out = rearrange(out, 'b h n d -> b n (h d)', h=heads)
        out = self.to_out(out)
        out = self.drop(out)

        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, num_heads=8, dim_head=16, proj_drop=0.1):
        super(MultiHeadAttention, self).__init__()
        inner_dim = dim_head * num_heads
        self.heads = num_heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.nn1 = nn.Linear(inner_dim, dim)
        self.do1 = nn.Dropout(proj_drop)

    def forward(self, x):
        b, n, c = x.shape
        h = self.heads

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)
        attn = torch.einsum('b h i d, b h j d->b h i j', q, k) * self.scale
        attn = attn.softmax(dim=-1)
        out2 = torch.einsum('b h i j, b h j d->b h i d', attn, v)
        out2 = rearrange(out2, 'b h n d -> b n (h d)')

        out = self.nn1(out2)
        out = self.do1(out)

        return out


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, mlp_dim, group_spatial, dim_heads):
        super(Transformer, self).__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                # Residual(LayerNormalize(dim, BSA(dim, heads, dim_heads, group_spatial))),
                # Residual1(LayerNormalize1(dim, MultiHeadAttention(dim, heads, dim_heads))),
                Residual1(LayerNormalize1(dim, CAW(dim, heads, dim_heads))),
                Residual1(LayerNormalize1(dim, MlpBlock(dim, mlp_dim)))
            ]))
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        for attention, mlp in self.layers:
            x = attention(x)
            # x = consine(x)
            out = mlp(x)
        return out


# class ResCnn(nn.Module):
#     def __init__(self, dim, hidden_dim=64):
#         super(ResCnn, self).__init__()
#         self.bn1 = nn.BatchNorm2d(dim)
#         self.conv1 = nn.Conv2d(dim, hidden_dim, kernel_size=1)
#         self.bn2 = nn.BatchNorm2d(hidden_dim)
#         self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
#         self.bn3 = nn.BatchNorm2d(hidden_dim)
#         self.conv3 = nn.Conv2d(hidden_dim, dim, kernel_size=1)
#         self.relu = nn.ReLU(inplace=True)
#
#     def forward(self, x):
#         y = (self.conv1(self.relu(self.bn1(x))))
#         z = (self.conv2(self.relu(self.bn2(y))))
#         return self.conv3(self.relu(self.bn3(z)))


class Classify(nn.Module):
    def __init__(self, dim, num_classes):
        super(Classify, self).__init__()
        self.linear = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

    def forward(self, x):
        return self.linear(x)


class SMT(nn.Module):
    def __init__(self, num_classes, n_bands, heads, group_spatial, input_dim, dim_heads, patch_size,
                 depth=1, mlp_dim=64, pool='mean'):
        super(SMT, self).__init__()
        k = [3, 5, 7]
        self.CNN_hid = input_dim
        self.pool = pool

        self.multiscale = ThreeMultiscale(n_bands, self.CNN_hid, conv_kernels=k)

        self.Three3DCNN = ThreeMixCNN3D(1, 32)

        self.positionEmbedding = PositionalEmbeddings(patch_size * patch_size, self.CNN_hid)
        self.transformer = Transformer(self.CNN_hid, depth, heads, mlp_dim, group_spatial, dim_heads)  # CST

        self.dropout = nn.Dropout(0.1)

        self.Classify = Classify(self.CNN_hid, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight.data, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight.data, 1)
                nn.init.constant_(m.bias.data, 0)

    def forward(self, x):

        x1 = rearrange(x, "b y c h w -> b (y c) h w")

        out1 = self.multiscale(x1)
        out2 = self.Three3DCNN(x)
        out2 = rearrange(out2, "b y c h w -> b (y c) h w")
        # out1 = self.multiscale(out2)

        out = out1 + out2
        out = self.dropout(out)

        res2 = out.permute([0, 2, 3, 1])
        B, H, W, C = res2.size()
        res2 = res2.view(B, H * W, C)
        res2 = self.positionEmbedding(res2)
        res = self.transformer(res2)

        res = self.dropout(res)

        res = res.mean(dim=1) if self.pool == 'mean' else res[:, 0]
        res = self.Classify(res)

        return res


if __name__ == '__main__':
    model = SMT(num_classes=16, n_bands=30, heads=8, group_spatial=4, input_dim=128, dim_heads=16, patch_size=16)
    model.eval()
    inputs = torch.randn(128, 1, 30, 16, 16)
    y = model(inputs)
    print(y.size())
    summary(model, input_size=(128, 1, 30, 16, 16), device='cpu')
    parameters = sum([layer.numel() for layer in model.parameters()])
    print("output shape:", model(inputs).shape)
    print('Total number of parameters:', parameters)

