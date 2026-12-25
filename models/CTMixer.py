import math
from torchinfo import summary
import torch
from timm.models.layers import to_2tuple
from torch import nn
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class PatchEmbeddings(nn.Module):

    def __init__(self, patch_size, patch_dim, dim):
        super().__init__()
        self.patch_height, self.patch_width = to_2tuple(patch_size)
        self.proj = nn.Sequential(
            Rearrange('b c (h_len h) (w_len w) -> b (h w) (h_len w_len c)',
                      h_len=self.patch_height, w_len=self.patch_width),
            nn.Linear(patch_dim, dim)
        )

    def forward(self, x):
        return self.proj(x)


class CLSToken(nn.Module):
    """
    Prepend cls token to each embedding
    """
    def __init__(self, dim):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))

    def forward(self, x):
        b = x.shape[0]
        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b=b) 
        x = torch.cat((cls_tokens, x), dim=1)
        return x


class PositionalEmbeddings(nn.Module):

    def __init__(self, num_pos, dim):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(num_pos, dim))

    def forward(self, x):
        return x + self.pos


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.layernorm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.layernorm(x), **kwargs)


class Mhsa(nn.Module):
    def __init__(self, dim, num_patch, num_heads=8, dim_head=64, dropout=0.):
        super().__init__()
        self.num_heads = num_heads
        self.inner_dim = dim_head * num_heads
        self.dim_head = dim_head
        self.num_patch = num_patch
        self.scale = dim_head ** -0.5
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Conv2d(dim, self.inner_dim * 3, kernel_size=1, padding=0, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(dim)
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.bn1 = nn.BatchNorm2d(dim)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(dim)
        self.avgpool = nn.AdaptiveAvgPool1d(dim)

    def forward(self, x):
        """ """
        b, n, _ = x.shape
        x = rearrange(x, 'b (h w) d -> b d h w', h=self.num_patch)
        qkv = self.to_qkv(self.relu(self.bn(x)))
        qkv = qkv.contiguous().view(b, self.num_patch * self.num_patch, self.inner_dim * 3)
        qkv = qkv.chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads), qkv)

        q1 = q[:, : self.num_heads // 2]
        k1 = k[:, : self.num_heads // 2]
        v1 = v[:, : self.num_heads // 2]

        sourse = torch.einsum('b h i k, b h j k -> b h i j', q1, k1) * self.scale
        atten = self.attend(sourse)
        out = torch.einsum('b h i j, b h j k -> b h i k', atten, v1)
        ans1 = rearrange(out, 'b h n d -> b n (h d)')

        q2 = q[:, self.num_heads // 2: self.num_heads, :, :].reshape(b, -1, int(math.sqrt(n)), int(math.sqrt(n)))
        k2 = k[:, self.num_heads // 2: self.num_heads, :, :].reshape(b, -1, int(math.sqrt(n)), int(math.sqrt(n)))
        v2 = v[:, self.num_heads // 2: self.num_heads, :, :].reshape(b, -1, int(math.sqrt(n)), int(math.sqrt(n)))

        ans2 = (self.conv1(q2) + self.conv2(k2) + v2).view(b, n, -1)

        ans = torch.cat((ans1, ans2), dim=-1)
        to_out = self.avgpool(ans)

        return to_out


class ResCNN(nn.Module):
    def __init__(self, dim, num_patch, patch_size, hidden_dim=64, dropout=0.):
        super().__init__()
        self.dim = dim
        self.num_patch = num_patch
        self.patch_size = patch_size

        self.conv1 = nn.Sequential(
            nn.BatchNorm2d(dim), nn.GELU(),
            nn.Conv2d(dim, hidden_dim, kernel_size=1, padding=0, bias=False)
        )

        self.conv2 = nn.Sequential(
            nn.BatchNorm2d(hidden_dim), nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False, groups=hidden_dim)
        )

        self.conv3 = nn.Sequential(
            nn.BatchNorm2d(hidden_dim), nn.GELU(),
            nn.Conv2d(hidden_dim, dim, kernel_size=1, padding=0, bias=False)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, n, _ = x.shape
        Res = rearrange(x, 'b (h w) d -> b d h w', h=self.num_patch)
        x = self.conv1(Res)
        x = self.conv2(x)
        x = self.conv3(x) + Res
        x = rearrange(x, 'b d h w -> b (h w) d')
        return self.dropout(x)


class Transformer(nn.Module):
    def __init__(self, dim, n_layers, n_heads, patch_size, num_patch, dim_head, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(n_layers):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Mhsa(dim, num_patch, num_heads=n_heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, ResCNN(dim, num_patch, patch_size, dropout=dropout))
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


class GPRB(nn.Module):
    def __init__(self, in_channels, kernel_size, padding, groups):
        super(GPRB, self).__init__()

        self.GrConv1 = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                                 padding=padding, groups=groups)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.GrConv2 = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                                 padding=padding, groups=groups)
        self.bn2 = nn.BatchNorm2d(in_channels)


        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=kernel_size, padding=padding)
        self.bn3 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, in_channels, kernel_size=kernel_size, padding=padding)
        self.bn4 = nn.BatchNorm2d(in_channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.bn1(self.GrConv1(x))
        y = self.relu(y)
        y = self.bn2(self.GrConv2(y))
        z = self.bn3(self.conv1(x))
        z = self.relu(z)
        z = self.bn4(self.conv2(z))
        return self.relu(x + y + z)


class Classify(nn.Module):
    def __init__(self, dim, num_classes):
        super(Classify, self).__init__()
        self.linear = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

    def forward(self, x):
        return self.linear(x)


class CNNB(nn.Module):
    def __init__(self, dim, hidden_dim=64):
        super(CNNB, self).__init__()
        self.bn1 = nn.BatchNorm2d(dim)
        self.conv1 = nn.Conv2d(dim, hidden_dim, kernel_size=1)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.bn3 = nn.BatchNorm2d(hidden_dim)
        self.conv3 = nn.Conv2d(hidden_dim, dim, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        y = (self.conv1(self.relu(self.bn1(x))))
        z = (self.conv2(self.relu(self.bn2(y))))
        return self.conv3(self.relu(self.bn3(z)))


class CTMixer(nn.Module):
    def __init__(self, image_size=11, channels=200, dim=128, num_layer=1, num_classes=16, patch_size=1,
                 num_head=4, hidden_dim=64, groups=11, groups_width=37, pool='mean'):
        super(CTMixer, self).__init__()

        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.num_head = num_head
        self.groups = groups
        self.pool = pool

        self.num_patches = (image_size // patch_size) ** 2
        self.num_patch = int(math.sqrt(self.num_patches))
        self.relu = nn.ReLU(inplace=True)

        # patch_dim = channels * patch_size ** 2
        new_channels = math.ceil(channels / groups) * groups  

        new_patch_dim = groups * groups_width
        patch_dim = (groups * groups_width) * patch_size * patch_size

        pad_size = new_channels - channels
        self.pad = nn.ReplicationPad3d((0, 0, 0, 0, 0, pad_size))

        self.conv1 = nn.Conv2d(new_channels, new_patch_dim, kernel_size=1, groups=groups)
        self.bn1 = nn.BatchNorm2d(new_patch_dim)
        self.gprb = GPRB(new_patch_dim, (3, 3), (1, 1), groups)

        self.rbb = CNNB(dim)
        self.dropout = nn.Dropout(0.1)

        self.patchEmbedding = PatchEmbeddings(patch_size=patch_size, patch_dim=patch_dim, dim=dim)
        self.positionalEmbedding = PositionalEmbeddings(self.num_patches, dim)

        # transformer
        self.transformer = Transformer(dim, num_layer, num_head, patch_size, self.num_patch, hidden_dim, dropout=0.1)
        self.Classify = Classify(dim, num_classes)

    def forward(self, x):
        x = self.pad(x)
        "x.shape = b 1 c h w"
        x = rearrange(x, "b y c h w -> b (y c) h w")
        b, c, h, w = x.shape
        "x.shape = b c h w"
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.gprb(x)
        "x.shape = b c h w"
        x4 = self.patchEmbedding(x)
        # PRINT
        # print(x4.shape, '++++++++++++++++++++++++++++')
        x5 = self.positionalEmbedding(x4)
        res1 = self.transformer(x5)

        x7 = rearrange(x4, 'b (h w) d -> b d h w', h=h)
        x8 = self.rbb(x7)

        res2 = rearrange(x8, 'b d h w -> b (h w) d')
        res = self.dropout(res1 + res2)

        res = res.mean(dim=1) if self.pool == 'mean' else res[:, 0]
        res = self.Classify(res)
        return res


def ctmixer(dataset, patch_sizes):
    model = None
    if dataset == 'ip':
        model = CTMixer(image_size=patch_sizes, channels=200, num_classes=16, patch_size=1)
    if dataset == 'sa':
        model = CTMixer(image_size=patch_sizes, channels=204, num_classes=16, patch_size=1)
    if dataset == 'flt':
        model = CTMixer(image_size=patch_sizes, channels=80, num_classes=10, patch_size=1)
    if dataset == 'ksc':
        model = CTMixer(image_size=patch_sizes, channels=176, num_classes=13, patch_size=1)
    if dataset == 'pu':
        model = CTMixer(image_size=patch_sizes, channels=103, num_classes=9, patch_size=1)

    return model


if __name__ == '__main__':
    input = torch.randn(size=(100, 1, 200, 11, 11))
    print("input shape:", input.shape)
    model = ctmixer('ip', 11)
    parameters = sum([layer.numel() for layer in model.parameters()])
    summary(model, input_size=(100, 1, 200, 11, 11), device='cpu')
    print("output shape:", model(input).shape)
    print('Total number of parameters:', parameters)
