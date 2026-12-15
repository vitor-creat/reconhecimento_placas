import torch
import torch.nn as nn
import torch.nn.functional as F

class DigitModel(nn.Module):

    def __init__(self, n_classes = 35):
        super().__init__()
        self.backbone = nn.Sequential(
            SkipConv(3,32),
            nn.MaxPool2d((2,2)),
            SkipConv(32,64),
            nn.MaxPool2d((2,2)),
            SkipConv(64,128),
            nn.MaxPool2d((2,2)),
            SkipConv(128,256)
        )
        self.cls = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256*16*16,1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),            
            nn.Linear(512,n_classes)
        )

    def forward(self, x):
        # print(x.shape)
        x = self.backbone(x)
        # print(x.shape)
        # input()
        x = self.cls(x)
        #print(x.shape)
        return x

class DigitModelV2(nn.Module):

    def __init__(self, n_classes = 35):
        super().__init__()
        self.backbone = nn.Sequential(
            SkipConv(3,32),
            nn.MaxPool2d((2,2)),
            SkipConv(32,64),
            nn.MaxPool2d((2,2)),
            SkipConv(64,128),
            nn.MaxPool2d((2,2)),
            SkipConv(128,256)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((3, 2))
        self.cls = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256*3*2,1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),            
            nn.Linear(512,n_classes)
        )

    def forward(self, x):
        # print(x.shape)
        x = self.backbone(x)
        x = self.avg_pool(x)
        # print(x.shape)
        # input()
        x = self.cls(x)
        #print(x.shape)
        return x


class DepthwiseSeparableBlock(nn.Module):
    """Bloco convolucional leve com Depthwise Conv + Pointwise Conv (1x1)."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()
        padding = kernel_size // 2
        self.use_residual = stride == 1 and in_channels == out_channels

        self.depthwise = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.depthwise(x)
        out = self.pointwise(out)
        if self.use_residual:
            out = out + x
        return self.act(out)


class DigitModelV3(nn.Module):
    """Versão leve com menos camadas e Depthwise Separable Convs para caracteres/dígitos.

    - 1 conv inicial (3x3) para bordas/cantos finos + 3 blocos Depthwise Separable
      (3x3 e 5x5) para capturar detalhes geométricos (curvas, laços, aberturas).
    - AdaptiveAvgPool2d((3, 2)).
    - Head classificadora compacta com Dropout para reduzir overfitting.
    """

    def __init__(self, n_classes=36, dropout=0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.backbone = nn.Sequential(
            DepthwiseSeparableBlock(32, 64, kernel_size=3, stride=2),
            DepthwiseSeparableBlock(64, 128, kernel_size=5, stride=2),
            DepthwiseSeparableBlock(128, 128, kernel_size=5, stride=2),
        )
        self.spatial_pool = nn.AdaptiveAvgPool2d((3, 2))
        self.cls = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128 * 3 * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.backbone(x)
        x = self.spatial_pool(x)
        return self.cls(x)


class LightweightFPN(nn.Module):
    """Feature Pyramid Network (FPN) leve com projeções 1x1 e suavização Depthwise Separable."""

    def __init__(self, in_channels_list, out_channels=48):
        super().__init__()
        c2, c3, c4 = in_channels_list

        self.lat4 = nn.Sequential(
            nn.Conv2d(c4, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.lat3 = nn.Sequential(
            nn.Conv2d(c3, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.lat2 = nn.Sequential(
            nn.Conv2d(c2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        # Suavização leve (Depthwise Separable)
        self.smooth4 = DepthwiseSeparableBlock(out_channels, out_channels, kernel_size=3, stride=1)
        self.smooth3 = DepthwiseSeparableBlock(out_channels, out_channels, kernel_size=3, stride=1)
        self.smooth2 = DepthwiseSeparableBlock(out_channels, out_channels, kernel_size=3, stride=1)

    def forward(self, c2, c3, c4):
        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)

        p4 = self.smooth4(p4)
        p3 = self.smooth3(p3)
        p2 = self.smooth2(p2)
        return p2, p3, p4


class DigitModelV4(nn.Module):
    """Versão leve multi-escala (Depthwise Separable + Lightweight FPN) para caracteres/dígitos.

    - Extrai 3 escalas espaciais:
        * P2 (alta resolução, ex. 32x32): detalhes finos.
        * P3 (média resolução, ex. 16x16): curvas, laços e traços diagonais.
        * P4 (baixa resolução, ex. 8x8): topologia global do caractere.
    - Funde as 3 escalas preservando a geometria espacial (3x2) com custo computacional mínimo.
    """

    def __init__(self, n_classes=36, fpn_channels=48, dropout=0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.stage2 = DepthwiseSeparableBlock(24, 48, kernel_size=3, stride=2)
        self.stage3 = DepthwiseSeparableBlock(48, 96, kernel_size=5, stride=2)
        self.stage4 = DepthwiseSeparableBlock(96, 128, kernel_size=5, stride=2)

        self.fpn = LightweightFPN([48, 96, 128], out_channels=fpn_channels)
        self.spatial_pool = nn.AdaptiveAvgPool2d((3, 2))

        # (3, 2) -> 3*2
        fused_dim = (fpn_channels * 3) * 3 * 2
        self.cls = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(fused_dim, 192),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(192, n_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        c2 = self.stage2(x)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)

        p2, p3, p4 = self.fpn(c2, c3, c4)
        fused = torch.cat(
            [self.spatial_pool(p2), self.spatial_pool(p3), self.spatial_pool(p4)],
            dim=1,
        )
        return self.cls(fused)



# 3 32
class ConvolucionBlock(nn.Module):
    # ToDo colocar dropout como valor de entrada no construtor 
    # como default será de 0.05
    def __init__(self, inchannels, outchannels):
        super(ConvolucionBlock, self).__init__()
        # print(type(inchannels), type(outchannels))
        self.block = nn.Sequential(
            nn.Conv2d(inchannels,outchannels, (5,3), stride = 1,padding=(2,1)),
            nn.BatchNorm2d(outchannels),
            nn.ReLU(inplace=True),
            

            # nn.Conv2d(outchannels, outchannels, (3,3), stride = 1,padding="same"),
            # nn.BatchNorm2d(outchannels),
            # nn.ReLU(inplace=True),

        )
    def forward(self, x):
        
        return self.block(x)
    
class DoubbleConv(nn.Module):
    def __init__(self, inchannels, outchannels):
        super(DoubbleConv, self).__init__()
        self.block = nn.Sequential(
           ConvolucionBlock(inchannels, int(outchannels/2)),
           ConvolucionBlock(int(outchannels/2), outchannels)

        )
    def forward(self, x):
        
        return self.block(x)

class SkipConv(nn.Module):
    def __init__(self, inchannels, outchannels):
        super(SkipConv, self).__init__()
        self.block1=  DoubbleConv(inchannels, int(outchannels/2))

        self.block2 = DoubbleConv(int(outchannels/2), outchannels)
        # diminiu as caracteristicas
        self.downsample1 =  nn.Conv2d(inchannels, int(outchannels/2), (1,1))
        self.downsample2 =  nn.Conv2d(int(outchannels/2), outchannels, (1,1))
        
    

    def forward(self, x):

        xBlock1 = self.block1(x) + self.downsample1(x)
        xBlock2 = self.block2(xBlock1) + self.downsample2(xBlock1)
        ativacao = nn.ReLU()
        return ativacao(xBlock2)