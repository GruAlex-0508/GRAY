import torch
import torch.nn as nn


def initialize_weights(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0.0, 0.02)

        if module.bias is not None:
            nn.init.zeros_(module.bias)

    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


class DownBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        normalize=True,
    ):
        super().__init__()

        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=not normalize,
            )
        ]

        if normalize:
            layers.append(nn.BatchNorm2d(out_channels))

        layers.append(nn.LeakyReLU(0.2, inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        dropout=False,
    ):
        super().__init__()

        layers = [
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]

        if dropout:
            layers.append(nn.Dropout(0.5))

        self.block = nn.Sequential(*layers)

    def forward(self, x, skip):
        x = self.block(x)

        return torch.cat([x, skip], dim=1)


class UNetGenerator(nn.Module):
    def __init__(self, base_channels=64):
        super().__init__()

        c = base_channels

        # Encoder
        self.down1 = DownBlock(1, c, normalize=False)
        self.down2 = DownBlock(c, c * 2)
        self.down3 = DownBlock(c * 2, c * 4)
        self.down4 = DownBlock(c * 4, c * 8)
        self.down5 = DownBlock(c * 8, c * 8)
        self.down6 = DownBlock(c * 8, c * 8)
        self.down7 = DownBlock(c * 8, c * 8)
        self.down8 = DownBlock(c * 8, c * 8, normalize=False)

        # Decoder
        self.up1 = UpBlock(c * 8, c * 8, dropout=True)
        self.up2 = UpBlock(c * 16, c * 8, dropout=True)
        self.up3 = UpBlock(c * 16, c * 8, dropout=True)
        self.up4 = UpBlock(c * 16, c * 8)
        self.up5 = UpBlock(c * 16, c * 4)
        self.up6 = UpBlock(c * 8, c * 2)
        self.up7 = UpBlock(c * 4, c)

        self.final = nn.Sequential(
            nn.ConvTranspose2d(
                c * 2,
                3,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.Tanh(),
        )

        self.apply(initialize_weights)

    def forward(self, x):
        # Encoder
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        d8 = self.down8(d7)

        # Decoder with skip connections
        u1 = self.up1(d8, d7)
        u2 = self.up2(u1, d6)
        u3 = self.up3(u2, d5)
        u4 = self.up4(u3, d4)
        u5 = self.up5(u4, d3)
        u6 = self.up6(u5, d2)
        u7 = self.up7(u6, d1)

        return self.final(u7)


class PatchGANDiscriminator(nn.Module):
    def __init__(self, base_channels=64):
        super().__init__()

        c = base_channels

        self.model = nn.Sequential(
            nn.Conv2d(
                4,
                c,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(
                c,
                c * 2,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(c * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(
                c * 2,
                c * 4,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(c * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(
                c * 4,
                c * 8,
                kernel_size=4,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(c * 8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(
                c * 8,
                1,
                kernel_size=4,
                stride=1,
                padding=1,
            ),
        )

        self.apply(initialize_weights)

    def forward(self, grayscale, color):
        # Concatenate grayscale and RGB channels.
        x = torch.cat([grayscale, color], dim=1)

        # Raw logits; use BCEWithLogitsLoss.
        return self.model(x)