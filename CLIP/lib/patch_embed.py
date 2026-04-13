import torch
import torch.nn as nn



class PatchEmbed(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=128):
        super().__init__()
        self.embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.embed(x) # [B, C, H, W] --> [B, 128, H/4, W/4]
        x = x.flatten(2).transpose(1, 2) # [B, 128, H/4, W/4] --> [B, (H/4)*(W/4), 128] 
        return x


# embed = PatchEmbed(img_size=32, patch_size=4, embed_dim=128)
# out = embed(torch.randn(2, 3, 32, 32))
# print(out.shape)  # 应输出 (2, 64, 128)
