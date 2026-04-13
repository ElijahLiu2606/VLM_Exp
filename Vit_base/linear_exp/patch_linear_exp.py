import torch
import torch.nn as nn



class PatchEmbed(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=128):
        super().__init__()
        self.patch_size = patch_size
        self.patch_dim = in_chans * patch_size * patch_size
        self.linear = nn.Linear(self.patch_dim, embed_dim)
        # self.embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        # num_patches = (img_size // patch_size) ** 2

    def forward(self, x):
        B, C, H, W = x.shape
        p = self.patch_size
        # [B, C, H, W] -> [B, num_patches, C*p*p]
        x = x.unfold(2, p, p).unfold(3, p, p)  # [B, C, H/p, W/p, p, p]
        x = x.contiguous().view(B, C, -1, p, p)  # 展平patch grid
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(B, -1, self.patch_dim)

        x = self.linear(x)

        # x = self.embed(x) # [B, C, H, W] --> [B, 128, H/4, W/4]
        # x = x.flatten(2).transpose(1, 2) # [B, 128, H/4, W/4] --> [B, (H/4)*(W/4), 128] 
        return x


# embed = PatchEmbed(img_size=32, patch_size=4, embed_dim=128)
# out = embed(torch.randn(2, 3, 32, 32))
# print(out.shape)  # 应输出 (2, 64, 128)
