from PIL.Image import Transform
import torchvision
import torch
import torchvision.transforms as transforms
import transformers
from torch.utils.data import DataLoader, Dataset
import os
from PIL import Image
from collections import defaultdict
import random


class ImageTextDataset(Dataset):
    def __init__(self, txt_path, image_root, tokenizer, image_size=224, train=True):
        self.image_root = image_root
        self.train = train
        with open(txt_path, 'r') as f:
            _ = f.readline()
            image_captions = defaultdict(list)
            for line in f:
                image_idx, caption = line.strip().split(',', 1)
                image_captions[image_idx].append(caption)

        self.image_idxs = list(image_captions.keys())
        self.image_captions = image_captions

        # 如果是 test，只选第一个 caption
        if not train:
            self.captions = [caps[0] for caps in image_captions.values()]
        else:
            # train 时只是占位
            self.captions = [None] * len(self.image_idxs)

        print("num of image_idxs: ",len(self.image_idxs))
        print("num of captions: ",len(self.captions))

        # 2. 定义 torchvision.transforms
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711])
        self.transform_train = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        self.transform_test = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

        # 3. 保存 tokenizer
        self.tokenizer = tokenizer


    def __getitem__(self, idx):
        # 读取图片 -> transform -> tensor
        img_path = os.path.join(self.image_root, self.image_idxs[idx])
        image = Image.open(img_path).convert('RGB')
        if self.train:
            image_tensor = self.transform_train(image)
        else:
            image_tensor = self.transform_test(image)
            
        # 文本 -> tokenizer -> input_ids, attention_mask
        if self.train:
            caption = random.choice(self.image_captions[self.image_idxs[idx]])
        else:
            caption = self.image_captions[self.image_idxs[idx]][0]

        tokens = self.tokenizer(
            caption, truncation=True, max_length=77, padding='max_length', return_tensors='pt'
        )
        text_input_ids = tokens['input_ids'].squeeze(0)
        text_attention_mask = tokens['attention_mask'].squeeze(0)

        # 返回三元组
        return (image_tensor, text_input_ids, text_attention_mask)

    def __len__(self):
        # 返回数据总数
        return len(self.image_idxs)

    def get_raw_item(self, idx):
        img_idxs = self.image_idxs[idx]
        caption = self.image_captions[self.image_idxs[idx]][0]
        # caption = self.captions[idx]
        return img_idxs, caption

# tokenizer = transformers.CLIPTokenizer.from_pretrained("/data2/yulehang/VLA_base/CLIP/clip-vit-base-patch32")
# dataset = ImageTextDataset("/data2/yulehang/VLA_base/CLIP/dataset/flicker-8k/captions.txt", "/data2/yulehang/VLA_base/CLIP/dataset/flicker-8k/Images/", tokenizer)
# img, ids, mask = dataset[0]
# print(img.shape, ids.shape, mask.shape)
# # -> torch.Size([3,224,224]) torch.Size([L]) torch.Size([L])

# loader = DataLoader(dataset, batch_size=8, shuffle=True)
# for batch in loader:
#     images, input_ids, attention_mask = batch
#     print(images.shape, input_ids.shape)
#     break