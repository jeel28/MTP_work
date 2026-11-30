#!/usr/bin/env python3
"""
Teacher-student distillation: CLIP -> MobileNet

Goal:
- Freeze a pretrained CLIP teacher and train a MobileNet student to match
  teacher image embeddings.
- This is the first practical step toward a low-latency multimodal model that
  can compete with CLIP while staying compact.

The script intentionally keeps the distillation objective simple and reliable:
- cosine alignment with teacher embeddings
- MSE alignment with teacher embeddings
- optional contrastive caption supervision from CLIP text embeddings

This is designed as a pilot and can be extended to a full paper experiment.
"""

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from torchvision.models import mobilenet_v3_small
from transformers import CLIPModel, CLIPTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.makedirs(ROOT / 'logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(ROOT / 'logs' / 'mobilenet_distillation.log', mode='a'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class COCODataset(Dataset):
    def __init__(self, annotations_path, images_dir, max_images=5000, image_size=224):
        self.images_dir = Path(images_dir)
        self.image_size = image_size
        with open(annotations_path, 'r') as f:
            self.annotations = json.load(f)

        self.images = self.annotations['images'][:max_images]
        self.captions_dict = defaultdict(list)
        for ann in self.annotations['annotations']:
            self.captions_dict[ann['image_id']].append(ann['caption'])
        self.vocab = {'<pad>': 0}
        word_idx = 1
        for captions in self.captions_dict.values():
            for caption in captions:
                for word in caption.lower().split():
                    word = ''.join(ch for ch in word if ch.isalnum())
                    if word and word not in self.vocab:
                        self.vocab[word] = word_idx
                        word_idx += 1

    def tokenize(self, text, max_len=30):
        tokens = []
        for word in text.lower().split():
            word = ''.join(ch for ch in word if ch.isalnum())
            if word in self.vocab:
                tokens.append(self.vocab[word])
        if len(tokens) < max_len:
            tokens = tokens + [self.vocab['<pad>']] * (max_len - len(tokens))
        else:
            tokens = tokens[:max_len]
        return tokens

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_info = self.images[idx]
        img_id = img_info['id']
        img_path = self.images_dir / img_info['file_name']
        try:
            image = Image.open(img_path).convert('RGB').resize((self.image_size, self.image_size))
            image_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        except Exception:
            image_tensor = torch.zeros(3, self.image_size, self.image_size)

        caption = self.captions_dict.get(img_id, [''])[0]
        tokens = torch.tensor(self.tokenize(caption), dtype=torch.long)
        attention_mask = (tokens != self.vocab['<pad>']).long()
        return {
            'image': image_tensor,
            'input_ids': tokens,
            'attention_mask': attention_mask,
            'caption': caption,
            'img_id': img_id,
            'idx': idx,
        }


class MobileNetDistillationStudent(nn.Module):
    def __init__(self, embedding_dim=512, hidden_dim=512):
        super().__init__()
        self.backbone = mobilenet_v3_small(weights=None)
        self.backbone.classifier = nn.Identity()
        self.proj = nn.Sequential(
            nn.Linear(576, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x):
        feats = self.backbone(x)
        embeds = self.proj(feats)
        return F.normalize(embeds, dim=-1)


class FrozenCLIPTeacher(nn.Module):
    def __init__(self, device='cpu'):
        super().__init__()
        self.model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(device)
        self.tokenizer = self.model.tokenizer if hasattr(self.model, 'tokenizer') else None
        if self.tokenizer is None:
            from transformers import CLIPTokenizer
            self.tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def encode_image(self, images):
        v = self.model.vision_model(pixel_values=images)
        out = v.pooler_output
        out = self.model.visual_projection(out)
        return F.normalize(out, dim=-1)

    @torch.no_grad()
    def encode_text(self, input_ids, attention_mask=None):
        t = self.model.text_model(input_ids=input_ids, attention_mask=attention_mask)
        out = t.pooler_output
        out = self.model.text_projection(out)
        return F.normalize(out, dim=-1)

    def tokenize_caption_batch(self, captions, device):
        texts = [str(c) for c in captions]
        toks = self.tokenizer(texts, padding=True, truncation=True, return_tensors='pt')
        return toks['input_ids'].to(device), toks['attention_mask'].to(device)


def cosine_distillation_loss(student_embeds, teacher_embeds):
    cos = F.cosine_similarity(student_embeds, teacher_embeds, dim=-1)
    return 1.0 - cos.mean()


def build_teacher_cache(dataset, teacher, device, cache_path):
    cache_path = Path(cache_path)
    if cache_path.exists():
        cache = torch.load(cache_path, map_location=device)
        logger.info(f'Loaded teacher cache from {cache_path} (shape={tuple(cache.shape)})')
        return cache

    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    cache = torch.empty(len(dataset), 512, dtype=torch.float32)
    with torch.no_grad():
        for batch in tqdm(loader, desc='Caching CLIP teacher embeddings'):
            images = batch['image'].to(device)
            idx = batch['idx']
            emb = teacher.encode_image(images)
            cache[idx] = emb.cpu()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)
    logger.info(f'Saved teacher cache to {cache_path}')
    return cache


def train_one_epoch(student, teacher_cache, loader, optimizer, device, alpha=0.8, beta=0.2):
    student.train()
    total_loss = 0.0
    total_examples = 0
    for batch in tqdm(loader, desc='Distillation training'):
        images = batch['image'].to(device)
        idx = batch['idx']
        target_embeds = teacher_cache[idx].to(device)

        optimizer.zero_grad()
        student_embeds = student(images)
        mse_loss = F.mse_loss(student_embeds, target_embeds)
        cosine_loss = cosine_distillation_loss(student_embeds, target_embeds)
        loss = alpha * mse_loss + beta * cosine_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_examples += images.size(0)

    return total_loss / max(total_examples, 1)


def evaluate(student, teacher_cache, loader, device):
    student.eval()
    with torch.no_grad():
        all_img = []
        all_txt = []
        for batch in loader:
            images = batch['image'].to(device)
            idx = batch['idx']
            student_embeds = student(images)
            teacher_embeds = teacher_cache[idx].to(device)
            all_img.append(student_embeds.cpu())
            all_txt.append(teacher_embeds.cpu())

        img = torch.cat(all_img, dim=0)
        txt = torch.cat(all_txt, dim=0)
        sims = img @ txt.T
        diag = torch.arange(sims.size(0))
        top1 = (sims.argmax(dim=1) == diag).float().mean().item() * 100.0
        cosine_mean = F.cosine_similarity(img, txt, dim=-1).mean().item()
        return {
            'teacher_student_cosine_mean': cosine_mean,
            'teacher_student_top1_match': top1,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-images', type=int, default=500)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--out', type=str, default='distillation_mobilenet_clip.json')
    parser.add_argument('--cache-path', type=str, default='results/teacher_cache_5k.pt')
    args = parser.parse_args()

    device = torch.device(args.device)
    logger.info(f'Using device: {device}')

    annotations_path = str(Path(__file__).resolve().parents[3] / 'clip_models/data/coco/annotations/captions_val2014.json')
    images_dir = str(Path(__file__).resolve().parents[3] / 'clip_models/data/coco/val2014')
    dataset = COCODataset(annotations_path, images_dir, max_images=args.max_images)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    student = MobileNetDistillationStudent(embedding_dim=512).to(device)
    teacher = FrozenCLIPTeacher(device=device)
    teacher_cache = build_teacher_cache(dataset, teacher, device, ROOT / args.cache_path)

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr)
    history = []
    start = time.time()
    for epoch in range(args.epochs):
        train_loss = train_one_epoch(student, teacher_cache, loader, optimizer, device)
        metrics = evaluate(student, teacher_cache, loader, device)
        logger.info(f'Epoch {epoch+1}/{args.epochs}: train_loss={train_loss:.4f} metrics={metrics}')
        history.append({'epoch': epoch + 1, 'train_loss': float(train_loss), **metrics})

    total_time = time.time() - start
    out_path = ROOT / 'results' / args.out
    out_path.parent.mkdir(exist_ok=True, parents=True)
    result = {
        'config': {
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'max_images': args.max_images,
            'lr': args.lr,
            'device': str(device),
            'cache_path': str(ROOT / args.cache_path),
        },
        'history': history,
        'training_time_seconds': float(total_time),
        'model_summary': {
            'student_params': sum(p.numel() for p in student.parameters()),
            'student_size_mb': sum(p.numel() * 4 for p in student.parameters()) / (1024 * 1024),
        },
    }
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)

    logger.info(f"Saved distillation result to {out_path}")
    print(f"Saved distillation result to {out_path}")


if __name__ == '__main__':
    main()
