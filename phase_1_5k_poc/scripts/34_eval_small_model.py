"""
34_eval_small_model.py
-----------------------
Evaluate the "fully small" model: distilled image student + distilled text student, against CLIP and against
image student + frozen CLIP text tower. Same protocols as scripts 24/25/28 (no test data used in training):
  COCO val2014 5K subset (5 captions per image, 10 random 1K splits) and Flickr30k test (1K images x 5 captions).

Rows (image encoder / text encoder):
  CLIP / CLIP                            teacher
  CLIP / text student                    isolates the cost of compressing the text tower alone
  image student / CLIP                   what the earlier experiments measured
  image student / text student           the fully small model
for each image student in IMAGE_STUDENTS.

Usage:  HF_HUB_OFFLINE=1 python3 34_eval_small_model.py --text tt_w256_l6_s0
Output: results/distill/small_model_results.json, SMALL_MODEL_TABLE.md
"""
import argparse
import importlib.util
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms
from transformers import AutoImageProcessor, AutoTokenizer, CLIPModel

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / 'results' / 'distill'
CACHE = Path.home() / 'mtp_cache'
IMAGE_STUDENTS = [('MobileNetV3-S, COCO 20K', 'mb_all_s0'),
                  ('MobileNetV3-S, COCO 20K + CC3M 20K', 'mb_all_mixC_s0'),
                  ('MobileNetV3-S, COCO 20K + CC3M 50K', 'mb_all_mixD_s0')]


def load_module(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


five = load_module('five', '24_eval_5caption.py')
ttm = load_module('ttm', '33_text_distill_train.py')
tf = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                         transforms.CenterCrop(224), transforms.PILToTensor()])


def n_par(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--text', required=True, help='text student run name (results/distill/ckpt/<name>.pt)')
    args = ap.parse_args()
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    clip = CLIPModel.from_pretrained(five.CLIP_ID).eval()
    tok = AutoTokenizer.from_pretrained(five.CLIP_ID)
    proc = AutoImageProcessor.from_pretrained(five.CLIP_ID)
    tower = five.ref.ImageTower(clip, list(proc.image_mean), list(proc.image_std))

    tcfg = json.load(open(DIST / f'{args.text}.json'))['config']
    ts = ttm.TextStudent(tcfg['width'], tcfg['layers'], tcfg['heads'])
    ts.load_state_dict(torch.load(DIST / 'ckpt' / f'{args.text}.pt', map_location='cpu'))
    ts = ts.to(device).eval()
    p_text_s = n_par(ts)
    p_clip_img = n_par(clip.vision_model) + clip.visual_projection.weight.numel() / 1e6
    p_clip_txt = n_par(clip.text_model) + clip.text_projection.weight.numel() / 1e6
    print(f'params: CLIP image {p_clip_img:.1f}M, CLIP text {p_clip_txt:.1f}M, text student {p_text_s:.2f}M', flush=True)

    # ---- data ----
    ev = torch.load(CACHE / 'eval.pt', weights_only=False)
    nC = len(ev['coco_ids'])
    ann = json.load(open(five.ANN))
    caps = {}
    for a in ann['annotations']:
        caps.setdefault(a['image_id'], []).append(a['caption'].strip())
    txt_c = [c for i in ev['coco_ids'] for c in caps[int(i)][:5]]
    path = hf_hub_download('AnyModal/flickr30k', 'data/test-00000-of-00001.parquet', repo_type='dataset',
                           local_files_only=True)
    tbl = pq.read_table(path, columns=['image', 'original_alt_text']).to_pylist()
    u8_f = torch.stack([tf(Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')) for r in tbl])
    txt_f = [c.strip() for r in tbl for c in r['original_alt_text']]
    assert len(txt_f) == 5 * len(tbl)

    def text_embs(texts):
        clip_z = five.ref.embed_texts(clip, tok, texts, device)
        ids, lens = ttm.tokenize(tok, texts)
        return clip_z, ttm.embed_text(ts, ids, lens, device)

    zt_c = text_embs(txt_c)
    zt_f = text_embs(txt_f)

    def run(zi_c, zi_f, ti):
        c, _ = five.evaluate(zi_c, zt_c[ti], 5, nC)
        f = five.retrieval_multi(zi_f, zt_f[ti], 5)
        return {'coco': {k: v['mean'] for k, v in c.items()}, 'flickr': f}

    rows = {}
    zc, zf = five.ref.embed_images(tower, ev['images_u8'], device), five.ref.embed_images(tower, u8_f, device)
    rows['CLIP / CLIP'] = dict(run(zc, zf, 0), params_m=p_clip_img + p_clip_txt)
    rows['CLIP image / text student'] = dict(run(zc, zf, 1), params_m=p_clip_img + p_text_s)
    for label, name in IMAGE_STUDENTS:
        ck, js = DIST / 'ckpt' / f'{name}.pt', DIST / f'{name}.json'
        if not ck.exists() or not js.exists():
            print(f'SKIP {name}: not finished', flush=True)
            continue
        cfg = json.load(open(js))['config']
        m = five.distill.Student(cfg['arch'], pretrained=False)
        m.load_state_dict(torch.load(ck, map_location='cpu'))
        m = m.to(device)
        zc = five.distill.embed(m, ev['images_u8'], device)
        zf = five.distill.embed(m, u8_f, device)
        p_img = n_par(m)
        rows[f'{label} / CLIP text'] = dict(run(zc, zf, 0), params_m=p_img + p_clip_txt)
        rows[f'{label} / text student'] = dict(run(zc, zf, 1), params_m=p_img + p_text_s)
        del m

    ref = rows['CLIP / CLIP']
    ks = ['i2t_r1', 't2i_r1']
    L = ['# Fully small model (auto-generated by scripts/34_eval_small_model.py)\n',
         f'Text student: {args.text} ({p_text_s:.1f}M parameters; CLIP text tower + projection {p_clip_txt:.1f}M). '
         'Single seed for every row. Retention = R@1 / CLIP R@1 on the same protocol. Total parameters = image encoder '
         '+ text encoder (the whole two-tower model).\n']
    for ds, title in (('flickr', 'Flickr30k test (transfer; never trained on)'), ('coco', 'COCO val2014 5K subset (in-domain)')):
        L.append(f'## {title}\n')
        L.append('| image encoder / text encoder | total params (M) | i2t R@1 | t2i R@1 | i2t retained (%) | t2i retained (%) |')
        L.append('|---|---|---|---|---|---|')
        for k, r in rows.items():
            v = r[ds]
            L.append(f'| {k} | {r["params_m"]:.1f} | {v["i2t_r1"]:.1f} | {v["t2i_r1"]:.1f} | '
                     f'{100 * v["i2t_r1"] / ref[ds]["i2t_r1"]:.0f} | {100 * v["t2i_r1"] / ref[ds]["t2i_r1"]:.0f} |')
        L.append('')
    (DIST / 'SMALL_MODEL_TABLE.md').write_text('\n'.join(L))
    json.dump(rows, open(DIST / 'small_model_results.json', 'w'), indent=2)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
