"""
35_longtext_graph_pilot.py
--------------------------
Pilot: do scene graphs help image-text retrieval when the text is LONG?

Part A found no gain from graphs on COCO, where captions are short (avg 2.95 nodes,
0.38 edges). CLIP reads at most 77 tokens, so on long descriptions it never sees the
rest of the text. Hypothesis: a graph built from the FULL description adds information
CLIP's truncated embedding lacks.

Data: Urban1K (1,000 images, one long description each, avg ~107 words).
No training. Each text is turned into one vector, then retrieval is scored.

Text representations (per model):
  full       whole description through the text tower (truncated at the model's limit)
  sent       mean of per-sentence embeddings (simple way to read ALL the text)
  nodes      mean of graph-node embeddings ("large off-white umbrella", ...)
  graph      mean of node + relation-triple embeddings ("patrons sit at tables", ...)
  full+X     normalize(a * full + (1 - a) * X)
  full+graph_rand  same fusion with the graph of a RANDOM other description (control)

Decision rule: graphs are worth pursuing only if full+graph beats full+sent
(same access to the whole text), with a bootstrap CI that excludes 0.

Models: CLIP ViT-B/32 (project model), CLIP ViT-B/16 (Long-CLIP's base),
Long-CLIP-B (ViT-B/16 fine-tuned for 248-token text; reference).

Inputs (read only): ~/mtp_cache/longtext/Urban1k, ~/mtp_cache/longtext/longclip-B.pt
Output: results/longtext/urban1k_pilot.json, results/longtext/URBAN1K_PILOT.md
"""
import importlib.util
import json
import os
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import spacy
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import AutoImageProcessor, AutoTokenizer, CLIPModel

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.path.expanduser('~/mtp_cache/longtext'))
OUT = ROOT / 'results' / 'longtext'
ALPHAS = [round(a, 1) for a in np.arange(0, 1.01, 0.1)]


def load_module(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ref = load_module('ref', '23_eval_reference_model.py')   # ImageTower, embed_images, embed_texts

tf = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.PILToTensor(),
])


# ----------------------------------------------------------------------------
# Graph extraction from long text (spaCy dependency parse)
# ----------------------------------------------------------------------------

GENERIC = {'image', 'picture', 'photo', 'photograph', 'scene', 'view', 'atmosphere', 'composition',
           'mood', 'sense', 'feel', 'impression', 'depiction', 'element', 'detail', 'presence', 'hint',
           'touch', 'focus', 'overall', 'variety', 'array', 'number', 'lot', 'part', 'side', 'kind', 'type'}
DROP_DEP = {'det', 'poss', 'punct', 'predet', 'case'}


class GraphExtractor:
    def __init__(self):
        self.nlp = spacy.load('en_core_web_sm')

    @staticmethod
    def _node_text(chunk):
        toks = [t.text.lower() for t in chunk if t.dep_ not in DROP_DEP and t.pos_ != 'PRON']
        return ' '.join(toks).strip()

    def parse(self, text):
        doc = self.nlp(text)
        nodes = {}                                     # root token index -> node text
        for ch in doc.noun_chunks:
            r = ch.root
            if r.pos_ == 'PRON' or r.lemma_.lower() in GENERIC:
                continue
            t = self._node_text(ch)
            if t:
                nodes[r.i] = t

        def node(tok):
            return nodes.get(tok.i)

        def with_conj(tok):
            out = [tok]
            for c in tok.conjuncts:
                out.append(c)
            return out

        def subjects(verb, depth=0):
            s = [c for c in verb.children if c.dep_ in ('nsubj', 'nsubjpass')]
            res = []
            for x in s:
                if node(x) is None and verb.dep_ in ('relcl', 'acl') and node(verb.head):
                    res.append(verb.head)
                else:
                    res.extend(with_conj(x))
            if not res and verb.dep_ in ('acl', 'relcl') and node(verb.head):
                res = [verb.head]
            if not res and verb.dep_ in ('conj', 'advcl', 'xcomp') and depth < 3 and verb.head.pos_ in ('VERB', 'AUX'):
                res = subjects(verb.head, depth + 1)
            return res

        triples = set()
        attrs = set()
        for tok in doc:
            if tok.pos_ in ('VERB', 'AUX'):
                subs = [s for s in subjects(tok) if node(s)]
                if not subs:
                    continue
                verb = tok.lemma_.lower()
                for c in tok.children:
                    if c.dep_ in ('dobj', 'attr'):
                        for o in with_conj(c):
                            if node(o):
                                rel = 'is' if verb == 'be' else verb
                                triples.update((node(s), rel, node(o)) for s in subs if node(s) != node(o))
                    elif c.dep_ in ('prep', 'agent'):
                        for p in [x for x in c.children if x.dep_ == 'pobj']:
                            for o in with_conj(p):
                                if node(o):
                                    rel = c.text.lower() if verb == 'be' else f'{verb} {c.text.lower()}'
                                    triples.update((node(s), rel, node(o)) for s in subs if node(s) != node(o))
                    elif c.dep_ == 'acomp':
                        attrs.update(f'{node(s)} is {c.text.lower()}' for s in subs)
            elif node(tok):
                for c in tok.children:
                    if c.dep_ == 'prep':
                        for p in [x for x in c.children if x.dep_ == 'pobj']:
                            for o in with_conj(p):
                                if node(o) and node(o) != node(tok):
                                    triples.add((node(tok), c.text.lower(), node(o)))
        sents = [s.text.strip() for s in doc.sents if len(s.text.strip()) > 2]
        node_list = list(dict.fromkeys(nodes.values()))
        triple_txt = [f'{a} {r} {b}' for a, r, b in sorted(triples)] + sorted(attrs)
        return {'sentences': sents, 'nodes': node_list, 'triples': triple_txt}


# ----------------------------------------------------------------------------
# Long-CLIP-B (OpenAI CLIP layout, 248-token text)
# ----------------------------------------------------------------------------

class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.ln_1 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(OrderedDict([('c_fc', nn.Linear(d, 4 * d)), ('gelu', QuickGELU()),
                                              ('c_proj', nn.Linear(4 * d, d))]))
        self.ln_2 = nn.LayerNorm(d)

    def forward(self, x, mask=None):
        y = self.ln_1(x)
        x = x + self.attn(y, y, y, need_weights=False, attn_mask=mask)[0]
        return x + self.mlp(self.ln_2(x))


class Stack(nn.Module):
    def __init__(self, d, layers, h):
        super().__init__()
        self.resblocks = nn.ModuleList([Block(d, h) for _ in range(layers)])

    def forward(self, x, mask=None):
        for b in self.resblocks:
            x = b(x, mask)
        return x


class LongCLIP(nn.Module):
    def __init__(self, sd):
        super().__init__()
        vw = sd['visual.conv1.weight'].shape[0]
        patch = sd['visual.conv1.weight'].shape[-1]
        vl = len({k.split('.')[3] for k in sd if k.startswith('visual.transformer.resblocks.')})
        tw = sd['ln_final.weight'].shape[0]
        tl = len({k.split('.')[2] for k in sd if k.startswith('transformer.resblocks.')})
        self.ctx = sd['positional_embedding'].shape[0]
        n_tok = sd['visual.positional_embedding'].shape[0]

        self.visual = nn.Module()
        self.visual.conv1 = nn.Conv2d(3, vw, patch, patch, bias=False)
        self.visual.class_embedding = nn.Parameter(torch.zeros(vw))
        self.visual.positional_embedding = nn.Parameter(torch.zeros(n_tok, vw))
        self.visual.ln_pre = nn.LayerNorm(vw)
        self.visual.transformer = Stack(vw, vl, vw // 64)
        self.visual.ln_post = nn.LayerNorm(vw)
        self.visual.proj = nn.Parameter(torch.zeros(vw, sd['visual.proj'].shape[1]))

        self.token_embedding = nn.Embedding(*sd['token_embedding.weight'].shape)
        self.positional_embedding = nn.Parameter(torch.zeros(self.ctx, tw))
        self.transformer = Stack(tw, tl, tw // 64)
        self.ln_final = nn.LayerNorm(tw)
        self.text_projection = nn.Parameter(torch.zeros(tw, sd['text_projection'].shape[1]))
        self.register_buffer('causal', torch.full((self.ctx, self.ctx), float('-inf')).triu(1))

        sd = {k: v.float() for k, v in sd.items()}
        # Long-CLIP keeps the first 20 positions from CLIP and learns the rest separately
        pos = sd['positional_embedding'].clone()
        pos[20:] = sd['positional_embedding_res'][20:]
        sd['positional_embedding'] = pos
        drop = {'positional_embedding_res', 'logit_scale', 'input_resolution', 'context_length', 'vocab_size',
                'mask1', 'mask2'}
        missing, unexpected = self.load_state_dict({k: v for k, v in sd.items() if k not in drop}, strict=False)
        missing = [m for m in missing if m != 'causal']
        assert not missing and not unexpected, f'Long-CLIP load: missing {missing} unexpected {unexpected}'

    def encode_image(self, x):
        v = self.visual
        x = v.conv1(x).flatten(2).transpose(1, 2)
        cls = v.class_embedding.expand(x.size(0), 1, -1)
        x = torch.cat([cls, x], 1) + v.positional_embedding
        x = v.transformer(v.ln_pre(x))
        return v.ln_post(x[:, 0]) @ v.proj

    def encode_text(self, ids, lens):
        L = ids.size(1)
        x = self.token_embedding(ids) + self.positional_embedding[:L]
        x = self.ln_final(self.transformer(x, self.causal[:L, :L]))
        return x[torch.arange(x.size(0)), lens - 1] @ self.text_projection


class LongTower(nn.Module):
    def __init__(self, m, mean, std):
        super().__init__()
        self.m = m
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, u8):
        return F.normalize(self.m.encode_image((u8.float() / 255.0 - self.mean) / self.std), dim=-1)


@torch.no_grad()
def long_embed_texts(m, tok, texts, device, bs=128):
    out = []
    for i in range(0, len(texts), bs):
        t = tok(texts[i:i + bs], padding=True, truncation=True, max_length=m.ctx, return_tensors='pt')
        ids, lens = t['input_ids'].to(device), t['attention_mask'].sum(1).to(device)
        out.append(F.normalize(m.encode_text(ids, lens), dim=-1).float().cpu())
    return torch.cat(out)


# ----------------------------------------------------------------------------
# Retrieval
# ----------------------------------------------------------------------------

def hits(zi, zt, k):
    """Per-query hit@k for i2t and t2i (one text per image, aligned by index)."""
    s = zi @ zt.T
    y = torch.arange(len(zi))
    i2t = (s.topk(k, 1).indices == y[:, None]).any(1).float()
    t2i = (s.T.topk(k, 1).indices == y[:, None]).any(1).float()
    return i2t, t2i


def scores(zi, zt):
    r = {}
    for k in (1, 5):
        a, b = hits(zi, zt, k)
        r[f'i2t_r{k}'], r[f't2i_r{k}'] = 100 * a.mean().item(), 100 * b.mean().item()
    return r


def mean_vec(embs, groups, dim):
    out = torch.zeros(len(groups), dim)
    for i, (s, e) in enumerate(groups):
        if e > s:
            out[i] = F.normalize(embs[s:e].mean(0), dim=-1)
    return out


def fuse(a, full, x):
    return F.normalize(a * full + (1 - a) * x, dim=-1)


def r1_mean(zi, zt):
    a, b = hits(zi, zt, 1)
    return (a.mean() + b.mean()).item() * 50


def pick_alpha_2fold(zi, full, x, seed=0):
    """Choose alpha on one half (500-image gallery), report on the other half; average both folds."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(zi), generator=g)
    halves = [perm[:len(zi) // 2], perm[len(zi) // 2:]]
    res, chosen = [], []
    for tr, te in [(halves[0], halves[1]), (halves[1], halves[0])]:
        best = max(ALPHAS, key=lambda a: r1_mean(zi[tr], fuse(a, full[tr], x[tr])))
        chosen.append(best)
        res.append(scores(zi[te], fuse(best, full[te], x[te])))
    return {k: float(np.mean([r[k] for r in res])) for k in res[0]}, chosen


def paired_bootstrap(zi, za, zb, n=2000, seed=0):
    """95% CI of R@1 difference (b - a), averaged over i2t and t2i, resampling queries."""
    ai, at = hits(zi, za, 1)
    bi, bt = hits(zi, zb, 1)
    d = ((bi - ai) + (bt - at)).numpy() * 50
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ----------------------------------------------------------------------------

def main():
    t0 = time.time()
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('device', device, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    cap_dir, img_dir = DATA / 'Urban1k' / 'caption', DATA / 'Urban1k' / 'image'
    ids = sorted(int(p.stem) for p in cap_dir.glob('*.txt'))
    texts = [open(cap_dir / f'{i}.txt').read().strip() for i in ids]
    img_paths = [next(img_dir.glob(f'{i}.*')) for i in ids]
    assert len(ids) == 1000 and len(img_paths) == 1000, 'Urban1K should have 1000 image-caption pairs'
    u8 = torch.stack([tf(Image.open(p).convert('RGB')) for p in img_paths])
    print(f'images {tuple(u8.shape)} | texts {len(texts)} | words/text {np.mean([len(t.split()) for t in texts]):.1f}',
          flush=True)

    gx = GraphExtractor()
    parsed = [gx.parse(t) for t in texts]
    stats = {k: float(np.mean([len(p[k]) for p in parsed])) for k in ('sentences', 'nodes', 'triples')}
    stats['frac_with_triples'] = float(np.mean([len(p['triples']) > 0 for p in parsed]))
    print('graph stats', stats, flush=True)
    print('example nodes  ', parsed[0]['nodes'][:12], flush=True)
    print('example triples', parsed[0]['triples'][:12], flush=True)
    json.dump({'ids': ids, 'parsed': parsed}, open(OUT / 'urban1k_graphs.json', 'w'), indent=1)

    def groups(key):
        g, s = [], 0
        for p in parsed:
            g.append((s, s + len(p[key])))
            s += len(p[key])
        return g, [x for p in parsed for x in p[key]]

    perm_rand = torch.randperm(1000, generator=torch.Generator().manual_seed(1))
    while (perm_rand == torch.arange(1000)).any():
        perm_rand = torch.randperm(1000)

    tok32 = AutoTokenizer.from_pretrained('openai/clip-vit-base-patch32')
    results = {'dataset': 'Urban1K (1000 images, 1 long caption each)', 'graph_stats': stats, 'models': {}}

    for name in ('clip_b32', 'clip_b16', 'longclip_b16'):
        print(f'\n=== {name} ===', flush=True)
        if name == 'longclip_b16':
            m = LongCLIP(torch.load(DATA / 'longclip-B.pt', map_location='cpu')).eval().to(device)
            proc = AutoImageProcessor.from_pretrained('openai/clip-vit-base-patch16')
            zi = ref.embed_images(LongTower(m, list(proc.image_mean), list(proc.image_std)), u8, device)
            enc = lambda xs: long_embed_texts(m, tok32, xs, device)
            limit = m.ctx
        else:
            mid = {'clip_b32': 'openai/clip-vit-base-patch32', 'clip_b16': 'openai/clip-vit-base-patch16'}[name]
            m = CLIPModel.from_pretrained(mid).eval()
            tok = AutoTokenizer.from_pretrained(mid)
            proc = AutoImageProcessor.from_pretrained(mid)
            zi = ref.embed_images(ref.ImageTower(m, list(proc.image_mean), list(proc.image_std)), u8, device)
            enc = lambda xs: ref.embed_texts(m, tok, xs, device)
            limit = 77
        frac_trunc = float(np.mean([len(tok32(t)['input_ids']) > limit for t in texts]))

        full = enc(texts)
        dim = full.size(1)
        reps = {'full': full}
        for key in ('sentences', 'nodes', 'triples'):
            g, flat = groups(key)
            reps[key] = mean_vec(enc(flat), g, dim)
        g_n, flat_n = groups('nodes')
        g_t, flat_t = groups('triples')
        en, et = enc(flat_n), enc(flat_t)
        gr = torch.zeros(1000, dim)
        for i in range(1000):
            v = torch.cat([en[g_n[i][0]:g_n[i][1]], et[g_t[i][0]:g_t[i][1]]])
            gr[i] = F.normalize(v.mean(0), dim=-1) if len(v) else full[i]
        reps['graph'] = gr
        reps['sent'] = reps.pop('sentences')

        r = {'text_limit_tokens': limit, 'frac_texts_truncated': frac_trunc, 'single': {}, 'fused_a05': {},
             'fused_2fold': {}, 'bootstrap_r1_diff': {}}
        for k in ('full', 'sent', 'nodes', 'triples', 'graph'):
            r['single'][k] = scores(zi, reps[k])
        fused = {
            'full+sent': (full, reps['sent']),
            'full+nodes': (full, reps['nodes']),
            'full+graph': (full, reps['graph']),
            'full+graph_rand': (full, reps['graph'][perm_rand]),
            'full+sent+graph': (full, F.normalize(reps['sent'] + reps['graph'], dim=-1)),
        }
        for k, (a_, b_) in fused.items():
            r['fused_a05'][k] = scores(zi, fuse(0.5, a_, b_))
            s2, ch = pick_alpha_2fold(zi, a_, b_)
            r['fused_2fold'][k] = {**s2, 'alpha_chosen': ch}
        z = {k: fuse(0.5, *v) for k, v in fused.items()}
        r['bootstrap_r1_diff']['full+graph vs full+sent'] = paired_bootstrap(zi, z['full+sent'], z['full+graph'])
        r['bootstrap_r1_diff']['full+graph vs full'] = paired_bootstrap(zi, full, z['full+graph'])
        r['bootstrap_r1_diff']['full+sent+graph vs full+sent'] = paired_bootstrap(zi, z['full+sent'], z['full+sent+graph'])
        r['bootstrap_r1_diff']['full+graph vs full+graph_rand'] = paired_bootstrap(zi, z['full+graph_rand'], z['full+graph'])

        print(f'truncated texts: {100 * frac_trunc:.0f}% (limit {limit} tokens)')
        for sec in ('single', 'fused_a05', 'fused_2fold'):
            for k, v in r[sec].items():
                print(f'{sec:11s} {k:18s} i2t R@1 {v["i2t_r1"]:5.1f} R@5 {v["i2t_r5"]:5.1f} | '
                      f't2i R@1 {v["t2i_r1"]:5.1f} R@5 {v["t2i_r5"]:5.1f}', flush=True)
        for k, (d, lo, hi) in r['bootstrap_r1_diff'].items():
            print(f'bootstrap {k:32s} mean R@1 diff {d:+5.2f}  95% CI [{lo:+5.2f}, {hi:+5.2f}]', flush=True)
        results['models'][name] = r
        del m
        if device.type == 'mps':
            torch.mps.empty_cache()

    results['seconds'] = round(time.time() - t0)
    json.dump(results, open(OUT / 'urban1k_pilot.json', 'w'), indent=1)

    lines = ['# Urban1K long-text graph pilot', '',
             f"Graph stats per description: {stats['sentences']:.1f} sentences, {stats['nodes']:.1f} nodes, "
             f"{stats['triples']:.1f} triples/attributes; {100 * stats['frac_with_triples']:.0f}% have at least one triple.",
             '', 'R@1 (i2t / t2i), 1000-image gallery. Fusion uses a = 0.5 (no tuning).', '',
             '| Text representation | CLIP B/32 | CLIP B/16 | Long-CLIP-B |', '|---|---|---|---|']
    rows = [('single', k) for k in ('full', 'sent', 'nodes', 'triples', 'graph')] + \
           [('fused_a05', k) for k in fused]
    for sec, k in rows:
        cells = [f"{results['models'][n][sec][k]['i2t_r1']:.1f} / {results['models'][n][sec][k]['t2i_r1']:.1f}"
                 for n in ('clip_b32', 'clip_b16', 'longclip_b16')]
        lines.append(f'| {k} | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Paired bootstrap, mean R@1 difference (avg of i2t and t2i), 95% CI:', '']
    for n in ('clip_b32', 'clip_b16', 'longclip_b16'):
        for k, (d, lo, hi) in results['models'][n]['bootstrap_r1_diff'].items():
            lines.append(f'- {n}: {k}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]')
    open(OUT / 'URBAN1K_PILOT.md', 'w').write('\n'.join(lines) + '\n')
    print(f'\nDONE in {results["seconds"]} s -> {OUT}', flush=True)


if __name__ == '__main__':
    main()
