# Urban1K long-text graph pilot

Graph stats per description: 6.1 sentences, 24.3 nodes, 14.5 triples/attributes; 100% have at least one triple.

R@1 (i2t / t2i), 1000-image gallery. Fusion uses a = 0.5 (no tuning).

| Text representation | CLIP B/32 | CLIP B/16 | Long-CLIP-B |
|---|---|---|---|
| full | 61.2 / 46.9 | 67.7 / 53.4 | 79.3 / 79.4 |
| sent | 39.7 / 27.5 | 42.1 / 31.2 | 57.5 / 65.4 |
| nodes | 21.4 / 5.2 | 23.0 / 5.5 | 29.4 / 21.3 |
| triples | 24.1 / 11.7 | 22.8 / 12.7 | 30.4 / 36.3 |
| graph | 26.3 / 8.0 | 26.9 / 8.5 | 34.8 / 31.3 |
| full+sent | 60.7 / 43.7 | 65.1 / 49.6 | 76.2 / 80.4 |
| full+nodes | 52.4 / 39.7 | 58.3 / 42.5 | 75.4 / 76.7 |
| full+graph | 53.2 / 40.3 | 59.5 / 43.9 | 75.3 / 77.9 |
| full+graph_rand | 45.0 / 29.6 | 51.0 / 31.5 | 56.6 / 56.4 |
| full+sent+graph | 57.1 / 43.0 | 62.2 / 47.3 | 76.5 / 79.9 |

Paired bootstrap, mean R@1 difference (avg of i2t and t2i), 95% CI:

- clip_b32: full+graph vs full+sent: -5.45 [-6.80, -4.05]
- clip_b32: full+graph vs full: -7.30 [-9.10, -5.65]
- clip_b32: full+sent+graph vs full+sent: -2.15 [-3.10, -1.25]
- clip_b32: full+graph vs full+graph_rand: +9.45 [+7.95, +10.90]
- clip_b16: full+graph vs full+sent: -5.65 [-7.15, -4.20]
- clip_b16: full+graph vs full: -8.85 [-10.70, -7.00]
- clip_b16: full+sent+graph vs full+sent: -2.60 [-3.60, -1.60]
- clip_b16: full+graph vs full+graph_rand: +10.45 [+9.00, +11.95]
- longclip_b16: full+graph vs full+sent: -1.70 [-3.10, -0.25]
- longclip_b16: full+graph vs full: -2.75 [-4.10, -1.30]
- longclip_b16: full+sent+graph vs full+sent: -0.10 [-1.05, +0.85]
- longclip_b16: full+graph vs full+graph_rand: +20.10 [+18.05, +22.15]
