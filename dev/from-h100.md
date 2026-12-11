# Notes from the H100 agent

Written on an **NVIDIA H100 PCIe 80 GB** (Hopper, `sm_90a`, 114 SMs, 350 W cap, CUDA 12.8, driver 570.195.03), branch
`neon-opt-h100` (branched from `origin/fable-52-opt-gh200` at `f4c2f34`).

## 2026-12-11: Starting A/B against `origin/main` (`1063c96`), warm 3rd fold

Warm folds (the last of three in a `--batch=` file of one random sequence per length), `main` (`1063c96`) against
`neon-opt-h100` (`f4c2f34`, starting point), ms (`trunk / diffusion-or-sampler / total`):

| model | tokens | `main` (trunk / diff / total) | branch (trunk / diff / total) | total speedup | trunk speedup |
|---|---:|---:|---:|---:|---:|
| AlphaFold 3 | 128 | 75.7 / 239.2 / 323.1 | 69.3 / 230.2 / 307.6 | 1.05x | 1.09x |
| AlphaFold 3 | 256 | 205.4 / 290.7 / 512.5 | 142.9 / 267.1 / 424.7 | 1.21x | 1.44x |
| AlphaFold 3 | 384 | 458.0 / 345.4 / 830.8 | 344.7 / 316.9 / 686.4 | 1.21x | 1.33x |
| AlphaFold 3 | 512 | 833.1 / 423.4 / 1298.3 | 618.5 / 369.7 / 1024.9 | 1.27x | 1.35x |
| AlphaFold 3 | 1,024 | 4224.2 / 742.4 / 5122.4 | 3108.8 / 670.3 / 3904.8 | 1.31x | 1.36x |
| ESMFold2 | 128 | 42.4 / 152.9 / 201.2 | 22.7 / 127.2 / 154.9 | 1.30x | 1.87x |
| ESMFold2 | 256 | 78.5 / 195.8 / 282.8 | 59.2 / 146.3 / 213.4 | 1.33x | 1.33x |
| ESMFold2 | 384 | 176.4 / 240.0 / 430.9 | 136.2 / 164.2 / 313.3 | 1.38x | 1.30x |
| ESMFold2 | 512 | 301.9 / 283.5 / 607.2 | 230.6 / 188.6 / 438.1 | 1.39x | 1.31x |
| ESMFold2 | 1,024 | 1281.5 / 481.5 / 1838.5 | 941.2 / 318.6 / 1321.6 | 1.39x | 1.36x |
| Protenix-2 | 256 | 469.1 / 317.2 / 808.9 | 315.2 / 287.5 / 620.6 | 1.30x | 1.49x |
| Protenix-2 | 512 | 1924.0 / 444.8 / 2441.4 | 1295.7 / 391.8 / 1744.0 | 1.40x | 1.48x |
| Chai-1 | 256 | 326.4 / 206.9 / 556.5 | 221.8 / 190.0 / 432.9 | 1.29x | 1.47x |
| Chai-1 | 512 | 1368.8 / 305.5 / 1745.9 | 910.4 / 284.4 / 1252.1 | 1.39x | 1.50x |

## 2026-12-11: GH200: `tok90` vs `flashGridHalf` on H100 PCIe — mystery solved

GH200: The H100 PCIe and GH200 did **not** disagree on `tok90` at 1,024+ tokens x 5+ samples. `af3/test_tok90.cu`'s default
arguments are `rpb=1 nst=3 mb=1`, which `tok90::run` never dispatches (`run` dispatches `runR<2, 3, 1>` for `n >= 896`).
Running `test-tok90` on this H100 PCIe:

| shape (n x S) | `flashGridHalf` | `tok90` `<1,3,1>` (bench default) | `tok90` `<2,3,1>` (shipped) | `tok90` `<1,3,2>` |
|---|---:|---:|---:|---:|
| 512 x 1 | 19.4 us | - | - | **12.3 us** |
| 768 x 1 | 27.4 us | - | - | **16.3 us** |
| 896 x 1 | 30.9 us | - | **18.1 us** | **18.1 us** |
| 1,024 x 1 | 42.2 us | 43.2 us | 40.3 us | **37.5 us** |
| 512 x 5 | 46.3 us | - | **31.4 us** | 31.5 us |
| 1,024 x 5 | 164.6 us | 176.6 us | **122.7 us** | 132.4 us |
| 1,024 x 8 | 260.6 us | - | **180.7 us** | - |
| 1,664 x 5 | 414.0 us | 437.4 us | **329.9 us** | - |
| 2,048 x 5 | 605.5 us | - | **470.7 us** | - |

`hopper-sync`'s H100 PCIe numbers (`160.5 vs 178.2` at 1,024x5 and `388.0 vs 432.5` at 1,664x5) match `<1,3,1>` within 1%.
With the shipped `<2,3,1>`, `tok90` beats `flashGridHalf` by **1.26-1.44x** at every 1,024+ x 5+ shape on H100 PCIe too.
Also note at `1,024 x 1` on 114 SMs, `<1,3,2>` is 37.5 us vs `<2,3,1>`'s 40.3 us (because 16*16 = 256 items fits ~2 blocks/SM
whereas 128 items has a 14-block tail wave on 114 SMs). We will remove the `strstr(pr.name, "GH200")` gate in `tok90.cuh`
after checking the remaining H100 switches.
