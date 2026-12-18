# Third-party code notices

## Prologue

SP-AR builds on Prologue's joint training code, released under the
[Apache License 2.0](LICENSE). The original attribution is reproduced below.

```text
Tokenizer Joint Training
Copyright 2026 Bowen Zheng, The Chinese University of Hong Kong, Shenzhen
```

## Image dataset and preprocessing

[`sp_ar/dataset.py`](sp_ar/dataset.py) adapts the [StyleGAN3](https://github.com/NVlabs/stylegan3)
loader for labeled ImageNet class directories and retains the
[CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/).

- Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
- Modified work Copyright (c) 2026 Bowen Zheng, The Chinese University of Hong Kong, Shenzhen.

### OpenAI guided-diffusion

The center and random crop routines in `sp_ar/dataset.py` adapt
[OpenAI's image preprocessing code](https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126).
The [upstream MIT license](https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/LICENSE)
is reproduced below.

```text
MIT License

Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## PatchGAN and LPIPS

- `NLayerDiscriminator` in [`sp_ar/model_gan.py`](sp_ar/model_gan.py) adapts
  the [PyTorch CycleGAN and pix2pix discriminator](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/models/networks.py).
  The [upstream BSD notices](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/LICENSE)
  are [included here](LICENSES/pytorch-CycleGAN-and-pix2pix.txt).
- [`sp_ar/model_lpips.py`](sp_ar/model_lpips.py) adapts VGG16 LPIPS from
  [PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity)
  under the [BSD 2-Clause license](resources/licenses/LPIPS-BSD-2-Clause.txt).

## FDPT-AR

[`fdpt/`](fdpt/) adapts the post-training implementation from
[FDPT-AR](https://github.com/CVL-UESTC/FDPT-AR) under the
[Apache License 2.0](LICENSE). The [upstream NOTICE](https://github.com/CVL-UESTC/FDPT-AR/blob/main/NOTICE)
credits the authors as follows.

```text
PDFT-AR
Copyright 2026 PDFT-AR authors
```

### FD-Loss

The [Fréchet distance loss](fdpt/losses.py), [feature moments](fdpt/queue.py),
and [feature extractor](fdpt/repr_models.py) adapt code from
[FD-Loss](https://github.com/Jiawei-Yang/FD-Loss).
The [upstream MIT license](https://github.com/Jiawei-Yang/FD-Loss/blob/main/LICENSE)
is reproduced below.

```text
MIT License

Copyright (c) 2026 FD-Loss Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Resources

For pretrained weights and reference statistics, see [resource sources and licenses](resources/SOURCES.md).
