"""Caffe VGG16 (the authors' VGG_ILSVRC_16_layers.caffemodel) as a torchvision VGG16, plus the
preprocessing of IVSNtopdown_30_31_*.lua in kreimanlab/VisualSearchZeroShot.

The weights are an external 553 MB file, NOT in this repo. Default location:
    ~/fyp/reference/caffevgg16/VGG_ILSVRC_16_layers.caffemodel
(override with the CAFFE_VGG16 environment variable). Download link, from the README of
kreimanlab/VisualSearchZeroShot ("Download the caffe VGG16 model from HERE"):
    https://drive.google.com/open?id=1AEJse0liaT8uJoLmImqhyJN2y2_6mDsJ
e.g. `uvx gdown 1AEJse0liaT8uJoLmImqhyJN2y2_6mDsJ` (553,432,081 bytes).

The .caffemodel is a protobuf NetParameter. It is read here with a minimal wire-format reader
(no caffe, no protobuf package, no pickle). Only the conv layers' blobs are used.
Lua preprocessing: image in [0, 1] -> channels permuted to BGR -> x 256 -> minus
(103.939, 116.779, 123.68). Pooling uses ceil mode, as loadcaffe builds it.
Check of the loading: on 40 natural-design target images, Caffe top-1 equals torchvision top-1
in 26 and lies in torchvision's top 5 in 33 (wrong channel order or layout gives ~0).
"""
import os

import numpy as np
import torch
from torchvision import models

CAFFEMODEL = os.environ.get(
    "CAFFE_VGG16", os.path.expanduser("~/fyp/reference/caffevgg16/VGG_ILSVRC_16_layers.caffemodel"))
CAFFE_URL = "https://drive.google.com/open?id=1AEJse0liaT8uJoLmImqhyJN2y2_6mDsJ"
MEAN_BGR = torch.tensor([103.939, 116.779, 123.68]).view(3, 1, 1)


def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1
        r |= (c & 0x7F) << s; s += 7
        if c < 0x80:
            return r, i


def _fields(b):
    """Yield (field number, wire type, value) of one message; value is bytes for wire type 2."""
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 1:
            v = b[i:i + 8]; i += 8
        elif wt == 2:
            L, i = _varint(b, i); v = b[i:i + L]; i += L
        elif wt == 5:
            v = b[i:i + 4]; i += 4
        else:
            raise ValueError(f"wire type {wt}")
        yield f, wt, v


def _blob(b):
    dims, legacy, data = [], {}, []
    for f, wt, v in _fields(b):
        if f in (1, 2, 3, 4) and wt == 0:
            legacy[f] = v
        elif f == 5:
            data.append(np.frombuffer(v, "<f4") if wt == 2 else np.frombuffer(v, "<f4"))
        elif f == 7:                                    # BlobShape
            for g, wt2, d in _fields(v):
                if g == 1:
                    if wt2 == 2:
                        j = 0
                        while j < len(d):
                            x, j = _varint(d, j); dims.append(x)
                    else:
                        dims.append(d)
    if not dims:
        dims = [legacy.get(k, 1) for k in (1, 2, 3, 4)]
    return np.concatenate(data).reshape(dims)


def read_caffemodel(path=CAFFEMODEL):
    """{layer name: [blobs]} for every layer with blobs (V1 'layers' = field 2, V2 'layer' = field 100)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Caffe VGG16 weights not found at {path}. They are not in the repo: "
                                f"download them from {CAFFE_URL} (553 MB), or set CAFFE_VGG16.")
    with open(path, "rb") as fh:
        b = fh.read()
    out = {}
    for f, wt, v in _fields(b):
        if f not in (2, 100) or wt != 2:
            continue
        name_f, blob_f = (4, 6) if f == 2 else (1, 7)
        name, blobs = None, []
        for g, wt2, w in _fields(v):
            if g == name_f and wt2 == 2:
                name = w.decode()
            elif g == blob_f and wt2 == 2:
                blobs.append(_blob(w))
        if blobs:
            out[name] = blobs
    return out


CONV_NAMES = ["conv1_1", "conv1_2", "conv2_1", "conv2_2", "conv3_1", "conv3_2", "conv3_3",
              "conv4_1", "conv4_2", "conv4_3", "conv5_1", "conv5_2", "conv5_3"]


def caffe_vgg16():
    """torchvision VGG16 with the Caffe conv weights loaded into .features, ceil-mode pools, eval."""
    layers = read_caffemodel()
    vgg = models.vgg16(weights=None).eval()
    convs = [m for m in vgg.features if isinstance(m, torch.nn.Conv2d)]
    assert len(convs) == len(CONV_NAMES)
    for m, name in zip(convs, CONV_NAMES):
        w, bias = layers[name]
        w = w.reshape(m.weight.shape)                   # (out, in, 3, 3), same layout as Caffe
        assert bias.size == m.bias.numel(), name
        m.weight.data = torch.from_numpy(w.copy())
        m.bias.data = torch.from_numpy(bias.reshape(-1).copy())
    for m in vgg.features:
        if isinstance(m, torch.nn.MaxPool2d):
            m.ceil_mode = True
    for p in vgg.parameters():
        p.requires_grad_(False)
    return vgg, layers


def caffe_input(pil_rgb):
    """Lua preprocess(): [0,1] RGB -> BGR -> x256 -> minus the BGR mean."""
    x = torch.from_numpy(np.asarray(pil_rgb, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return x[[2, 1, 0]] * 256.0 - MEAN_BGR
