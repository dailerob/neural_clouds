"""Volumes for the viewer as 8-bit greyscale PNG slice atlases (numpy + zlib only, so Blender's Python can run it).

A box of uint8 density [x][y][z] becomes one image: z-slices tiled left to right, top to bottom, `cols` per row,
each slice cx wide and cy tall, row y = 0 at the top of its tile. PNG is lossless, deflate-compressed like gzip,
and static hosts serve it with a standard image type.
"""
import struct
import zlib

import numpy as np


def atlas_layout(cx, cy, cz):
    cols = max(1, int(np.ceil(np.sqrt(cz * cy / cx))))
    while cols * cx > 16384:
        cols -= 1
    rows = -(-cz // cols)
    return cols, rows


def to_atlas(u8):
    cx, cy, cz = u8.shape
    cols, rows = atlas_layout(cx, cy, cz)
    img = np.zeros((rows * cy, cols * cx), np.uint8)
    for z in range(cz):
        r, c = divmod(z, cols)
        img[r * cy:(r + 1) * cy, c * cx:(c + 1) * cx] = u8[:, :, z].T
    return img, cols


def png_bytes(img, level=9):
    h, w = img.shape
    up = np.empty((h, w + 1), np.uint8)                  # filter "Up" on every row: slices are smooth vertically
    up[:, 0] = 2
    up[0, 1:] = img[0]
    up[1:, 1:] = img[1:] - img[:-1]                      # uint8 wraps, as PNG wants
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(up.tobytes(), level)) + chunk(b"IEND", b""))


def write_volume_png(path, u8):
    img, cols = to_atlas(u8)
    data = png_bytes(img)
    with open(path, "wb") as fh:
        fh.write(data)
    return cols, len(data)
