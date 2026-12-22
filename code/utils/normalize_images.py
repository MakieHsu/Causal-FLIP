import argparse
import os
from PIL import Image


IMG_EXT = (".png", ".jpg", ".jpeg")


def _iter_images(root: str):
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith(IMG_EXT):
                yield os.path.join(dirpath, fn)


def _save_png(im: Image.Image, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    im.save(out_path, format="PNG", optimize=True)


def main():
    parser = argparse.ArgumentParser(description="Normalize dataset images (RGB + resize/crop + re-encode)")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--out_root", type=str, required=True)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--center_crop", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    in_root = os.path.abspath(args.root)
    out_root = os.path.abspath(args.out_root)
    size = int(args.size)

    n = 0
    bad = 0
    for in_path in _iter_images(in_root):
        rel = os.path.relpath(in_path, in_root)
        rel_no_ext = os.path.splitext(rel)[0] + ".png"
        out_path = os.path.join(out_root, rel_no_ext)

        if args.skip_existing and os.path.exists(out_path):
            continue

        try:
            with Image.open(in_path) as im:
                im = im.convert("RGB")
                if args.center_crop:
                    w, h = im.size
                    m = min(w, h)
                    left = (w - m) // 2
                    top = (h - m) // 2
                    im = im.crop((left, top, left + m, top + m))
                if size > 0:
                    im = im.resize((size, size), resample=Image.BICUBIC)
                _save_png(im, out_path)
            n += 1
        except Exception:
            bad += 1

    print(f"Input root:  {in_root}")
    print(f"Output root: {out_root}")
    print(f"Converted:   {n}")
    print(f"Failed:      {bad}")


if __name__ == "__main__":
    main()
