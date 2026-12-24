from PIL import Image, ImageFilter, ImageOps


def preprocess(img, strong=False):
    g = ImageOps.autocontrast(ImageOps.exif_transpose(img).convert("L"))
    if g.width < 1000 or strong:
        k = (1600 if strong else 1000) / g.width
        g = g.resize((int(g.width * k), int(g.height * k)), Image.LANCZOS)
    return g.filter(ImageFilter.MedianFilter(3)) if strong else g
