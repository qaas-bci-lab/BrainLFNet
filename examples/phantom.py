"""Create a synthetic software fixture. No MRI or participant data are used."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

CONFIG = Path(__file__).resolve().parents[1] / "checkpoints/model_config.json"
NAMES = json.loads(CONFIG.read_text(encoding="utf-8"))["electrodes"]
SHAPE = (96, 112, 96)


def layout():
    """Schematic cap positions for this phantom only, not a registration method."""
    coords = {}
    for prefix, row, width, span in [
        ("Fp", .93, 3, .32), ("AF", .77, 5, .62), ("F", .53, 11, .85),
        ("FT", .27, 11, .94), ("T", 0, 9, .98), ("TP", -.27, 9, .94),
        ("P", -.54, 11, .84), ("PO", -.76, 7, .65), ("O", -.91, 5, .48),
        ("I", -.99, 1, 0),
    ]:
        start = len(coords)
        for j, x in enumerate(np.linspace(-span, span, width)):
            if prefix == "O":
                x = (-.24, 0, .24, -.48, .48)[j]
            y = row * (1 - .25 * x**2)
            assert x*x + y*y < 1
            coords[NAMES[start+j]] = (float(x), float(y))
        assert NAMES[start].startswith(prefix)
    assert len(coords) == 72
    return coords


def make_phantom():
    x, y, z = np.ogrid[tuple(slice(0, n) for n in SHAPE)]
    x, y, z = (x - 47.5) / 42, (y - 55.5) / 50, (z - 42) / 43
    radius = np.sqrt(x*x + y*y + z*z)
    head = np.zeros(SHAPE, np.uint8)
    for label, limit in [(5, 1.), (4, .92), (3, .83)]:
        head[radius < limit] = label
    # Two lobes, stylized sulci and paired ventricular cavities.
    u = np.abs(x) + .012 * np.sin(13*y + 5*z)
    theta = np.arctan2(y, x)
    angle = 17*theta + 1.2*np.cos(34*theta + 5*z) + 1.8*np.sin(8*z)
    grooves = .14 * ((np.sin(angle) + 1) / 2)**5 + .024*np.sin(7*theta - z)
    cortex = radius + grooves * np.clip(radius / .7, 0, 1)
    lobes = (u > .022 + .006*np.cos(19*y)) | (np.abs(y) < .15)
    head[(cortex < .80) & lobes & (radius < .815)] = 2
    head[(cortex + .055*np.sin(25*u + 17*y + 6*z) < .665) & lobes] = 1
    vent = ((u - .10 - .8*y*y) / .046)**2 + (y/.36)**2 + (z/.20)**2
    head[vent < 1] = 3
    cap = np.zeros_like(head)
    for i, (cx, cy) in enumerate(layout().values(), 1):
        cz = np.sqrt(1 - cx*cx - cy*cy)
        d2 = (x - cx)**2 + (y - cy)**2 + (z - cz)**2
        cap[(radius >= 1) & (radius < 1.07) & (d2 < .093**2)] = i
    assert np.array_equal(np.unique(cap), np.arange(73))
    return head, cap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    head, cap = make_phantom()
    folder.mkdir(parents=True, exist_ok=False)
    for name, array in [("tissue", head), ("electrodes", cap)]:
        img = nib.Nifti1Image(array, np.eye(4))
        img.header.set_xyzt_units("mm")
        nib.save(img, folder / (name + ".nii.gz"))


if __name__ == "__main__":
    main()
