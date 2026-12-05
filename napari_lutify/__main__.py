from argparse import ArgumentParser
from pathlib import Path

import napari
import numpy as np
import tifffile
from qtpy.QtWidgets import QApplication

from ._reader import PLUGIN_NAME


def write_demo(path, seed=13):
    """Write a small two-channel, three-plane example for trying the browser."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:230, :270]
    stack = rng.poisson(20, (3, 2, *y.shape)).astype(float)
    for z in range(3):
        for cy, cx in ((64, 56), (157, 88), (104, 178), (159, 225)):
            dx, dy = x - cx, y - cy - 2 * z
            radius = np.sqrt(dx**2 / 1.8 + dy**2)
            stack[z, 0] += 760 * np.exp(-((radius - 23 - z) / 5.5) ** 2)
            stack[z, 1] += 630 * np.exp(-((dx - 4)**2 + (dy + 3)**2) / (170 + 40 * z))
        for _ in range(24):
            cy, cx = rng.uniform([15, 15], [215, 255])
            stack[z, 1] += rng.uniform(150, 450) * np.exp(-((x - cx)**2 + (y - cy)**2) / 9)
    tifffile.imwrite(
        path, stack.astype('uint16'), ome=True, photometric='minisblack',
        metadata={'axes': 'ZCYX', 'Channel': {'Name': ['488', '561']}},
    )
    return path


def main():
    parser = ArgumentParser(prog=PLUGIN_NAME, description='Browse microscopy files and channels in napari.')
    parser.add_argument('paths', nargs='*')
    parser.add_argument('--demo', action='store_true')
    options = parser.parse_args()
    paths = options.paths
    if options.demo:
        path = Path('.preview') / 'two-channel-demo.ome.tif'
        if not path.exists():
            write_demo(path)
        paths = [str(path.resolve()), *paths]
    viewer = napari.Viewer(title=PLUGIN_NAME, show_welcome_screen=True)
    _dock, browser = viewer.window.add_plugin_dock_widget(PLUGIN_NAME)
    QApplication.processEvents()
    browser.open_paths(paths)
    napari.run()


if __name__ == '__main__':
    main()
