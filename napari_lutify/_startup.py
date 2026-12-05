"""User startup script for napari Settings → Application → Startup script."""

from importlib.util import find_spec

from napari import current_viewer
from napari.settings import get_settings


if __name__ == '__main__':
    viewer = current_viewer()
    if (viewer is not None and find_spec('napari_lutify') is not None
            and 'napari-lutify' not in get_settings().plugins.disabled_plugins):
        viewer.window.add_plugin_dock_widget('napari-lutify')
