"""Models. Importing this package registers them in ``ModelRegistry`` under their CLI names:

| Paper name | CLI name    | Class               |
|------------|-------------|---------------------|
| LateFusion | r18_wc      | LateFusionRegressor |
| CoordConv  | coordConv   | CoordConvRegressor  |
| BiasField  | biasField   | BiasFieldRegressor  |
| GeoConv    | geoconv     | GeoConvRegressor    |
| ViT-SatCLIP late fusion, L=10 | vit_satclip_l10 | ViTSatCLIPL10 |
| ViT-SatCLIP late fusion, L=40 | vit_satclip_l40 | ViTSatCLIPL40 |
| ViT coordinate token          | vit_coordtoken  | ViTCoordToken |

See ``base.py`` for how to add a model.
"""
from .base import CoordRegressor  # noqa: F401
from .late_fusion import LateFusionRegressor  # noqa: F401
from .coordconv import CoordConvRegressor  # noqa: F401
from .biasfield import BiasFieldRegressor  # noqa: F401
from .geoconv import GeoConvRegressor  # noqa: F401
from .vit import ViTCoordToken, ViTSatCLIPL10, ViTSatCLIPL40  # noqa: F401
