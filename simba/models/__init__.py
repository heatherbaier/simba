"""Models. Importing this package registers them in ``ModelRegistry`` under their CLI names:

| Paper name | CLI name    | Class               |
|------------|-------------|---------------------|
| LateFusion | r18_wc      | LateFusionRegressor |
| CoordConv  | coordConv   | CoordConvRegressor  |
| BiasField  | biasField   | BiasFieldRegressor  |
| GeoConv    | geoconv     | GeoConvRegressor    |

See ``base.py`` for how to add a model.
"""
from .base import CoordRegressor  # noqa: F401
from .late_fusion import LateFusionRegressor  # noqa: F401
from .coordconv import CoordConvRegressor  # noqa: F401
from .biasfield import BiasFieldRegressor  # noqa: F401
from .geoconv import GeoConvRegressor  # noqa: F401
