"""Small shared helpers."""
import re
from pathlib import Path


def highest_epoch(dir_path=".", max_epoch=None):
    """Return ``(epoch, path)`` of the highest-numbered ``model_epoch<N>.torch`` in ``dir_path``.

    The trainer only saves when validation loss improves, so this is the best checkpoint.
    ``max_epoch`` ignores checkpoints after that epoch. Returns ``(None, None)`` if none exist.
    """
    pat = re.compile(r"^model_epoch(\d+)\.torch$")
    return max(
        (
            (int(m.group(1)), p)
            for p in Path(dir_path).iterdir()
            if (m := pat.match(p.name))
            and (max_epoch is None or int(m.group(1)) <= max_epoch)
        ),
        default=(None, None),
    )
