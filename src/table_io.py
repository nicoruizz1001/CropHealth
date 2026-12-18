"""Stage table writes on the destination filesystem before replacing published files."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def staged_table(frame, path, **kwargs):
    """Publish on successful exit. Nest contexts to control replacement order."""
    with TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        if path.suffix == ".parquet":
            frame.to_parquet(tmp, index=False, engine="pyarrow")
        else:
            frame.to_csv(tmp, index=False, date_format="%Y-%m-%d", float_format="%.6f", **kwargs)
        yield
        tmp.replace(path)


def write(frame, path, **kwargs):
    with staged_table(frame, path, **kwargs):
        pass
