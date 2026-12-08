"""Shared fixtures of the frame input admission suites: the filler that prices a frame
without ever being read, and a probe runner for child processes."""

UNREADABLE = '''
class FillerRead(Exception):
    """Raised by every read of a filler's values."""

class Unreadable:
    """A float64 array-like of `rows` rows priced at eight bytes a row, refused (nothing
    allocated: no sequence of values) when its column is built — a filler leaving the
    frame `spare` bytes. Every read of its values raises `FillerRead`: no memory backs
    the rows it declares."""
    dtype = np.dtype("float64")
    ndim = 1
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return self.rows
    def __iter__(self):
        raise FillerRead("a filler is never read")
    def __array__(self, dtype=None, copy=None):
        raise FillerRead("a filler is never read")
    def tolist(self):
        raise FillerRead("a filler is never read")

class UnreadableFlags(Unreadable):
    """`Unreadable` declaring bool rows: priced at one byte a row."""
    dtype = np.dtype("bool")

class UnreadableText(Unreadable):
    """`Unreadable` declaring one-character text rows: a string column's offsets and
    four bytes a row, which a cast to `str` keeps."""
    dtype = np.dtype("U1")
'''

# What every read of a filler raises, as a probe prints it.
FILLER_READ = 'FillerRead: a filler is never read'
