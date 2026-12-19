"""ChromaDB needs SQLite 3.35 or newer.

Some Linux hosts ship an older SQLite. If so, swap in the `pysqlite3-binary`
package (listed in requirements.txt for Linux). On newer systems this does nothing.
"""

import sqlite3
import sys

if sqlite3.sqlite_version_info < (3, 35, 0):
    try:
        __import__("pysqlite3")
        sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
    except ImportError:
        pass
