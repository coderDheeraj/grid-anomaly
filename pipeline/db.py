import duckdb

from . import config


def connect(read_only: bool = False):
    return duckdb.connect(str(config.DB_PATH), read_only=read_only)


def query(sql: str, params=None):
    con = connect()
    try:
        return con.execute(sql, params or []).df()
    finally:
        con.close()
