"""
db_setup.py — Database connection and helper utilities

Reads credentials from .env file ONLY.
Shell environment variables are intentionally ignored so they
don't override your .env settings.
"""
import os
import mysql.connector
from mysql.connector import Error
from pathlib import Path


def _load_env() -> dict:
    """
    Manually parse the .env file so shell env vars CANNOT interfere.
    Falls back to defaults only if the key is absent from .env.
    """
    defaults = {
        "DB_HOST"    : "localhost",
        "DB_PORT"    : "3306",
        "DB_USER"    : "root",
        "DB_PASSWORD": "smartant",
        "DB_NAME"    : "india_states_db",
    }

    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        with open(env_path, "r") as f:
            for line in f:
                line = line.strip()
                # skip blank lines and comment lines
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, _, val = line.partition("=")
                    key = key.strip()
                    # strip inline comments (e.g.  VALUE=foo  # comment)
                    val = val.split("#")[0].strip()
                    if key in defaults:
                        defaults[key] = val
    return defaults


def get_connection():
    """Return a live MySQL connection using credentials from .env only."""
    cfg = _load_env()

    env_path = Path(__file__).parent.parent / ".env"
    if not env_path.exists():
        raise ConnectionError(
            "❌ .env file not found!\n\n"
            "   Fix:\n"
            "     cp .env.example .env\n"
            "   Then edit .env and set DB_PASSWORD=your_mysql_password"
        )

    try:
        conn = mysql.connector.connect(
            host    = cfg["DB_HOST"],
            port    = int(cfg["DB_PORT"]),
            user    = cfg["DB_USER"],
            password= cfg["DB_PASSWORD"],
            database= cfg["DB_NAME"],
        )
        return conn
    except Error as e:
        if e.errno == 1049:   # Unknown database
            raise ConnectionError(
                f"❌ Database '{cfg['DB_NAME']}' does not exist.\n\n"
                f"   Fix — create it first:\n"
                f"     python setup_db.py\n"
            )
        if e.errno == 1045:   # Access denied
            raise ConnectionError(
                f"❌ Access denied for user '{cfg['DB_USER']}'.\n\n"
                f"   Fix — update DB_PASSWORD in your .env file."
            )
        raise ConnectionError(f"❌ Cannot connect to MySQL: {e}")


def fetch_all_states(conn):
    """Return all rows from the `states` table as a list of dicts."""
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT * FROM states ORDER BY state_name")
    rows = cursor.fetchall()
    cursor.close()
    return rows


def execute_query(conn, sql: str, params: tuple = ()):
    """Execute a SELECT query and return results as list of dicts."""
    cursor = conn.cursor(dictionary=True)
    cursor.execute(sql, params)
    rows = cursor.fetchall()
    cursor.close()
    return rows
