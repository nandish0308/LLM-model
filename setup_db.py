#!/usr/bin/env python3
"""
setup_db.py — One-click database setup script

Reads database/india_states.sql and creates the database
and all records automatically.

Usage:
  python setup_db.py
  python setup_db.py --host localhost --port 3306 --user root --password secret
"""
import sys
import os
import argparse
import mysql.connector
from mysql.connector import Error


def run_sql_file(conn, filepath: str):
    """
    Execute a multi-statement SQL file.

    Uses a buffered cursor + explicit fetchall() after every statement
    to avoid the 'Unread result found' error that mysql-connector raises
    when a result set is not consumed before the next execute().
    """
    with open(filepath, "r", encoding="utf-8") as f:
        raw = f.read()

    import re
    content = re.sub(r"--[^\n]*", "", raw)

    statements = [s.strip() for s in content.split(";") if s.strip()]

    cursor = conn.cursor(buffered=True)

    for i, stmt in enumerate(statements, 1):
        try:
            cursor.execute(stmt)
            try:
                cursor.fetchall()
            except Exception:
                pass
        except Error as e:
            if e.errno in (1007,):
                continue
            print(f"Statement {i} failed ({e.errno}): {e.msg}")
            print(f"SQL: {stmt[:80]}…")
            raise

    conn.commit()
    cursor.close()


def main():
    parser = argparse.ArgumentParser(description="Setup India States MySQL database")
    parser.add_argument("--host",     default="localhost")
    parser.add_argument("--port",     default=3306, type=int)
    parser.add_argument("--user",     default="root")
    parser.add_argument("--password", default="", help="MySQL password")
    parser.add_argument("--no-dotenv", action="store_true",
                        help="Skip .env file, use CLI args only")
    args = parser.parse_args()

    if not args.no_dotenv:
        try:
            from dotenv import load_dotenv
            load_dotenv()
            args.host     = os.getenv("DB_HOST", args.host)
            args.port     = int(os.getenv("DB_PORT", args.port))
            args.user     = os.getenv("DB_USER", args.user)
            args.password = os.getenv("DB_PASSWORD", args.password)
        except ImportError:
            pass

    sql_path = os.path.join(os.path.dirname(__file__), "database", "india_states.sql")
    if not os.path.exists(sql_path):
        print(f"SQL file not found: {sql_path}")
        sys.exit(1)

    print(f"Connecting to MySQL at {args.host}:{args.port} as '{args.user}'")

    try:
        conn = mysql.connector.connect(
            host=args.host,
            port=args.port,
            user=args.user,
            password=args.password,
        )
    except Error as e:
        print(f"Connection failed: {e}")
        print("\nTips:")
        print("• Make sure MySQL is running: brew services start mysql")
        print("• Try: python setup_db.py --password YOUR_PASSWORD")
        sys.exit(1)

    print("Connected!")
    print(f"Running SQL script: {sql_path}")

    try:
        run_sql_file(conn, sql_path)
    except Error as e:
        print(f"SQL error: {e}")
        conn.close()
        sys.exit(1)

    # Verify
    cursor = conn.cursor()
    cursor.execute("USE india_states_db")
    cursor.execute("SELECT COUNT(*) FROM states")
    count = cursor.fetchone()[0]
    cursor.close()
    conn.close()

    print("Database setup complete!")
    print(f"Database : india_states_db")
    print(f"Records  : {count}")
    print("\nNext steps:")
    print("1. Copy .env.example → .env and fill in your credentials")
    print("2. Run: python train.py")
    print("3. Run: python cli.py")


if __name__ == "__main__":
    main()
