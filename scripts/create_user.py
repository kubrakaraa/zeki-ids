"""Komut satırından kullanıcı oluşturur.

    python -m scripts.create_user admin GucluSifre123 --role admin
    python -m scripts.create_user gozlemci Sifre123 --role observer
"""
from __future__ import annotations

import argparse

from ids.config import load_config, resolve
from ids.db import Database


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("username")
    ap.add_argument("password")
    ap.add_argument("--role", choices=["admin", "observer"], default="observer")
    a = ap.parse_args()
    db = Database(resolve(load_config()["app"]["db_path"]))
    db.create_user(a.username, a.password, a.role)
    print(f"Kullanıcı oluşturuldu: {a.username} ({a.role})")


if __name__ == "__main__":
    main()
