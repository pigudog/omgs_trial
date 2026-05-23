#!/usr/bin/env python3
from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import psycopg2


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PostgresConfig:
    dbname: str
    user: str
    password: str
    host: str
    port: int

    def connect_kwargs(self) -> dict[str, object]:
        return {
            "dbname": self.dbname,
            "user": self.user,
            "password": self.password,
            "host": self.host,
            "port": self.port,
        }

    def redacted(self) -> dict[str, object]:
        return {
            "dbname": self.dbname,
            "user": self.user,
            "host": self.host,
            "port": self.port,
        }


def load_postgres_config() -> PostgresConfig:
    return PostgresConfig(
        dbname=os.getenv("TRIAL_DB_NAME", "omgs_trial"),
        user=os.getenv("TRIAL_DB_USER", "postgres"),
        password=os.getenv("TRIAL_DB_PASSWORD", ""),
        host=os.getenv("TRIAL_DB_HOST", "127.0.0.1"),
        port=int(os.getenv("TRIAL_DB_PORT", "5432")),
    )


def load_admin_postgres_config() -> PostgresConfig:
    cfg = load_postgres_config()
    admin_db = os.getenv("TRIAL_DB_ADMIN_DB", "postgres")
    return PostgresConfig(
        dbname=admin_db,
        user=cfg.user,
        password=cfg.password,
        host=cfg.host,
        port=cfg.port,
    )


def ensure_database_exists(cfg: PostgresConfig) -> None:
    admin_cfg = load_admin_postgres_config()
    conn = psycopg2.connect(**admin_cfg.connect_kwargs())
    try:
        conn.autocommit = True
        cur = conn.cursor()
        cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (cfg.dbname,))
        exists = cur.fetchone() is not None
        if not exists:
            cur.execute(f'CREATE DATABASE "{cfg.dbname}"')
    finally:
        conn.close()


@contextmanager
def connect_postgres(cfg: PostgresConfig | None = None) -> Iterator[psycopg2.extensions.connection]:
    cfg = cfg or load_postgres_config()
    conn = psycopg2.connect(**cfg.connect_kwargs())
    try:
        yield conn
    finally:
        conn.close()
