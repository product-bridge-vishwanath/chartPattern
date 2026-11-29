"""Where the watchlist, the journal and the user's saved settings live. No Streamlit in this file: app code passes the connection details in.

Streamlit Community Cloud keeps nothing on its disk between restarts, so the real home for this data is Supabase (free Postgres). It is reached
through its plain REST interface with `requests`, so no extra package is needed. When no Supabase details are given, a JSON file in data/ is used
instead: fine on your own computer, but on Streamlit Cloud it is erased whenever the app restarts, and the app says so.

One table holds everything (see supabase_setup.sql): id, owner, kind (watch / trade / setting), data (json). Every query is limited to one owner,
so the same table can hold several people's data later without mixing it.
"""
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests

TABLE = "tracker_items"
KINDS = ("watch", "trade", "setting")
_LOCK = threading.Lock()


class StoreError(Exception):
    """An expected failure (bad key, table missing, no connection). The text is written to be shown to the user as it is."""


def new_id():
    return uuid.uuid4().hex


def _plain(o):
    """json.dumps fallback: dates, numpy numbers and sets become plain JSON values."""
    if hasattr(o, "isoformat"):
        return str(o.date()) if getattr(o, "hour", None) == 0 and getattr(o, "minute", 0) == 0 and getattr(o, "second", 0) == 0 else o.isoformat()
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(f"cannot store {type(o).__name__}")


def clean(item):
    """A copy of item that is certain to be plain JSON (so a Timestamp or numpy number can never break a save)."""
    return json.loads(json.dumps(item, default=_plain), parse_constant=lambda _: None)  # NaN / Infinity become null (Postgres rejects them)


class LocalStore:
    persistent = False
    name = "a file on this server (data/tracker.json)"

    def __init__(self, path="data/tracker.json", owner="me"):
        self.path, self.owner = Path(path), owner

    def _read(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            raise StoreError(f"{self.path} could not be read. Fix or delete the file.") from None

    def _write(self, d):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d), encoding="utf-8")
        os.replace(tmp, self.path)  # a crash half way through a save can never leave a broken file

    def list(self, kind):
        with _LOCK:
            return list(self._read().get(self.owner, {}).get(kind, {}).values())

    def put(self, kind, item):
        item = clean(item)
        with _LOCK:
            d = self._read()
            d.setdefault(self.owner, {}).setdefault(kind, {})[item["id"]] = item
            self._write(d)
        return item

    def delete(self, kind, item_id):
        with _LOCK:
            d = self._read()
            d.get(self.owner, {}).get(kind, {}).pop(item_id, None)
            self._write(d)

    def get_setting(self, key, default=None):
        for it in self.list("setting"):
            if it["id"] == key:
                return it["value"]
        return default

    def set_setting(self, key, value):
        self.put("setting", dict(id=key, value=value))


class SupabaseStore:
    persistent = True
    name = "Supabase"

    def __init__(self, url, key, owner="me", timeout=15):
        self.base, self.owner, self.key, self.timeout = url.rstrip("/") + "/rest/v1/" + TABLE, owner, key, timeout
        self.headers = {"apikey": key, "Content-Type": "application/json"}
        if not key.startswith("sb_"):  # the new sb_secret_ / sb_publishable_ keys go in apikey only; the old JWT-style keys also need a Bearer header
            self.headers["Authorization"] = "Bearer " + key

    def _call(self, method, params=None, body=None, prefer=None):
        headers = dict(self.headers)
        if prefer:
            headers["Prefer"] = prefer
        try:
            r = requests.request(method, self.base, params=params, headers=headers, timeout=self.timeout,
                                 data=None if body is None else json.dumps(body))
        except requests.RequestException as ex:
            raise StoreError(f"Could not reach Supabase ({type(ex).__name__}). Check SUPABASE_URL and the internet connection.") from None
        text = r.text[:300].replace(self.key, "***")  # the key is never put in a message
        if r.status_code in (401, 403):
            raise StoreError("Supabase did not accept the key. Use the project's secret key (sb_secret_..., or the legacy service_role key) as SUPABASE_KEY.")
        if r.status_code == 404 or "PGRST205" in text or "42P01" in text:
            raise StoreError(f"Supabase has no table '{TABLE}' yet. Run supabase_setup.sql once in the Supabase SQL editor.")
        if r.status_code >= 400:
            raise StoreError(f"Supabase returned an error ({r.status_code}): {text[:200]}")
        return r

    def list(self, kind):
        r = self._call("GET", params={"select": "data", "owner": f"eq.{self.owner}", "kind": f"eq.{kind}", "order": "updated_at.asc"})
        try:
            return [row["data"] for row in r.json()]
        except (ValueError, KeyError, TypeError):
            raise StoreError("Supabase answered, but not in the expected format.") from None

    def _row_id(self, kind, item_id):
        return f"{self.owner}:setting:{item_id}" if kind == "setting" else item_id

    def put(self, kind, item):
        item = clean(item)
        row = dict(id=self._row_id(kind, item["id"]), owner=self.owner, kind=kind, data=item, updated_at=datetime.now(timezone.utc).isoformat())
        self._call("POST", params={"on_conflict": "id"}, body=row, prefer="resolution=merge-duplicates,return=minimal")
        return item

    def delete(self, kind, item_id):
        self._call("DELETE", params={"id": f"eq.{self._row_id(kind, item_id)}", "owner": f"eq.{self.owner}"}, prefer="return=minimal")

    def get_setting(self, key, default=None):
        for it in self.list("setting"):
            if it["id"] == key:
                return it["value"]
        return default

    def set_setting(self, key, value):
        self.put("setting", dict(id=key, value=value))


def make_store(url=None, key=None, owner="me", local_path="data/tracker.json"):
    """Supabase when both the URL and the key are given, otherwise the local file."""
    owner = (owner or "me").strip() or "me"
    if url and key:
        return SupabaseStore(str(url).strip(), str(key).strip(), owner)
    return LocalStore(local_path, owner)