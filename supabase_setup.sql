-- Run this ONCE in Supabase: Project > SQL Editor > New query > paste > Run.
-- It creates the single table the scanner uses for the watchlist, the trade journal and your saved exit settings.

create table if not exists public.tracker_items (
  id         text primary key,
  owner      text not null,
  kind       text not null check (kind in ('watch', 'trade', 'setting')),
  data       jsonb not null,
  updated_at timestamptz not null default now()
);

create index if not exists tracker_items_owner_kind on public.tracker_items (owner, kind);

-- Row Level Security ON and deliberately NO policies: the public (anon) key can neither read nor write this table.
-- Only the service_role key, which lives in Streamlit's secrets and never in the browser or in GitHub, can.
alter table public.tracker_items enable row level security;

-- Then, in Streamlit Community Cloud: your app > Settings > Secrets, add (keep the quotes):
--   SUPABASE_URL = "https://YOUR-PROJECT.supabase.co"
--   SUPABASE_KEY = "your service_role key"      -- Project settings > API Keys. NEVER commit it to GitHub.
--   TRACKER_OWNER = "me"                         -- optional: a name for whose data this is
-- Locally, put the same lines in .streamlit/secrets.toml (and keep that file out of GitHub).
-- Without these secrets the app saves to a file on the server instead, which Streamlit Cloud erases on restart.