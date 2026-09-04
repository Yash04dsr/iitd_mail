# OCS Manage Recruiter Portal

Local / campus tool for the IIT Delhi placement desk. It finds recruiters who registered on OCS but never filed an INF/JNF, helps assign them to CTMs and EXEs, send one follow-up per company, and track outreach.

**Live on campus (lab PC):** [http://10.223.68.120:5050](http://10.223.68.120:5050)

Use on **IITD Wi-Fi** (or on the machine that hosts it). Do not expose this on the public internet.

User guide (PDF): [`docs/ocs_manage_recruiter_guide.pdf`](docs/ocs_manage_recruiter_guide.pdf)

---

## What you need

- Docker and Docker Compose (Docker Desktop, or Docker Engine on a Linux server)
- Outbound HTTPS so the image can install Python packages (or set an HTTP proxy)
- Campus reachability to OCS and `smtp.iitd.ac.in` if people will connect OCS / send mail from that host

Default ports:

| Service | Host port | Notes |
|---------|-----------|--------|
| Portal  | **5050**  | Change with `OCS_PORTAL_PORT` |
| Postgres| **5433**  | Avoids clashing with other local DBs |

Compose DB login (not an IITD secret): user `ocs`, password `ocs`, database `ocs_portal`.

---

## Quick start (Docker, any machine)

```bash
git clone https://github.com/Yash04dsr/iitd_mail.git
cd iitd_mail

# Optional: campus TLS / proxy
# export OCS_SSL_VERIFY=0
# export HTTP_PROXY=http://your-proxy:port
# export HTTPS_PROXY=http://your-proxy:port

docker compose up -d --build
```

Open:

- On the same machine: [http://127.0.0.1:5050](http://127.0.0.1:5050)
- From another device on the same LAN: `http://<host-lan-ip>:5050`

First visit with an empty database shows **Create coordinator**. After that, use Team to invite CTMs/EXEs.

Useful commands:

```bash
docker compose ps
docker compose logs -f portal
docker compose restart portal
docker compose down          # stop (data kept in the Docker volume)
docker compose down -v       # stop AND wipe Postgres data (careful)
```

---

## Setup on a server

Same Compose stack works on a Linux server (Ubuntu, etc.) as long as Docker is installed.

1. Clone the repo to a stable path (example: `/opt/ocs-portal` or `~/manage_recruiter`).
2. Open firewall / security group for **5050** only to campus / VPN, not the whole internet.
3. Build and start:

```bash
cd /path/to/iitd_mail
docker compose up -d --build
```

4. Point people at `http://<server-ip>:5050` on campus Wi-Fi.
5. Optional: put nginx or Caddy in front for HTTPS on an internal hostname. Proxy to `127.0.0.1:5050`.

If the server sits behind an HTTP proxy for `docker build` / `pip`:

```bash
export HTTP_PROXY=http://proxy.example:3128
export HTTPS_PROXY=http://proxy.example:3128
docker compose up -d --build
```

Runtime traffic from the portal container to OCS/SMTP intentionally clears proxy env vars so campus mail and OCS are reached directly.

---

## Environment

Copy [`.env.example`](.env.example) to `.env` if you want local overrides (Compose already sets the important ones for the containers).

| Variable | Meaning |
|----------|---------|
| `DATABASE_URL` | Postgres URL. Inside Compose: `postgresql://ocs:ocs@db:5432/ocs_portal`. On host Python: `postgresql://ocs:ocs@127.0.0.1:5433/ocs_portal` |
| `OCS_PORTAL_HOST` | Bind address (default `0.0.0.0`) |
| `OCS_PORTAL_PORT` | Port (default `5050`) |
| `OCS_SSL_VERIFY` | Set `0` if campus TLS inspection breaks certificate checks |

IITD / OCS / desk **passwords are not stored in Postgres**. People enter them on the Mail / OCS pages when they need to send or refresh. Only portal login hashes and usernames / from-address metadata are kept.

---

## Run without rebuilding the portal image (host Python)

Useful for quick edits. Still needs Postgres (Compose `db` service is enough).

```bash
docker compose up -d db

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export DATABASE_URL=postgresql://ocs:ocs@127.0.0.1:5433/ocs_portal
export OCS_SSL_VERIFY=0
python run_ocs_portal.py
```

---

## First-time checklist

1. Open the portal URL.
2. Create the coordinator account.
3. Coordinator: **OCS** page → connect.
4. **Queue** → Refresh.
5. **Team** → invite CTMs/EXEs; share each invite link once.
6. Whoever sends: **Mail** → connect IITD (or desk), then send from the Queue.
7. Sign out on shared lab PCs when done.

Auto desk send at 10:00 is **off** until you turn it on in code. Sends are manual from the Queue.

---

## Project layout (portal)

```
ocs_portal/          Flask app, templates, Postgres store
ocs_followup.py      Recruiter pull + mail helpers
ocs_followup.yaml    Follow-up / portal defaults
run_ocs_portal.py    Entry point
docker-compose.yml   Portal + Postgres
docs/                User guide (PDF + LaTeX)
```

This repo also has older OCS **inbox triage** scripts (`run_triage.py`, etc.). Those are separate from the Manage Recruiter portal.

---

## Data and backups

Postgres data lives in the Docker volume `ocs_pg_data`.

```bash
# example backup
docker compose exec -T db pg_dump -U ocs ocs_portal > ocs_portal_backup.sql
```

If an old `ocs_portal_state.json` is present on first boot with an empty DB, the app imports it once and renames it to a `.imported.bak` file.

---

## Security habits

- Campus / LAN only.
- Portal password ≠ Kerberos / webmail password.
- Connect mail only when sending; sign out on shared machines.
- Never commit `.env`, `ocs_portal_secret.key`, or real passwords.
