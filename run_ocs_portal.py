#!/usr/bin/env python3
"""Start the local-network OCS follow-up portal for coordinator + CTMs."""

from __future__ import annotations

import os

from ocs_followup import load_followup_config
from ocs_portal import store
from ocs_portal.app import app, lan_urls


def main() -> None:
    os.environ.setdefault("OCS_SSL_VERIFY", "0")
    os.environ.setdefault("DATABASE_URL", "postgresql://ocs:ocs@127.0.0.1:5433/ocs_portal")
    store.migrate()
    store.scrub_persisted_secrets()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        os.environ.pop(key, None)
    cfg = load_followup_config().get("portal", {})
    host = os.environ.get("OCS_PORTAL_HOST", cfg.get("host", "0.0.0.0"))
    port = int(os.environ.get("OCS_PORTAL_PORT", cfg.get("port", 5050)))
    urls = lan_urls(port)
    print("OCS Manage Recruiter Portal")
    print("Open on this machine or on a phone on IITD Wi-Fi:")
    for url in urls:
        print(f"  {url}")
    print("Campus Wi-Fi only. Auto desk send at 10:00 is off.")
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
