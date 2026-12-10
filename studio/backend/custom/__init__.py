# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: Paul's studio-custom additions. Nothing in upstream Studio imports this package
# except the lines marked "# CUSTOM" (see README.md for the list).


def mount_all(app) -> None:
    """Called from the single "# CUSTOM" line in main.py. A broken custom feature must never stop
    Studio from starting, so failures are logged and skipped."""
    import logging

    log = logging.getLogger("studio_custom")
    try:
        from custom.routes import mount

        mount(app)
        log.info("studio-custom: routes mounted at /api/custom")
    except Exception:  # noqa: BLE001
        log.exception("studio-custom: could not mount custom routes; Studio continues without them")
