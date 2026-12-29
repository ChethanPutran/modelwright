"""Plain-text email over SMTP, for the platform's own messages (team invites).

It is off until ``SMTP_HOST`` is set. Sending blocks (up to ``TIMEOUT_SECONDS`` per network step), so callers on the
event loop run it in a thread. The password never appears in an error or a log.
"""

from __future__ import annotations

import logging
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formatdate, make_msgid, parseaddr

from backend.core.platform.config import Settings, settings

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 10
SIGN_IN_HINT = "check SMTP_USERNAME and SMTP_PASSWORD; Gmail needs an app password"


class MailError(RuntimeError):
    """The message was not sent; the text says why and which setting to check."""


def is_configured(cfg: Settings = settings) -> bool:
    return bool(cfg.SMTP_HOST)


def send(to: str, subject: str, text: str, cfg: Settings = settings) -> None:
    """Send one message; raises ``MailError`` when the mail server does not take it."""
    if not is_configured(cfg):
        raise MailError("Email is not set up (SMTP_HOST)")
    sender = cfg.MAIL_FROM or cfg.SMTP_USERNAME
    address = parseaddr(sender)[1]
    if "@" not in address:
        raise MailError("Set MAIL_FROM to the address emails are sent from")
    message = EmailMessage()
    try:  # a line break in a header is refused here
        message["From"], message["To"], message["Subject"] = sender, to, subject
    except ValueError as exc:
        raise MailError("The sender, the recipient or the subject is not valid in an email") from exc
    message["Date"], message["Message-ID"] = formatdate(), make_msgid(domain=address.rpartition("@")[2])
    message.set_content(text)
    try:
        with _connect(cfg) as server:
            if cfg.SMTP_USERNAME:
                _sign_in(server, cfg)
            server.send_message(message)
    except smtplib.SMTPAuthenticationError as exc:
        raise MailError(f"The mail server refused the sign-in ({SIGN_IN_HINT})") from exc
    except smtplib.SMTPRecipientsRefused as exc:
        raise MailError(f"The mail server does not deliver to {to}") from exc
    except smtplib.SMTPSenderRefused as exc:
        raise MailError(f"The mail server does not send from {address} (check MAIL_FROM)") from exc
    except smtplib.SMTPNotSupportedError as exc:
        raise MailError("The mail server lacks encryption or sign-in on this port (check SMTP_SECURITY)") from exc
    except ssl.SSLError as exc:
        raise MailError("No secure connection to the mail server (check SMTP_SECURITY and SMTP_PORT)") from exc
    except (smtplib.SMTPException, OSError) as exc:
        logger.warning("Email over %s:%s failed: %s", cfg.SMTP_HOST, cfg.SMTP_PORT, type(exc).__name__)
        raise MailError(
            f"The mail server {cfg.SMTP_HOST}:{cfg.SMTP_PORT} did not take the message (check SMTP_HOST and SMTP_PORT)"
        ) from exc


def _sign_in(server: smtplib.SMTP, cfg: Settings) -> None:
    server.ehlo_or_helo_if_needed()  # a line lost before the sign-in is not about the password
    try:
        server.login(cfg.SMTP_USERNAME, cfg.SMTP_PASSWORD.get_secret_value())
    except smtplib.SMTPServerDisconnected as exc:
        # After a refusal smtplib tries the next sign-in method; Gmail may have hung up by then (ISS-0692).
        logger.warning("%s:%s closed the connection during the sign-in", cfg.SMTP_HOST, cfg.SMTP_PORT)
        raise MailError(f"The mail server closed the connection during the sign-in ({SIGN_IN_HINT})") from exc


def _connect(cfg: Settings) -> smtplib.SMTP:
    if cfg.SMTP_SECURITY == "tls":
        return smtplib.SMTP_SSL(
            cfg.SMTP_HOST, cfg.SMTP_PORT, timeout=TIMEOUT_SECONDS, context=ssl.create_default_context()
        )
    server = smtplib.SMTP(cfg.SMTP_HOST, cfg.SMTP_PORT, timeout=TIMEOUT_SECONDS)
    if cfg.SMTP_SECURITY == "starttls":
        try:
            server.starttls(context=ssl.create_default_context())
        except BaseException:
            server.close()
            raise
    return server
