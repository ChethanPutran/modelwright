"""Email over SMTP (``core/platform/mail.py``) against a small mail server in this process, and invites sent by it."""

from __future__ import annotations

import asyncio
import socketserver
import threading
from collections.abc import Iterator
from email import message_from_string
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from backend.core.platform import mail
from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.main import app


class MailServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Conversation)
        self.messages: list[str] = []
        self.refuse: dict[str, str] = {}  # command -> the server's answer
        self.signed_in = False
        self.hangs_up_after_a_refused_sign_in = False


class Conversation(socketserver.StreamRequestHandler):
    server: MailServer

    def say(self, line: str) -> None:
        self.wfile.write(f"{line}\r\n".encode())

    def handle(self) -> None:
        self.say("220 ready")
        refused = False
        while line := self.rfile.readline().decode().strip():
            command = line.split()[0].upper()
            if command in self.server.refuse:
                self.say(self.server.refuse[command])
            elif command == "EHLO":
                self.say("250-here")
                self.say("250 AUTH PLAIN LOGIN")
            elif command == "AUTH" and self.server.hangs_up_after_a_refused_sign_in:
                if refused:
                    return
                refused = True
                self.say("535 no")
            elif command == "AUTH":
                self.server.signed_in = True
                self.say("235 ok")
            elif command == "DATA":
                self.say("354 go on")
                lines = []
                while (part := self.rfile.readline().decode().rstrip("\r\n")) != ".":
                    lines.append(part)
                self.server.messages.append("\n".join(lines))
                self.say("250 ok")
            elif command == "QUIT":
                self.say("221 bye")
                return
            else:
                self.say("250 ok")


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[MailServer]:
    with MailServer() as running:
        threading.Thread(target=running.serve_forever, daemon=True).start()
        for key, value in {"SMTP_HOST": "127.0.0.1", "SMTP_PORT": running.server_address[1], "SMTP_SECURITY": "none",
                           "SMTP_USERNAME": "ml@lab.example", "SMTP_PASSWORD": SecretStr("hush-hush"),
                           "MAIL_FROM": "Modelwright <ml@lab.example>"}.items():  # fmt: skip
            monkeypatch.setattr(settings, key, value)
        yield running
        running.shutdown()


@pytest.fixture
def admin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    token = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(token))
    headers = {"Authorization": f"Bearer {token}", "Origin": "https://ml.lab.example"}
    yield lambda path, body=None: TestClient(app).post(f"/api/v1/auth/{path}", json=body, headers=headers)
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())


def test_an_invite_and_its_resend_are_emailed_with_the_link(server: MailServer, admin: Any) -> None:
    invite = admin("invites", {"email": "li@lab.example", "role": "viewer"}).json()
    again = admin(f"invites/{invite['id']}/resend").json()
    assert server.signed_in and len(server.messages) == 2
    for sent, answer in zip(server.messages, (invite, again), strict=True):
        assert answer["emailed"] is True and answer["email_error"] is None
        message = message_from_string(sent)
        assert message["To"] == "li@lab.example" and message["From"] == "Modelwright <ml@lab.example>"
        text = message.get_payload(decode=True).decode()  # type: ignore[union-attr]
        assert answer["accept_url"] in text and answer["accept_url"].startswith("https://ml.lab.example/invite#token=")
    assert invite["accept_url"] != again["accept_url"]


def test_a_failed_email_keeps_the_invite_and_says_why(server: MailServer, admin: Any) -> None:
    server.refuse["AUTH"] = "535 no"
    answer = admin("invites", {"email": "li@lab.example", "role": "viewer"})
    invite = answer.json()
    assert answer.status_code == 201 and invite["emailed"] is False and invite["accept_url"]
    assert "SMTP_USERNAME and SMTP_PASSWORD" in invite["email_error"]


def test_without_a_mail_server_nothing_is_sent(admin: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "SMTP_HOST", "")
    invite = admin("invites", {"email": "li@lab.example", "role": "viewer"}).json()
    assert invite["emailed"] is None and invite["email_error"] is None and invite["accept_url"]
    with pytest.raises(mail.MailError, match="not set up"):
        mail.send("li@lab.example", "Hello", "text")


@pytest.mark.parametrize(
    ("command", "answer", "reason"),
    [("RCPT", "550 no such person", "does not deliver to li@lab.example"), ("MAIL", "553 not yours", "check MAIL_FROM"),
     ("DATA", "554 spam", "did not take the message"), ("EHLO", "421 busy", "did not take the message")],
)  # fmt: skip
def test_refusals_are_explained_without_the_password(
    server: MailServer, command: str, answer: str, reason: str
) -> None:
    server.refuse[command] = answer
    if command == "EHLO":
        server.refuse["HELO"] = answer
    with pytest.raises(mail.MailError, match=reason) as caught:
        mail.send("li@lab.example", "Hello", "text")
    assert "hush" not in str(caught.value) and not server.messages


def test_a_server_that_hangs_up_on_a_refused_sign_in_points_to_the_password(server: MailServer) -> None:
    server.hangs_up_after_a_refused_sign_in = True  # smtplib tries the next sign-in method and finds the line closed
    with pytest.raises(mail.MailError, match="SMTP_USERNAME and SMTP_PASSWORD") as caught:
        mail.send("li@lab.example", "Hello", "text")
    assert "SMTP_HOST" not in str(caught.value) and "hush" not in str(caught.value) and not server.messages


def test_encryption_that_the_server_lacks_is_not_skipped(server: MailServer, monkeypatch: pytest.MonkeyPatch) -> None:
    for security in ("starttls", "tls"):
        monkeypatch.setattr(settings, "SMTP_SECURITY", security)
        with pytest.raises(mail.MailError, match="SMTP_SECURITY"):
            mail.send("li@lab.example", "Hello", "text")
    assert not server.signed_in and not server.messages


def test_no_extra_headers_and_no_sender_are_refused(server: MailServer, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(mail.MailError, match="not valid in an email"):
        mail.send("li@lab.example\nBcc: all@lab.example", "Hello", "text")
    monkeypatch.setattr(settings, "MAIL_FROM", "")
    monkeypatch.setattr(settings, "SMTP_USERNAME", "relay")
    with pytest.raises(mail.MailError, match="Set MAIL_FROM"):
        mail.send("li@lab.example", "Hello", "text")
    assert not server.messages
