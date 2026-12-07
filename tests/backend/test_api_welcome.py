"""The "you're approved" email (backend/app/welcome.py): the first approval of an email sends one, from the project
inbox over Gmail's SMTP, with the sign-in link and how to use the app; a second approval, a team email or no mail login
sends none; a failed send leaves the approval in place; the logs never hold the email or the password."""

from __future__ import annotations

import logging
import smtplib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from backend.app.settings import ApiSettings
from test_api_admin import TEAM, Api  # noqa: E402

INBOX = ("inbox@example.com", "abcdefghijklmnop")


class FakeSMTP:
    sent: list[FakeSMTP] = []
    fail: type[Exception] | None = None

    def __init__(self, host: str, port: int, timeout: float) -> None:
        self.host, self.port, self.timeout = host, port, timeout
        self.tls = False
        self.login_as: tuple[str, str] | None = None
        self.messages: list = []

    def __enter__(self) -> FakeSMTP:
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def starttls(self, context: object) -> None:
        self.tls = True

    def login(self, user: str, password: str) -> None:
        if FakeSMTP.fail:
            raise FakeSMTP.fail(535, b"Username and Password not accepted")
        self.login_as = (user, password)

    def send_message(self, msg: object) -> None:
        self.messages.append(msg)
        FakeSMTP.sent.append(self)


@pytest.fixture
def api(tmp_path) -> Api:
    FakeSMTP.sent, FakeSMTP.fail = [], None
    a = Api(tmp_path)
    a.app.state.mail_account = INBOX
    a.app.state.smtp = FakeSMTP
    return a


def test_the_first_approval_emails_them_how_to_start(api):
    rid = api.ask("Sam@Insurer.com")
    assert api.approve(rid).status_code == 200
    (smtp,) = FakeSMTP.sent
    assert (smtp.host, smtp.port, smtp.tls, smtp.login_as) == ("smtp.gmail.com", 587, True, INBOX)
    (msg,) = smtp.messages
    assert msg["To"] == "sam@insurer.com"
    assert msg["From"] == "Precursor Intelligence <inbox@example.com>"
    assert msg["Subject"] == "You now have access to Precursor Intelligence"
    body = msg.get_content()
    assert "Sign in at https://precursor.site with this Google account (sam@insurer.com)." in body
    for page in (
        "Portfolio overview",
        "Facilities",
        "watchlist",
        "Regulations",
        "Model health",
        "Methodology",
    ):
        assert page in body


def test_a_second_approval_or_a_team_email_sends_nothing(api):
    api.approve(api.ask("sam@insurer.com"))
    api.approve(api.ask("SAM@insurer.com"))  # a second request from the same person
    api.approve(api.ask(TEAM["bo"]))  # already on the allowlist
    assert [m["To"] for s in FakeSMTP.sent for m in s.messages] == ["sam@insurer.com"]


def test_a_failed_send_still_approves(api, caplog):
    FakeSMTP.fail = smtplib.SMTPAuthenticationError
    rid = api.ask("sam@insurer.com")
    with caplog.at_level(logging.INFO):
        r = api.approve(rid)
    assert r.status_code == 200 and r.json()["approved"] is True
    assert api.watchlist("sam").status_code == 200  # they can sign in
    assert FakeSMTP.sent == []
    assert (
        f"the welcome email for request {rid} wasn't sent: SMTPAuthenticationError" in caplog.text
    )
    assert "sam@insurer.com" not in caplog.text and INBOX[1] not in caplog.text


def test_no_mail_login_sends_nothing(api, caplog):
    api.app.state.mail_account = None
    with caplog.at_level(logging.INFO):
        assert api.approve(api.ask("sam@insurer.com")).status_code == 200
    assert FakeSMTP.sent == []
    assert "welcome email off" in caplog.text


def test_the_mail_settings():
    def account(user: str | None, password: str | None):
        settings = ApiSettings(
            oauth_client_id="c", email_allowlist="a@b.c", mail_user=user, mail_password=password
        )
        return settings.mail_account

    assert account(None, None) is None
    assert account(" inbox@example.com\n", "abcd efgh ijkl mnop") == INBOX
    for user, password in (
        ("inbox@example.com", None),
        (None, "pw"),
        ("no-at-sign", "pw"),
        ("a@b.c", " "),
    ):
        assert account(user, password) is None
    settings = ApiSettings(
        oauth_client_id="c", email_allowlist="a@b.c", mail_user="x@y.z", mail_password="secretpw"
    )
    assert "secretpw" not in repr(settings)
