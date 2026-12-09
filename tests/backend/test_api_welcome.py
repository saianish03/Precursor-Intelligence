"""The "you're approved" email (backend/app/welcome.py): the first approval of an email sends one, from the project
inbox over Gmail's SMTP, with the sign-in link and how to use the app; a second approval, a team email or no mail login
sends none; a failed send leaves the approval in place; the logs never hold the email or the password."""

from __future__ import annotations

import logging
import re
import smtplib
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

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


def test_the_first_approval_of_a_gmail_address_says_sign_in_with_google(api):
    rid = api.ask("Sam@Gmail.com")
    r = api.approve(rid)
    assert r.status_code == 200 and r.json()["welcome_sent"] is True
    (smtp,) = FakeSMTP.sent
    assert (smtp.host, smtp.port, smtp.tls, smtp.login_as) == ("smtp.gmail.com", 587, True, INBOX)
    (msg,) = smtp.messages
    assert msg["To"] == "sam@gmail.com"
    assert msg["From"] == "Precursor Intelligence <inbox@example.com>"
    assert msg["Subject"] == "You now have access to Precursor Intelligence"
    body = msg.get_content()
    assert "Sign in at https://precursor.site with this Google account (sam@gmail.com)." in body
    assert "#set=" not in body
    for page in (
        "Portfolio overview",
        "Facilities",
        "watchlist",
        "Regulations",
        "Model health",
        "Methodology",
    ):
        assert page in body


def test_any_other_address_gets_a_link_to_set_its_password_on_the_site_it_asked_from(api):
    api.app.state.password_signin = True
    campus = TestClient(api.app, base_url="https://precursor-api-852874974077.us-central1.run.app")
    r = campus.post("/api/v1/access-requests", json={"email": "Sam@Insurer.com", "company": "Acme"})
    assert r.status_code == 202
    rid = sorted(n for n in api.blobs.objects if n.startswith("access_requests/"))[-1]
    rid = rid.removeprefix("access_requests/").removesuffix(".json")
    assert api.approve(rid).json()["welcome_sent"] is True
    (msg,) = FakeSMTP.sent[0].messages
    body = msg.get_content()
    assert "Sign in with this Google account" not in body and "Portfolio overview" in body
    (link,) = re.findall(r"https://\S+#set=\S+", body)
    assert link.startswith("https://precursor-api-852874974077.us-central1.run.app/#set=")
    assert "works once, for 24 hours" in body
    assert "sam@insurer.com" not in link  # the token names the account by a hash


def test_a_second_approval_or_a_team_email_sends_nothing(api):
    first = api.ask("sam@insurer.com")
    assert api.approve(first).json()["welcome_sent"] is True
    assert api.approve(first).json()["welcome_sent"] is None  # Approve clicked twice
    assert (
        api.approve(api.ask("SAM@insurer.com")).json()["welcome_sent"] is None
    )  # their second request
    assert (
        api.approve(api.ask(TEAM["bo"])).json()["welcome_sent"] is None
    )  # already on the allowlist
    assert [m["To"] for s in FakeSMTP.sent for m in s.messages] == ["sam@insurer.com"]


def test_two_instances_approving_at_once_send_one_email(tmp_path):
    # both pages still show the request as not approved, and each instance's copy of the list is stale
    one = Api(tmp_path)
    two = Api(tmp_path, blobs=one.blobs)
    for a in (one, two):
        a.app.state.mail_account, a.app.state.smtp = INBOX, FakeSMTP
    FakeSMTP.sent, FakeSMTP.fail = [], None
    rid = one.ask("sam@insurer.com")
    assert (
        one.requests().status_code == two.requests().status_code == 200
    )  # both cache "not approved"
    sent = [one.approve(rid).json()["welcome_sent"], two.approve(rid).json()["welcome_sent"]]
    assert sent == [True, None]
    assert len(FakeSMTP.sent) == 1


def test_a_failed_send_still_approves(api, caplog):
    FakeSMTP.fail = smtplib.SMTPAuthenticationError
    rid = api.ask("sam@insurer.com")
    with caplog.at_level(logging.INFO):
        r = api.approve(rid)
    assert (
        r.status_code == 200 and r.json()["approved"] is True and r.json()["welcome_sent"] is False
    )
    assert api.watchlist("sam").status_code == 200  # they can sign in
    assert FakeSMTP.sent == []
    assert (
        f"the welcome email for request {rid} wasn't sent: SMTPAuthenticationError" in caplog.text
    )
    assert "sam@insurer.com" not in caplog.text and INBOX[1] not in caplog.text


def test_no_mail_login_sends_nothing(api, caplog):
    api.app.state.mail_account = None
    with caplog.at_level(logging.INFO):
        r = api.approve(api.ask("sam@insurer.com"))
    assert r.status_code == 200 and r.json()["welcome_sent"] is None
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


def test_from_the_apps_own_domain_through_resend_with_replies_to_the_team(api):
    # infra/terraform/envs/prod/main.tf with api_mail_provider = "resend": the sender matches the links' domain
    settings = ApiSettings(
        oauth_client_id="c",
        email_allowlist="a@b.c",
        mail_user="resend",
        mail_password="re_key",
        mail_host="smtp.resend.com",
        mail_from="no-reply@precursor.site",
        mail_reply_to="team@example.com",
    )
    assert settings.mail_account == (
        "resend",
        "re_key",
    )  # a login with no @ is fine when From has one
    api.app.state.mail_account = settings.mail_account
    api.app.state.mail_server = (settings.mail_host, settings.mail_port)
    api.app.state.mail_from = settings.mail_from
    api.app.state.mail_reply_to = settings.mail_reply_to
    assert api.approve(api.ask("sam@gmail.com")).json()["welcome_sent"] is True
    (smtp,) = FakeSMTP.sent
    assert (smtp.host, smtp.port, smtp.tls, smtp.login_as) == (
        "smtp.resend.com",
        587,
        True,
        ("resend", "re_key"),
    )
    (msg,) = smtp.messages
    assert msg["From"] == "Precursor Intelligence <no-reply@precursor.site>"
    assert msg["Reply-To"] == "team@example.com"
    assert "https://precursor.site" in msg.get_content()


def test_no_from_address_means_no_mail():
    # Resend's login has no @: without PI_API_MAIL_FROM there'd be no valid sender
    settings = ApiSettings(
        oauth_client_id="c", email_allowlist="a@b.c", mail_user="resend", mail_password="k"
    )
    assert settings.mail_account is None
