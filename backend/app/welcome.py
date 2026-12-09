"""The app's emails, from the project's Gmail inbox over SMTP:

- **You're approved** (``routers/admin.py``), sent once, when the team approves an email. A Gmail address is told to sign
  in with Google; any other address gets a link to set its password (``passwords.py``, 24 hours, once).
- **Reset your password** (``routers/passwords.py``): a link that works once, for an hour.

Every link goes to the address the person used (``site_of``): precursor.site, or the run.app address on networks that
block it. Only those hosts: a link never goes to a host a request named (a reset link sent to another site would hand
it the account).

``PI_API_MAIL_USER`` and ``PI_API_MAIL_PASSWORD`` (``settings.py``) are the inbox's address and app password;
without both nothing is sent. The send runs inside the approve request, because Cloud Run gives the service CPU only
while a request runs (``cpu_idle``, infra/terraform/envs/prod/main.tf). A send that fails is logged and the approval stands; the page's **Email them** link
and the sign-in page's **Forgot password?** are the fallbacks. Logs name the request, never the email (like the rest of the access-request logs).
"""

from __future__ import annotations

import logging
import smtplib
import ssl
from collections.abc import Callable
from email.message import EmailMessage

from fastapi import FastAPI, Request

TIMEOUT = 15  # seconds; the approver waits on it
SITE = "https://precursor.site"
# the hosts Cloud Run serves the app on (infra/terraform/envs/prod/main.tf; docs/DEPLOYMENT.md)
SITES = frozenset(
    {"precursor.site", "www.precursor.site", "precursor-api-852874974077.us-central1.run.app"}
)
GMAIL = ("@gmail.com", "@googlemail.com")

log = logging.getLogger(__name__)

APPROVED = "Your request for access to Precursor Intelligence is approved."
GOOGLE = APPROVED + " Sign in at {site} with this Google account ({to})."
SET = (
    APPROVED
    + """ Choose your password here:

{link}

The link works once, for 24 hours. If it runs out, open {site}, choose "Forgot password?" and enter {to}."""
)
GUIDE = """Precursor Intelligence estimates, for every U.S. nursing home, the probability of a serious CMS health inspection
citation (scope and severity G to L) in the next 12 months. Scores refresh monthly from public CMS data.

Where to start
- Portfolio overview, the first page: this month's scores across the whole book, with a short brief.
- Facilities: search by name, city or CCN, narrow by state or chain, or paste a book of CCNs. Open a facility to see
  its score, what moves it up or down, and its citations and penalties from the last 36 months.
- Your watchlist: star a facility anywhere in the app to follow it.
- Regulations: ask what the CMS nursing-home requirements say; the answer quotes CMS's own wording.
- Model health: how well the model ranks and calibrates, and this month's data and its flags.
- AI agents: the four agents, what each one does, and where you meet it in the app.
- Methodology: what the score is built from and what it means.

What to look for
- The month at the top of every page: the scores are for that month's CMS data.
- On a facility, "What moves the score" gives the reasons behind the number. Read them, not just the score.
- The score predicts a regulatory event, not an insurance claim, and a low score doesn't mean care is good. It
  doesn't replace your judgement.

Questions? Reply to this email.

The Precursor Intelligence team
"""


RESET = """Hi,

Someone asked to reset the password for {to} on Precursor Intelligence. Choose a new one here:

{link}

The link works once, for 1 hour. After that, ask for a new one: open {site} and choose "Forgot password?".

If you didn't ask, ignore this email: your password hasn't changed.

The Precursor Intelligence team
"""


def is_gmail(email: str) -> bool:
    return email.lower().endswith(GMAIL)


def site_of(request: Request) -> str:
    """The address the request came to, if it is one of ``SITES``, else ``SITE``."""
    host = request.headers.get("host", "").lower()
    return f"https://{host}" if host in SITES else SITE


def password_link(site: str, token: str) -> str:
    # after #, so the token never reaches a server log or another site's Referer
    return f"{site}/#set={token}"


def _message(to: str, sender: str, subject: str, body: str) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = f"Precursor Intelligence <{sender}>"
    msg["To"] = to
    msg.set_content(body)
    return msg


def welcome_message(
    to: str, sender: str, site: str = SITE, link: str | None = None
) -> EmailMessage:
    """With a ``link``, the set-your-password welcome; without, the sign-in-with-Google one."""
    intro = GOOGLE if link is None else SET
    body = "Hi,\n\n" + intro.format(site=site, to=to, link=link) + "\n\n" + GUIDE
    return _message(to, sender, "You now have access to Precursor Intelligence", body)


def reset_message(to: str, sender: str, site: str, link: str) -> EmailMessage:
    body = RESET.format(site=site, to=to, link=link)
    return _message(to, sender, "Reset your Precursor Intelligence password", body)


def send(app: FastAPI, build: Callable[[str], EmailMessage], what: str, ref: str) -> bool | None:
    """Send ``build(sender)``: whether it went, or None with no mail settings. ``what`` and ``ref`` name it in the
    logs (never the email)."""
    account: tuple[str, str] | None = app.state.mail_account
    if account is None:
        log.info("%s email off (no PI_API_MAIL_USER and PI_API_MAIL_PASSWORD): %s", what, ref)
        return None
    login, password = account
    # From the app's own domain where it has one (Resend), so the sender and the links agree: a Gmail sender linking to
    # precursor.site is what Microsoft 365 quarantined. Replies go to the team's inbox, since nobody reads no-reply@.
    sender = app.state.mail_from or login
    host, port = app.state.mail_server
    message = build(sender)
    if app.state.mail_reply_to:
        message["Reply-To"] = app.state.mail_reply_to
    try:
        with app.state.smtp(host, port, timeout=TIMEOUT) as smtp:
            smtp.starttls(context=ssl.create_default_context())
            smtp.login(login, password)
            smtp.send_message(message)
    except (smtplib.SMTPException, OSError) as e:
        log.warning("the %s email for %s wasn't sent: %s", what, ref, type(e).__name__)
        return False
    log.info("%s email sent for %s", what, ref)
    return True


def send_welcome(
    app: FastAPI, to: str, request_id: str, site: str = SITE, link: str | None = None
) -> bool | None:
    """Email ``to`` that they're approved: whether it was sent, or None with no mail settings."""
    return send(
        app,
        lambda sender: welcome_message(to, sender, site, link),
        "welcome",
        f"request {request_id}",
    )
