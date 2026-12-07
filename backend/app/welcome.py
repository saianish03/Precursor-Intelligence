"""The "you're approved" email (``routers/admin.py``): sent once, when the team approves an email, from the project's
Gmail inbox over SMTP, with how to use the app.

``PI_API_MAIL_USER`` and ``PI_API_MAIL_PASSWORD`` (``settings.py``) are the inbox's address and app password;
without both nothing is sent. The send runs inside the approve request, because Cloud Run gives the service CPU only
while a request runs (``cpu_idle``, infra/terraform/envs/prod/main.tf). A send that fails is logged and the approval stands; the page's **Email them** link
is the fallback. Logs name the request, never the email (like the rest of the access-request logs).
"""

from __future__ import annotations

import logging
import smtplib
import ssl
from email.message import EmailMessage

from fastapi import FastAPI

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587
TIMEOUT = 15  # seconds; the approver waits on it
SITE = "https://precursor.site"

log = logging.getLogger(__name__)

BODY = """Hi,

Your request for access to Precursor Intelligence is approved. Sign in at {site} with this Google account ({to}).

Precursor Intelligence estimates, for every U.S. nursing home, the probability of a serious CMS health inspection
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


def welcome_message(to: str, sender: str, site: str = SITE) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = "You now have access to Precursor Intelligence"
    msg["From"] = f"Precursor Intelligence <{sender}>"
    msg["To"] = to
    msg.set_content(BODY.format(site=site, to=to))
    return msg


def send_welcome(app: FastAPI, to: str, request_id: str) -> bool | None:
    """Email ``to`` that they're approved: whether it was sent, or None with no mail settings."""
    account: tuple[str, str] | None = app.state.mail_account
    if account is None:
        log.info(
            "welcome email off (no PI_API_MAIL_USER and PI_API_MAIL_PASSWORD): request %s",
            request_id,
        )
        return None
    sender, password = account
    try:
        with app.state.smtp(SMTP_HOST, SMTP_PORT, timeout=TIMEOUT) as smtp:
            smtp.starttls(context=ssl.create_default_context())
            smtp.login(sender, password)
            smtp.send_message(welcome_message(to, sender))
    except (smtplib.SMTPException, OSError) as e:
        log.warning(
            "the welcome email for request %s wasn't sent: %s", request_id, type(e).__name__
        )
        return False
    log.info("welcome email sent for request %s", request_id)
    return True
