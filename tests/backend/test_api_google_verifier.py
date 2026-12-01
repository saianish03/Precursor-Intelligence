"""``GoogleVerifier`` with the real ``google.oauth2.id_token`` check, on tokens signed with a key made here and
certificates served by a fake transport: no network."""

from __future__ import annotations

import datetime as dt
import json
import time
from typing import Any

import pytest
from backend.app.auth import CachingRequest, GoogleVerifier, InvalidToken, SignInUnavailable
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from google.auth import crypt, jwt

CLIENT_ID = "client-123.apps.googleusercontent.com"
CERTS_URL = "https://www.googleapis.com/oauth2/v1/certs"


def _key_and_cert() -> tuple[bytes, bytes]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test")])
    now = dt.datetime.now(dt.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now - dt.timedelta(days=1))
        .not_valid_after(now + dt.timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    pem_key = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    return pem_key, cert.public_bytes(serialization.Encoding.PEM)


PEM_KEY, PEM_CERT = _key_and_cert()
SIGNER = crypt.RSASigner.from_string(PEM_KEY, key_id="k1")


class Response:
    def __init__(self, status: int, data: bytes, headers: dict[str, str]) -> None:
        self.status, self.data, self.headers = status, data, headers


class FakeTransport:
    """Serves the certificates, counting fetches."""

    def __init__(self, status: int = 200, cache_control: str = "public, max-age=21600") -> None:
        self.fetches: list[str] = []
        self.status, self.cache_control = status, cache_control

    def __call__(self, url: str, method: str = "GET", **kwargs: Any) -> Response:
        self.fetches.append(url)
        body = json.dumps({"k1": PEM_CERT.decode()}).encode()
        return Response(self.status, body, {"cache-control": self.cache_control})


def token(**overrides: Any) -> str:
    now = int(time.time())
    payload = {
        "iss": "https://accounts.google.com",
        "aud": CLIENT_ID,
        "sub": "1",
        "email": "ana@example.com",
        "email_verified": True,
        "iat": now,
        "exp": now + 3600,
        **overrides,
    }
    return jwt.encode(SIGNER, payload).decode()


def verifier(transport: FakeTransport, clock: Any = time.monotonic) -> GoogleVerifier:
    return GoogleVerifier(CLIENT_ID, request=CachingRequest(transport, clock=clock))


def test_a_good_token_is_verified_and_the_certificates_are_fetched_once():
    transport = FakeTransport()
    v = verifier(transport)
    assert v(token())["email"] == "ana@example.com"
    assert v(token(email="bo@example.com"))["email"] == "bo@example.com"
    assert transport.fetches == [CERTS_URL]  # cached between requests


def test_the_certificates_are_fetched_again_once_their_max_age_runs_out():
    transport, now = FakeTransport(cache_control="public, max-age=60"), [0.0]
    v = verifier(transport, clock=lambda: now[0])
    v(token())
    now[0] = 59.0
    v(token())
    now[0] = 61.0
    v(token())
    assert len(transport.fetches) == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"aud": "someone-else.apps.googleusercontent.com"},
        {"iss": "https://evil.example.com"},
        {"exp": -60, "iat": -3600},
        {"iat": 30},  # issued in the future, beyond the 10 s skew
    ],
)
def test_a_token_for_another_client_from_another_issuer_or_out_of_date_is_invalid(bad):
    # Times are offsets from now, resolved when the test runs, not when pytest collects it:
    # on a slow CI run the gap between the two was enough to bring "+30 s" inside the skew.
    now = int(time.time())
    claims = {k: now + v if k in ("exp", "iat") else v for k, v in bad.items()}
    with pytest.raises(InvalidToken):
        verifier(FakeTransport())(token(**claims))


def test_a_token_signed_by_another_key_or_garbled_is_invalid():
    other = crypt.RSASigner.from_string(_key_and_cert()[0], key_id="k1")
    forged = jwt.encode(other, {"iss": "https://accounts.google.com", "aud": CLIENT_ID}).decode()
    v = verifier(FakeTransport())
    for bad in (forged, "not-a-token", token()[:-5]):
        with pytest.raises(InvalidToken):
            v(bad)


def test_ten_seconds_of_clock_skew_are_allowed():
    assert verifier(FakeTransport())(token(iat=int(time.time()) + 5))["email"] == "ana@example.com"


def test_certificates_that_cant_be_fetched_mean_sign_in_is_unavailable_and_arent_cached():
    transport = FakeTransport(status=500)
    v = verifier(transport)
    for _ in range(2):
        with pytest.raises(SignInUnavailable):
            v(token())
    assert len(transport.fetches) == 2
