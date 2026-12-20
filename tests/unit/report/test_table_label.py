"""Properties of the CLI's redacted table labels."""

import re
from string import ascii_lowercase, ascii_uppercase
from urllib.parse import quote, unquote

from hypothesis import example, given, settings
from hypothesis import strategies as st

from whydiff.report.redacted import table_label
from whydiff.security.redact import credential_scope, remember_credentials
from whydiff.security.redact_config import MIN_UNLABELLED_SECRET_LENGTH

_BACKEND = st.sampled_from(("duckdb", "postgres"))
_NAME = st.text(ascii_lowercase, min_size=1, max_size=10)
_SHORT = st.text(ascii_uppercase, min_size=1, max_size=MIN_UNLABELLED_SECRET_LENGTH - 1)


def _bounded(secret: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(secret)}(?!\w)", text) is not None


def _masked_identifier(backend: str, label: str) -> str:
    assert label.startswith(f"{backend}:")
    identifier = label.removeprefix(f"{backend}:")
    assert "[redacted]" in identifier or "***" in identifier
    return identifier


@given(backend=_BACKEND, schema=_NAME, table=_NAME)
def test_safe_labels_keep_their_system_backend_and_dynamic_names(
    backend: str, schema: str, table: str
) -> None:
    label = f"{backend}:schema_{schema}.table_{table}"
    with credential_scope([]):
        assert table_label(label) == label
        assert table_label(f"unsupported:table_{table}") == "unknown"
    with credential_scope([], password=backend):
        assert table_label(label) == label
        assert table_label(f"{backend}:{backend}") == f"{backend}:[redacted]"


@settings(max_examples=150)
@given(
    backend=_BACKEND,
    schema=_NAME,
    table=_NAME,
    short=_SHORT,
    placement=st.sampled_from(("component", "dotted", "crossing", "overlap")),
)
def test_table_label_removes_bounded_long_credentials(
    backend: str, schema: str, table: str, short: str, placement: str
) -> None:
    schema = f"schema_{schema}"
    table = f"records_{table}"
    identifier = f"{schema}.{table}.{short}.view"
    label = f"{backend}:{identifier}"
    dotted = f"{schema}.{table}"
    known = {
        "component": (table,),
        "dotted": (dotted,),
        "crossing": (f"{backend}:{schema}",),
        "overlap": (dotted, f"{table}.{short}", table),
    }[placement]
    for secret in known:
        assert len(secret) >= MIN_UNLABELLED_SECRET_LENGTH and _bounded(secret, label)

    with credential_scope([]):
        remember_credentials(*known)
        if placement == "overlap":
            remember_credentials(short)
        projected = table_label(label)

    identifier = _masked_identifier(backend, projected)
    assert all(not _bounded(secret, projected) for secret in known)
    if placement == "overlap":
        assert short not in identifier.split(".")


@given(backend=_BACKEND, secret=_SHORT, position=st.sampled_from(("schema", "table", "bare")))
def test_table_label_hides_short_exact_identifiers(
    backend: str, secret: str, position: str
) -> None:
    identifier = {
        "schema": f"{secret}.table",
        "table": f"schema.{secret}",
        "bare": secret,
    }[position]
    with credential_scope([], password=secret):
        projected = table_label(f"{backend}:{identifier}")
    assert secret not in _masked_identifier(backend, projected).split(".")


@settings(max_examples=100)
@given(
    tail=st.text("0123456789@.:/? %&'\\", max_size=MIN_UNLABELLED_SECRET_LENGTH - 2),
    form=st.sampled_from(("whole_uri", "conflicting_uri", "dsn")),
)
@example(tail=".@/ ", form="whole_uri")
@example(tail="'\\. ", form="dsn")
def test_table_label_hides_short_structural_credentials(tail: str, form: str) -> None:
    # The uppercase prefix cannot coincide with the fixed names or mask markers.
    secret = f"P{tail}"
    host = "service-node.invalid"
    if form == "dsn":
        backend = "duckdb"
        encoded = secret.replace("\\", "\\\\").replace("'", "\\'")
        label = f"{backend}: catalog password='{encoded}' host={host}"
    else:
        backend = "postgres"
        encoded = quote(secret, safe="")
        label = f"{backend}://reader:{encoded}@{host}/db"

    with credential_scope([]):
        if form == "conflicting_uri":
            # The identifier alone can mask the host but cannot recognize the URI.
            remember_credentials(host)
        projected = table_label(label)

    identifier = _masked_identifier(backend, projected)
    assert encoded not in identifier and secret not in unquote(identifier)
    if form == "conflicting_uri":
        assert not _bounded(host, identifier)
