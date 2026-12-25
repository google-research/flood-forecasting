# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Sanitized SMTP email notifications for OpenHydroNet Web.

Configuration environment variables:
    SMTP_HOST: SMTP server hostname (default: ``'localhost'``).
    SMTP_PORT: SMTP server port between 1 and 65535 (defaults to ``587`` for
        STARTTLS, ``465`` for SSL, and ``25`` when TLS is disabled).
    SMTP_USE_TLS: Transport security mode: ``'starttls'`` (default; also
        accepts ``'tls'``, ``'true'``, ``'1'``, ``'yes'``, ``'on'``),
        ``'ssl'`` (or ``'smtps'``), or ``'none'`` (``'false'``, ``'0'``,
        ``'no'``, ``'off'``).
    SMTP_FROM: Default sender email address
        (default: ``'openhydronet-noreply@example.com'``).
    SMTP_USER: Optional SMTP authentication username (refused when
        ``SMTP_USE_TLS`` disables TLS to prevent cleartext credential
        transmission).
    SMTP_PASSWORD: Password paired with ``SMTP_USER``.
"""

from __future__ import annotations

import email.policy
import html
import logging
import os
import re
import smtplib
import ssl
import unicodedata
import urllib.parse
from email.message import EmailMessage
from typing import TYPE_CHECKING, Any

from frontend.config import (
    DEFAULT_LOCAL_SERVER_URL,
    HISTORICAL_MASTER_ZARR_NAME,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)

_DEFAULT_SENDER = 'openhydronet-noreply@example.com'
_PORT_PLAIN = 25
_PORT_TLS = 587
_PORT_SSL = 465
_MIN_PORT = 1
_MAX_PORT = 65535
_SMTP_TIMEOUT_S = 10
_ASCII_MIN = 32
_ASCII_DEL = 127
_MAX_EMAIL_LEN = 254

_EMAIL_RE = re.compile(
    r"\A[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}"
    r'@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?'
    r'(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+\Z'
)
_STARTTLS_VALUES = frozenset({'', 'starttls', 'tls', 'true', '1', 'yes', 'on'})
_SSL_VALUES = frozenset({'ssl', 'smtps'})
_NO_TLS_VALUES = frozenset({'none', 'false', '0', 'no', 'off'})
_ERROR_STATUSES = frozenset({'FAILED', 'CANCELLED'})
_EXTRACTION_JOB_TYPES = frozenset({'historical_extraction', 'extraction'})
_EXTRACTION_RESULT_KEYS = frozenset(
    {
        'weather_source',
        'weather_source_name',
        'master_zarr_path',
        'master_zarr_rel_path',
        'basins_extracted_count',
        'extracted_basins',
        'total_basins_in_master',
        'master_size_mb',
        'n_timesteps',
    }
)
_JOB_LABELS: dict[str, str] = {
    'historical_extraction': 'Historical Extraction',
    'weather_refresh': 'Weather Refresh',
    'static_attributes': 'Static Attributes Extraction',
    'model_training': 'Model Training',
}

_EMAIL_STYLE = (
    'body{font-family:Roboto,sans-serif;line-height:1.5;color:#202124;'
    'background:#f8f9fa;margin:0;padding:24px}'
    '.card{background:#fff;border:1px solid #dadce0;border-radius:12px;'
    'max-width:640px;margin:0 auto;overflow:hidden}'
    '.hdr{background:#1a73e8;color:#fff;padding:20px 24px}'
    '.badge{display:inline-block;padding:3px 10px;border-radius:999px;'
    'font-size:11px;font-weight:700}'
    '.ttl{font-size:20px;font-weight:700;margin:8px 0 4px}'
    '.sub{font-size:13px;color:#d2e3fc}.cnt{padding:20px 24px}'
    '.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:0 0 16px}'
    '.box{background:#f8f9fa;border:1px solid #e8eaed;padding:10px 14px;'
    'border-radius:8px}.lbl{font-size:11px;color:#5f6368;font-weight:600}'
    '.val{font-size:14px;font-weight:700;margin-top:2px}'
    '.path{background:#f1f3f4;color:#174ea6;border:1px solid #dadce0;'
    'padding:10px 14px;border-radius:8px;font-family:monospace;font-size:12px}'
    '.err{background:#fce8e6;color:#a50e0e;border:1px solid #f6aea9;'
    'padding:10px 14px;border-radius:8px;margin-top:12px}'
    '.btn{display:inline-block;background:#1a73e8;color:#fff;'
    'text-decoration:none;padding:10px 20px;border-radius:8px;font-weight:600}'
    '.ftr{background:#f8f9fa;border-top:1px solid #dadce0;padding:12px 24px;'
    'font-size:12px;color:#5f6368;text-align:center}'
)


def _esc(value: object) -> str:
    """Escape any dynamic value for safe HTML interpolation."""
    return html.escape(str(value), quote=True)


def _is_unsafe_header_char(ch: str) -> bool:
    """Return True if ``ch`` is a control or Unicode line/paragraph break."""
    category = unicodedata.category(ch)
    return (
        ord(ch) < _ASCII_MIN
        or ord(ch) == _ASCII_DEL
        or category[0] == 'C'
        or category in ('Zl', 'Zp')
    )


def _has_control_or_whitespace(value: str) -> bool:
    """Return True if ``value`` contains whitespace or control characters."""
    return any(
        ord(ch) < _ASCII_MIN
        or ord(ch) == _ASCII_DEL
        or ch.isspace()
        or unicodedata.category(ch)[0] == 'C'
        for ch in value
    )


def _is_valid_email(address: object) -> bool:
    """Return True iff ``address`` is a single safe ASCII email address."""
    if not isinstance(address, str) or not 0 < len(address) <= _MAX_EMAIL_LEN:
        return False
    if not _EMAIL_RE.fullmatch(address):
        return False
    local, _, _ = address.partition('@')
    return not (local.startswith('.') or local.endswith('.') or '..' in local)


def _sanitize_subject(subject: object) -> str:
    """Strip controls and Unicode line/paragraph separators from a subject."""
    raw = '' if subject is None else str(subject)
    cleaned = ''.join(ch for ch in raw if not _is_unsafe_header_char(ch))
    return cleaned.strip() or '[OpenHydroNet] Notification'


def _sanitize_server_url(server_url: object) -> str | None:
    """Return a validated ``http``/``https`` URL without controls or spaces."""
    if not isinstance(server_url, str):
        return None
    candidate = server_url.strip()
    if not candidate or _has_control_or_whitespace(candidate):
        return None
    try:
        parsed = urllib.parse.urlsplit(candidate)
        _ = parsed.port
    except ValueError:
        return None
    if parsed.scheme.lower() not in ('http', 'https') or not parsed.netloc:
        return None
    return candidate


def _resolve_job_label(
    job_info: Mapping[str, Any],
    result: Mapping[str, Any],
) -> str:
    """Derive a human-readable job title from ``job_info`` or ``result``."""
    raw_label = job_info.get('label')
    if isinstance(raw_label, str) and raw_label.strip():
        return raw_label.strip()
    raw_type = job_info.get('job_type')
    if isinstance(raw_type, str) and raw_type.strip():
        key = raw_type.strip().lower()
        return _JOB_LABELS.get(
            key, key.replace('_', ' ').replace('-', ' ').title()
        )
    if any(
        k in result
        for k in ('weather_source', 'weather_source_name', 'master_zarr_path')
    ):
        return 'Historical Extraction'
    return 'Background Job'


def _is_extraction_job(
    job_info: Mapping[str, Any],
    result: Mapping[str, Any],
) -> bool:
    """Return True if ``job_info`` or ``result`` denotes an extraction job."""
    raw_type = job_info.get('job_type')
    if (
        isinstance(raw_type, str)
        and raw_type.strip().lower() in _EXTRACTION_JOB_TYPES
    ):
        return True
    return any(key in result for key in _EXTRACTION_RESULT_KEYS)


def _parse_smtp_port(default_port: int) -> int | None:
    """Parse and range-check ``SMTP_PORT``, returning ``None`` if invalid."""
    raw_port = os.environ.get('SMTP_PORT', '').strip()
    if not raw_port:
        return default_port
    try:
        port = int(raw_port)
    except ValueError:
        logger.warning('Invalid SMTP_PORT=%r, skipping email.', raw_port)
        return None
    if not (_MIN_PORT <= port <= _MAX_PORT):
        logger.warning('Out-of-range SMTP_PORT=%d, skipping email.', port)
        return None
    return port


def _load_smtp_settings(
    sender_email: str | None,
) -> tuple[str, int, str, str, str, str] | None:
    """Parse and validate SMTP environment variables without raising."""
    host = os.environ.get('SMTP_HOST', '').strip() or 'localhost'
    if _has_control_or_whitespace(host):
        logger.warning('Invalid SMTP_HOST configuration, skipping email.')
        return None

    raw_tls = os.environ.get('SMTP_USE_TLS', '').strip().lower()
    if raw_tls in _STARTTLS_VALUES:
        tls_mode, default_port = 'starttls', _PORT_TLS
    elif raw_tls in _SSL_VALUES:
        tls_mode, default_port = 'ssl', _PORT_SSL
    elif raw_tls in _NO_TLS_VALUES:
        tls_mode, default_port = 'none', _PORT_PLAIN
    else:
        logger.warning('Invalid SMTP_USE_TLS=%r, skipping email.', raw_tls)
        return None

    port = _parse_smtp_port(default_port)
    if port is None:
        return None

    env_from = os.environ.get('SMTP_FROM')
    sender = (
        sender_email
        if sender_email is not None
        else (env_from if env_from and env_from.strip() else _DEFAULT_SENDER)
    )
    if not _is_valid_email(sender):
        logger.warning('Invalid sender email %r, skipping email.', sender)
        return None

    user = os.environ.get('SMTP_USER', '').strip()
    password = os.environ.get('SMTP_PASSWORD', '')
    if user and tls_mode == 'none':
        logger.warning(
            'Refusing cleartext SMTP authentication with SMTP_USE_TLS=none; '
            'enable STARTTLS or SSL to authenticate.'
        )
        return None
    return host, port, tls_mode, user, password, sender


def send_email(
    to_email: str,
    subject: str,
    text_body: str,
    html_body: str | None = None,
    sender_email: str | None = None,
) -> bool:
    """Send a sanitized plain-text and optional HTML email via SMTP.

    Args:
        to_email: Single validated recipient email address.
        subject: Email subject line (sanitized before header assignment).
        text_body: Plain-text message body.
        html_body: Optional HTML alternative body.
        sender_email: Optional sender override; falls back to ``SMTP_FROM``
            and then the default noreply address.

    Returns:
        ``True`` if SMTP delivery succeeded, otherwise ``False``.
    """
    if not _is_valid_email(to_email):
        logger.warning('Invalid recipient email %r, skipping.', to_email)
        return False
    settings = _load_smtp_settings(sender_email)
    if settings is None:
        return False
    host, port, tls_mode, user, password, sender = settings

    msg = EmailMessage(policy=email.policy.SMTP)
    try:
        msg['Subject'] = _sanitize_subject(subject)
        msg['From'] = sender
        msg['To'] = to_email
    except ValueError as exc:
        logger.warning(
            'Invalid email header value (%s), skipping email.',
            type(exc).__name__,
        )
        return False
    msg.set_content(text_body, subtype='plain', charset='utf-8')
    if html_body is not None:
        msg.add_alternative(html_body, subtype='html', charset='utf-8')

    try:
        if tls_mode == 'ssl':
            ctx = ssl.create_default_context()
            conn = smtplib.SMTP_SSL(
                host, port, timeout=_SMTP_TIMEOUT_S, context=ctx
            )
        else:
            conn = smtplib.SMTP(host, port, timeout=_SMTP_TIMEOUT_S)
        with conn as client:
            if tls_mode == 'starttls':
                client.ehlo()
                client.starttls(context=ssl.create_default_context())
                client.ehlo()
            if user:
                if tls_mode == 'none':
                    logger.warning(
                        'Refusing cleartext SMTP authentication without TLS.'
                    )
                    return False
                client.login(user, password)
            client.send_message(msg)
    except (OSError, smtplib.SMTPException) as exc:
        logger.warning(
            'Failed to send email via %s:%d (%s).',
            host,
            port,
            type(exc).__name__,
        )
        return False

    logger.info('Sent email via %s:%d to %s', host, port, to_email)
    return True


def _render_email_html(
    *,
    job_label: str,
    status: str,
    subtitle_html: str,
    content_html: str,
) -> str:
    """Render the shared HTML notification card with status-aware badge."""
    badge_style = (
        'background:#fce8e6;color:#c5221f'
        if status in _ERROR_STATUSES
        else 'background:#1e8e3e;color:#fff'
    )
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        f'<style>{_EMAIL_STYLE}</style></head><body><div class="card">'
        f'<div class="hdr"><span class="badge" style="{badge_style}">'
        f'{_esc(status)}</span>'
        f'<div class="ttl">{_esc(job_label)}</div>'
        f'<div class="sub">{subtitle_html}</div></div>'
        f'<div class="cnt">{content_html}</div>'
        '<div class="ftr">Generated automatically by OpenHydroNet Web</div>'
        '</div></body></html>'
    )


def _format_extraction_details(
    *,
    job_id: object,
    job_label: str,
    status: str,
    result: Mapping[str, Any],
) -> tuple[str, list[str], str, str]:
    """Build subject, text lines, and HTML fragments for extraction jobs."""
    source = result.get('weather_source_name') or result.get(
        'weather_source', 'OpenHydroNet'
    )
    raw_basins = result.get('basins_extracted_count')
    if raw_basins is not None:
        basins = raw_basins
    elif result.get('batch'):
        extracted_basins = result.get('extracted_basins') or []
        basins = len(extracted_basins)
    else:
        basins = 1
    basin_id = result.get('basin_id', 'Multiple Basins')
    raw_timesteps = result.get('n_timesteps')
    n_days = 'Full Extent' if raw_timesteps is None else raw_timesteps
    zarr_path = result.get('master_zarr_path') or result.get(
        'master_zarr_rel_path', HISTORICAL_MASTER_ZARR_NAME
    )
    raw_size = result.get('master_size_mb')
    if raw_size is None:
        raw_size = result.get('size_mb')
    size_mb = 'N/A' if raw_size is None else raw_size
    raw_total = result.get('total_basins_in_master')
    total_basins = basins if raw_total is None else raw_total
    d_start = result.get('start_date', 'N/A')
    d_end = result.get('end_date', 'N/A')

    subject = _sanitize_subject(
        f'[OpenHydroNet] {job_label} {status} - {source} ({basins} Basins)'
    )
    lines = [
        f'OpenHydroNet - {job_label} Notification',
        '=' * 60,
        f'Job ID: {job_id}',
        f'Job Type: {job_label}',
        f'Status: {status}',
        f'Source: {source}',
        f'Date Range: {d_start} to {d_end} ({n_days} days)',
        f'Basins Processed: {basins} basin(s) (Target: {basin_id})',
        f'Total Basins in Master Archive: {total_basins}',
        f'Master Archive Size: {size_mb} MB',
        f'Master Zarr Store: {zarr_path}',
    ]
    subtitle_html = f'{_esc(source)} &bull; Job ID: <code>{_esc(job_id)}</code>'
    body_html = (
        '<div class="grid">'
        f'<div class="box"><div class="lbl">Source</div>'
        f'<div class="val">{_esc(source)}</div></div>'
        f'<div class="box"><div class="lbl">Basins Processed</div>'
        f'<div class="val">{_esc(basins)} Basins</div></div>'
        f'<div class="box"><div class="lbl">Date Range</div>'
        f'<div class="val">{_esc(d_start)} to {_esc(d_end)}</div></div>'
        f'<div class="box"><div class="lbl">Master Archive</div>'
        f'<div class="val">{_esc(size_mb)} MB '
        f'({_esc(total_basins)} basins)</div></div>'
        f'</div><div class="path">{_esc(zarr_path)}</div>'
    )
    return subject, lines, subtitle_html, body_html


def _format_generic_details(
    *,
    job_id: object,
    job_label: str,
    status: str,
    result: Mapping[str, Any],
) -> tuple[str, list[str], str, str]:
    """Build subject, text lines, and HTML fragments for generic jobs."""
    subject = _sanitize_subject(f'[OpenHydroNet] {job_label} {status}')
    lines = [
        f'OpenHydroNet - {job_label} Notification',
        '=' * 60,
        f'Job ID: {job_id}',
        f'Job Type: {job_label}',
        f'Status: {status}',
    ]
    message = result.get('message')
    if message:
        lines.append(f'Summary: {message}')
    subtitle_html = (
        f'OpenHydroNet Web &bull; Job ID: <code>{_esc(job_id)}</code>'
    )
    msg_html = (
        f'<div class="box"><div class="lbl">Summary</div>'
        f'<div class="val">{_esc(message)}</div></div>'
        if message
        else ''
    )
    body_html = (
        '<div class="grid">'
        f'<div class="box"><div class="lbl">Job Type</div>'
        f'<div class="val">{_esc(job_label)}</div></div>'
        f'<div class="box"><div class="lbl">Status</div>'
        f'<div class="val">{_esc(status)}</div></div>'
        f'</div>{msg_html}'
    )
    return subject, lines, subtitle_html, body_html


def format_extraction_email(
    job_info: Mapping[str, Any],
    result: Mapping[str, Any],
    server_url: str | None = None,
) -> tuple[str, str, str]:
    """Format sanitized plain-text and HTML emails for a background job.

    Args:
        job_info: Job metadata record (e.g., ``job_id``, ``job_type``,
            ``label``, ``status``, ``server_url``, ``error``).
        result: Job result payload returned by the worker task.
        server_url: Optional dashboard URL override; falls back to
            ``job_info['server_url']`` or ``DEFAULT_LOCAL_SERVER_URL``.

    Returns:
        A ``(subject, text_body, html_body)`` tuple ready for SMTP delivery.
    """
    job_label = _resolve_job_label(job_info, result)
    status = str(
        result.get('status') or job_info.get('status') or 'completed'
    ).upper()
    job_id = job_info.get('job_id', 'N/A')
    error_msg = result.get('error') or job_info.get('error')

    raw_url = (
        server_url
        if server_url is not None
        else job_info.get('server_url', DEFAULT_LOCAL_SERVER_URL)
    )
    safe_url = _sanitize_server_url(raw_url)

    if _is_extraction_job(job_info, result):
        subject, lines, subtitle_html, body_html = _format_extraction_details(
            job_id=job_id,
            job_label=job_label,
            status=status,
            result=result,
        )
    else:
        subject, lines, subtitle_html, body_html = _format_generic_details(
            job_id=job_id,
            job_label=job_label,
            status=status,
            result=result,
        )

    if error_msg:
        lines.append(f'Error: {error_msg}')
    if safe_url:
        lines.append(f'Web UI Dashboard: {safe_url}')
    text_body = '\n'.join(lines) + '\n'

    err_html = (
        f'<div class="err"><strong>Error:</strong> {_esc(error_msg)}</div>'
        if error_msg
        else ''
    )
    btn_html = (
        '<div style="text-align:center;margin-top:20px">'
        f'<a href="{_esc(safe_url)}" class="btn">Open Web Platform</a></div>'
        if safe_url
        else ''
    )
    html_body = _render_email_html(
        job_label=job_label,
        status=status,
        subtitle_html=subtitle_html,
        content_html=f'{body_html}{err_html}{btn_html}',
    )
    return subject, text_body, html_body


def send_email_notification(
    to_email: str,
    job_info: Mapping[str, Any],
    result: Mapping[str, Any],
    *,
    server_url: str | None = None,
    sender_email: str | None = None,
) -> bool:
    """Format and send an email notification for a completed background job.

    Args:
        to_email: Single validated recipient email address.
        job_info: Job metadata record.
        result: Job result mapping returned by the worker task.
        server_url: Optional dashboard URL override (keyword-only).
        sender_email: Optional sender address override (keyword-only).

    Returns:
        ``True`` if the email was delivered via SMTP, otherwise ``False``.
    """
    subject, text_body, html_body = format_extraction_email(
        job_info, result, server_url=server_url
    )
    return send_email(
        to_email=to_email,
        subject=subject,
        text_body=text_body,
        html_body=html_body,
        sender_email=sender_email,
    )
