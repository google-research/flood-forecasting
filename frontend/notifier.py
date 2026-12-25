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
"""Sanitized SMTP email notifications for OpenHydroNet Web."""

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
from typing import Any

from frontend.config import (
    DEFAULT_LOCAL_SERVER_URL,
    HISTORICAL_MASTER_ZARR_NAME,
)

logger = logging.getLogger(__name__)

_DEFAULT_SENDER = 'openhydronet-noreply@example.com'
_PORT_TLS = 587
_PORT_SSL = 465
_MIN_PORT = 1
_MAX_PORT = 65535
_SMTP_TIMEOUT_S = 10
_ASCII_MIN = 32
_ASCII_DEL = 127
_MAX_EMAIL_LEN = 254

_EMAIL_RE = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}"
    r'@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?'
    r'(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$'
)
_STARTTLS_VALUES = frozenset({'', 'starttls', 'tls', 'true', '1', 'yes', 'on'})
_SSL_VALUES = frozenset({'ssl', 'smtps'})
_NO_TLS_VALUES = frozenset({'none', 'false', '0', 'no', 'off'})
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
    'font-size:11px;font-weight:700;background:#1e8e3e}'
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


def _esc(value: Any) -> str:  # noqa: ANN401
    """Escape any dynamic value for safe HTML interpolation."""
    return html.escape(str(value), quote=True)


def _is_valid_email(address: Any) -> bool:  # noqa: ANN401
    """Return True iff ``address`` is a single safe email without controls."""
    if not isinstance(address, str) or not 0 < len(address) <= _MAX_EMAIL_LEN:
        return False
    if any(
        ord(ch) < _ASCII_MIN
        or ord(ch) >= _ASCII_DEL
        or ch.isspace()
        or unicodedata.category(ch)[0] in ('C', 'Z')
        for ch in address
    ):
        return False
    if not _EMAIL_RE.fullmatch(address):
        return False
    local, _, _ = address.partition('@')
    return not (local.startswith('.') or local.endswith('.') or '..' in local)


def _sanitize_subject(subject: Any) -> str:  # noqa: ANN401
    """Strip CR, LF, and all control characters from an email subject."""
    cleaned = ''.join(
        ch
        for ch in ('' if subject is None else str(subject))
        if ord(ch) >= _ASCII_MIN
        and ord(ch) != _ASCII_DEL
        and unicodedata.category(ch)[0] != 'C'
    )
    return cleaned.strip() or '[OpenHydroNet] Notification'


def _sanitize_server_url(raw_url: Any) -> str | None:  # noqa: ANN401
    """Return a validated ``http``/``https`` URL without whitespace/controls."""
    if not isinstance(raw_url, str):
        return None
    candidate = raw_url.strip()
    if not candidate or any(
        ord(ch) < _ASCII_MIN or ord(ch) == _ASCII_DEL or ch.isspace()
        for ch in candidate
    ):
        return None
    parsed = urllib.parse.urlsplit(candidate)
    if parsed.scheme.lower() not in ('http', 'https') or not parsed.netloc:
        return None
    return candidate


def _resolve_job_label(job_info: dict[str, Any], result: dict[str, Any]) -> str:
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


def _load_smtp_settings(
    sender_email: str | None,
) -> tuple[str, int, str, str, str, str] | None:
    """Parse and validate SMTP environment variables without raising."""
    host = os.environ.get('SMTP_HOST', '').strip() or 'localhost'
    if any(ord(ch) < _ASCII_MIN or ch.isspace() for ch in host):
        logger.warning('Invalid SMTP_HOST configuration, skipping email.')
        return None

    raw_tls = os.environ.get('SMTP_USE_TLS', '').strip().lower()
    if raw_tls in _STARTTLS_VALUES:
        tls_mode, default_port = 'starttls', _PORT_TLS
    elif raw_tls in _SSL_VALUES:
        tls_mode, default_port = 'ssl', _PORT_SSL
    elif raw_tls in _NO_TLS_VALUES:
        tls_mode, default_port = 'none', _PORT_TLS
    else:
        logger.warning('Invalid SMTP_USE_TLS=%r, skipping email.', raw_tls)
        return None

    raw_port = os.environ.get('SMTP_PORT', '').strip()
    if not raw_port:
        port = default_port
    else:
        try:
            port = int(raw_port)
        except ValueError:
            logger.warning('Invalid SMTP_PORT=%r, skipping email.', raw_port)
            return None
        if not (_MIN_PORT <= port <= _MAX_PORT):
            logger.warning('Out-of-range SMTP_PORT=%d, skipping email.', port)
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
    return host, port, tls_mode, user, password, sender


def send_email(
    to_email: str,
    subject: str,
    text_body: str,
    html_body: str | None = None,
    sender_email: str | None = None,
) -> bool:
    """Send a sanitized plain-text/HTML email via configured SMTP."""
    if not _is_valid_email(to_email):
        logger.warning('Invalid recipient email %r, skipping.', to_email)
        return False
    settings = _load_smtp_settings(sender_email)
    if settings is None:
        return False
    host, port, tls_mode, user, password, sender = settings

    msg = EmailMessage(policy=email.policy.SMTP)
    msg['Subject'] = _sanitize_subject(subject)
    msg['From'] = sender
    msg['To'] = to_email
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


def format_extraction_email(
    job_info: dict[str, Any],
    result: dict[str, Any],
    server_url: str | None = None,
) -> tuple[str, str, str]:
    """Format sanitized plain-text and HTML emails for a background job."""
    job_label = _resolve_job_label(job_info, result)
    source = result.get('weather_source_name') or result.get(
        'weather_source', 'OpenHydroNet'
    )
    status = str(
        result.get('status') or job_info.get('status') or 'completed'
    ).upper()
    basins = result.get('basins_extracted_count') or (
        len(result.get('extracted_basins', [])) if result.get('batch') else 1
    )
    basin_id = result.get('basin_id', 'Multiple Basins')
    n_days = result.get('n_timesteps', 'Full Extent')
    zarr_path = result.get('master_zarr_path') or result.get(
        'master_zarr_rel_path', HISTORICAL_MASTER_ZARR_NAME
    )
    size_mb = result.get('master_size_mb') or result.get('size_mb', 'N/A')
    total_basins = result.get('total_basins_in_master', basins)
    d_start, d_end = (
        result.get('start_date', 'N/A'),
        result.get('end_date', 'N/A'),
    )
    job_id = job_info.get('job_id', 'N/A')
    error_msg = result.get('error') or job_info.get('error')

    raw_url = (
        server_url
        if server_url is not None
        else job_info.get('server_url', DEFAULT_LOCAL_SERVER_URL)
    )
    safe_url = _sanitize_server_url(raw_url)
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
    html_body = (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        f'<style>{_EMAIL_STYLE}</style></head><body><div class="card">'
        f'<div class="hdr"><span class="badge">{_esc(status)}</span>'
        f'<div class="ttl">{_esc(job_label)}</div>'
        f'<div class="sub">{_esc(source)} &bull; Job ID: '
        f'<code>{_esc(job_id)}</code></div></div>'
        '<div class="cnt"><div class="grid">'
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
        f'{err_html}{btn_html}</div>'
        '<div class="ftr">Generated automatically by OpenHydroNet Web</div>'
        '</div></body></html>'
    )
    return subject, text_body, html_body


def send_email_notification(
    to_email: str,
    job_info: dict[str, Any],
    result: dict[str, Any],
    server_url: str | None = None,
    sender_email: str | None = None,
) -> bool:
    """Format and send an email notification for a completed background job."""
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
