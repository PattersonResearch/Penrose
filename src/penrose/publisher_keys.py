"""Ed25519 key helpers for signed reproducible-research records."""
from __future__ import annotations

from typing import Any


class PublisherKeyError(ValueError):
    """A publisher key is missing, unavailable, or not Ed25519."""


def _serialization() -> tuple[Any, Any]:
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ed25519
    except ImportError as exc:
        raise PublisherKeyError(
            "Ed25519 signing requires the optional cryptography package"
        ) from exc
    return serialization, ed25519


def generate_publisher_keypair() -> tuple[str, str]:
    """Generate an Ed25519 private/public PEM pair without writing either key."""
    serialization, ed25519 = _serialization()
    key = ed25519.Ed25519PrivateKey.generate()
    private_pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("ascii")
    public_pem = key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("ascii")
    return private_pem, public_pem


def public_key_from_private(private_key_pem: str | bytes) -> str:
    """Derive the public Ed25519 PEM for a private PEM held by the secret seam."""
    serialization, ed25519 = _serialization()
    try:
        key = serialization.load_pem_private_key(
            private_key_pem.encode("utf-8") if isinstance(private_key_pem, str) else private_key_pem,
            password=None,
        )
    except (TypeError, ValueError) as exc:
        raise PublisherKeyError("publisher private key is not a valid unencrypted PEM") from exc
    if not isinstance(key, ed25519.Ed25519PrivateKey):
        raise PublisherKeyError("publisher private key must be Ed25519")
    return key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("ascii")

