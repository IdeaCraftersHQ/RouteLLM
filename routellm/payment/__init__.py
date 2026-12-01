"""Payment gateway integration for Web3-based access control.

Provides HTTP 402 Payment Required protocol and blockchain payment handling.
"""

from .gateway import PaymentGateway
from .types import PaymentChallenge, PaymentReceipt, PaymentRefused

#: Environment variable holding the wallet's private key. The server's
#: `--wallet-key-env` defaults to it and the x402 adapter falls back to it.
WALLET_KEY_ENV = "ROUTELLM_WALLET_PRIVATE_KEY"

__all__ = [
    "WALLET_KEY_ENV",
    "PaymentChallenge",
    "PaymentGateway",
    "PaymentReceipt",
    "PaymentRefused",
]
