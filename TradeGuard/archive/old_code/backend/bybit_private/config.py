import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class PrivateConfig:
    api_key: str = field(default='', repr=False)
    api_secret: str = field(default='', repr=False)
    environment: str = 'mainnet'

    @classmethod
    def from_env(cls):
        return cls(os.getenv('BYBIT_API_KEY', '').strip(),
                   os.getenv('BYBIT_API_SECRET', '').strip(),
                   os.getenv('BYBIT_ENV', 'mainnet').strip().lower())

    @property
    def configured(self):
        return bool(self.api_key and self.api_secret)

    @property
    def base_url(self):
        return {'mainnet': 'https://api.bybit.com',
                'testnet': 'https://api-testnet.bybit.com'}[self.environment]


def masked_key(key):
    return key[:4] + '********' + key[-4:] if len(key) > 12 else '********' if key else None
