"""Bybit V5 HMAC GET signing. Never log signing inputs or output."""
import hashlib
import hmac


def private_auth(config, expires):
    signature = hmac.new(config.api_secret.encode(), f'GET/realtime{expires}'.encode(), hashlib.sha256).hexdigest()
    return {'op':'auth', 'args':[config.api_key, expires, signature]}


def sign_get(secret, api_key, timestamp, recv_window=5000, query=''):
    payload=f'{timestamp}{api_key}{recv_window}{query}'
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
