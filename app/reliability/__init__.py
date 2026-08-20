"""Recovery for the runtime failures a person would otherwise read as silence.

Not safety and not observability: nothing here decides whether a turn is
allowed or records what happened. It exists because the failure mode that hurts
most in this service is the one with no message attached -- someone asking about
health coverage cannot tell a broken agent from one that ignored them.
"""

from app.reliability.silence import ReflectAndRetryOnSilencePlugin

__all__ = ["ReflectAndRetryOnSilencePlugin"]
