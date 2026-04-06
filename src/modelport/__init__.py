"""modelport — turn any ML model into an MCP tool."""

from importlib.metadata import PackageNotFoundError, version

from modelport.core.capability import Capability
from modelport.core.errors import CapabilityError
from modelport.core.intent import IntentOfUse
from modelport.runtime.adapters.callable import CallableBackend
from modelport.validation.errors import CapabilityValidationError

__all__ = [
    "Capability",
    "CallableBackend",
    "IntentOfUse",
    "CapabilityError",
    "CapabilityValidationError",
]

try:
    __version__ = version("modelport")
except PackageNotFoundError:
    __version__ = "0.0.0"
