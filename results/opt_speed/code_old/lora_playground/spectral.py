"""Moved to nlalib.power (~/nla). Aliased so existing `lora_playground.spectral` imports, private names
(_DISABLE_SIGMA_MAX_GUARD) and monkeypatches keep acting on the one implementation."""
import sys

import nlalib.power as _impl

sys.modules[__name__] = _impl
