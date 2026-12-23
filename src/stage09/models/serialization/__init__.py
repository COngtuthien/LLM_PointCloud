"""Space-filling-curve serialization (z-order / Hilbert) copied verbatim from Pointcept
(https://github.com/Pointcept/Pointcept, commit 77f87abe, pointcept/models/utils/serialization; MIT licence,
Copyright (c) 2023 Pointcept). Only `encode` is used by the Stage 09 models."""
from .default import encode

__all__ = ["encode"]
