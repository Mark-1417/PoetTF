"""Controllable character-level causal Transformer for Chinese poetry.

Modules are intentionally not imported eagerly.  On some Windows Python
distributions, importing torch during package discovery can initialize a second
OpenMP runtime before the command-line entry point applies its compatibility
setting.
"""
