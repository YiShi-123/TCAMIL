"""Tile-based legacy workflow; supply paths and trusted encoder wrappers explicitly.

The old script hard-coded private paths and assumed an undefined model argument.
All options now use the configurable Main entry point.
"""
from .Main import main

if __name__ == "__main__":
    main()
