"""Compatibility alias for trusted LSCModel pickles from earlier releases.
New code uses TCAMIL.Cluster.global_alignment. No fitting takes place here.
"""
from TCAMIL.Cluster.global_alignment import LSCModel

__all__ = ["LSCModel"]
