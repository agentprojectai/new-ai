"""
WEFT — Weightless Executable Field Theory
==========================================

A learning machine with NO trainable weights and NO gradient descent.

Three primitives of the paradigm ("intelligence is executable compression"):

  PREDICT  — an adaptive hierarchical compressor over raw symbol streams.
             Perception is prediction; prediction is compression.
             Implemented as interpolated PPM (Cleary & Witten 1984) over a
             learned lexical segmentation of the raw stream.

  ABSTRACT — recursive digram consolidation (Re-Pair style) that rewrites
             frequent adjacent patterns into new symbols, producing a
             hierarchical chunk lexicon. The lexicon *is* the abstraction
             hierarchy; it is derived purely from raw-data statistics.

  EXECUTE  — transduction programs over a generic register-machine ISA,
             induced from raw (input, output) demonstrations by minimum
             description length search. Reasoning is the shortest executable
             explanation of observed transformations.

Every capability of the system is a *learned* object: compressor statistics,
chunk lexicon, retrieval weights, or an induced program. Nothing task-specific
is encoded by hand.
"""

__version__ = "0.1.0"
