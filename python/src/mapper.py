"""
This function is responsible for remapping raw pandapower node identifiers to a strict
contiguous integer index ranging from 1 to N. This step is critical for
compatibility with the Julia optimizer, which initializes the graph with
SimpleGraph(N) and expects node IDs to be strictly contiguous. Any gap
or non-standard naming will cause index errors on the Julia side.
"""