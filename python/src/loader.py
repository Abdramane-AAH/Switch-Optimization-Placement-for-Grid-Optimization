"""
This function is responsible for loading the IEEE test network using pandapower and converting
it into a NetworkX graph. This module serves as the entry point of the pipeline:
it fetches the ground truth topology of the electrical network (buses, lines,
loads) directly from standardized datasets, avoiding any lossy visual extraction
from images or PDFs.
"""