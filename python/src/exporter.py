"""
This function is responsible for exporting the final processed data into two clean CSV files:
nodes.csv and edges.csv. These files follow a strict interface contract
defined jointly with the Julia team. Column names, types, and index ranges
must be respected exactly, as any deviation will cause the Julia DataFrames
ingestion to fail. Output files are written to data/output/ and are the
final deliverable of the Python pipeline.
"""