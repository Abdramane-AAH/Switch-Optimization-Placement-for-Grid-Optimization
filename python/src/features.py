"""
This function is responsible for enriching the network graph with investment-related features
required by the stochastic optimization model. This includes computing node
weights W_i (financial criticality), identifying battery and generator
candidate nodes (is_bat_candidate, is_gen_candidate) based on spatial
heuristics, and assigning initial switch candidates on edges. These features
directly feed the first-stage decision variables of the two-stage stochastic
program described in the paper.
"""