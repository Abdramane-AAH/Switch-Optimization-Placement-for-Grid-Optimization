"""
Monte Carlo simulation of electrical network failures adapted to the
French distribution grid context, going beyond the uniform 0.05 baseline
used in Rossmann et al. (2026).

FranceMonteCarloSimulator : pipeline block
    Simulates multiple categories of failure events specific to France,
    computes a per-edge prob_failure that reflects the real risk exposure
    of each cable based on its physical properties and the French grid context.

    Reads  context["graph"] — enriched graph from FeatureEngineer
    Writes context["graph"] — graph with prob_failure on each edge
           context["prob_failure_by_event"] — breakdown by event type

Event categories simulated:
    Atlantic storms    : high-impact, length and exposure dependent
    Heatwave overload  : demand-driven thermal stress
    Cold snap / ice    : icing on long aerial lines
    Lightning strikes  : length-dependent, random
    Cable aging        : resistance-based baseline fragility
    Winter demand peak : France-specific, heating load driven

Combination:
    Final prob_failure = weighted average across all event types.
    Weights reflect the relative contribution of each event category
    in the French grid failure statistics.

Context keys written:
    graph                  : nx.Graph — edges enriched with prob_failure
    prob_failure_by_event  : dict { event_name → { edge → prob } }
"""

from __future__ import annotations

import numpy as np
import networkx as nx

from base_handler import Handler


_DEFAULT_EVENT_WEIGHTS = {
    "atlantic_storm":   0.30,
    "heatwave":         0.20,
    "cold_snap":        0.15,
    "lightning":        0.10,
    "cable_aging":      0.15,
    "winter_peak":      0.10,
}


class FranceMonteCarloSimulator(Handler):
    """
    Compute per-edge failure probabilities via Monte Carlo simulation
    tailored to the French electrical distribution grid context.

    Args:
        n_simulations  : number of Monte Carlo draws per event type
        event_weights  : dict overriding default weights per event category
        random_seed    : seed for reproducibility
    """

    def __init__(
        self,
        n_simulations: int = 10_000,
        event_weights: dict[str, float] | None = None,
        random_seed: int = 42,
    ):
        super().__init__()
        self.n_simulations = n_simulations
        self.event_weights = event_weights or _DEFAULT_EVENT_WEIGHTS
        self.random_seed = random_seed

    def handle(self, context: dict) -> dict:
        rng = np.random.default_rng(self.random_seed)
        graph = context["graph"]

        edge_properties = self._extract_edge_properties(graph)

        prob_failure_by_event = {
            "atlantic_storm": self._simulate_atlantic_storm(edge_properties, rng),
            "heatwave":       self._simulate_heatwave(edge_properties, graph, rng),
            "cold_snap":      self._simulate_cold_snap(edge_properties, rng),
            "lightning":      self._simulate_lightning(edge_properties, rng),
            "cable_aging":    self._compute_aging_fragility(edge_properties),
            "winter_peak":    self._simulate_winter_peak(edge_properties, graph, rng),
        }

        combined = self._combine_probabilities(
            prob_failure_by_event, self.event_weights
        )

        for u, v in graph.edges():
            graph.edges[u, v]["prob_failure"] = round(
                float(combined.get((u, v), 0.05)), 6
            )

        context["prob_failure_by_event"] = prob_failure_by_event

        return self.pass_to_next(context)

    def _extract_edge_properties(self, graph: nx.Graph) -> dict:
        properties = {}
        lengths = np.array([
            graph.edges[u, v].get("length_km", 0.3)
            for u, v in graph.edges()
        ], dtype=float)

        max_length = lengths.max() if lengths.max() > 0 else 1.0

        for index, (u, v) in enumerate(graph.edges()):
            attributes = graph.edges[u, v]
            length = attributes.get("length_km", 0.3)
            properties[(u, v)] = {
                "length_km":          float(length),
                "normalized_length":  float(length / max_length),
                "demand_source":      float(graph.nodes[u].get("demand_kw", 0.0)),
                "demand_target":      float(graph.nodes[v].get("demand_kw", 0.0)),
            }

        return properties

    def _simulate_atlantic_storm(
        self,
        edge_properties: dict,
        rng: np.random.Generator,
    ) -> dict:
        """
        Atlantic storms hit France's western corridor (Brittany to South-West)
        with high intensity. Longer and more exposed lines fail significantly
        more often. Storm intensity is itself drawn from a heavy-tailed
        distribution reflecting observed Xynthia / Ciaran-class events.
        """
        failure_counts = {edge: 0 for edge in edge_properties}

        for _ in range(self.n_simulations):
            storm_intensity = float(rng.weibull(1.5))

            for edge, properties in edge_properties.items():
                exposure_factor = properties["normalized_length"]
                base_prob = 0.05 + 0.25 * exposure_factor * storm_intensity
                failure_prob = min(base_prob, 1.0)
                if rng.random() < failure_prob:
                    failure_counts[edge] += 1

        return {
            edge: count / self.n_simulations
            for edge, count in failure_counts.items()
        }

    def _simulate_heatwave(
        self,
        edge_properties: dict,
        graph: nx.Graph,
        rng: np.random.Generator,
    ) -> dict:
        """
        Heatwaves drive demand spikes through air conditioning, causing
        thermal overload on lines already operating near capacity.
        Lines feeding high-demand nodes are most at risk.
        France experiences increasingly severe heatwaves since 2003.
        """
        total_demand = sum(
            attributes.get("demand_kw", 0.0)
            for _, attributes in graph.nodes(data=True)
        )
        max_demand = max(
            (properties["demand_source"] + properties["demand_target"])
            for properties in edge_properties.values()
        ) or 1.0

        failure_counts = {edge: 0 for edge in edge_properties}

        for _ in range(self.n_simulations):
            heat_intensity = float(np.clip(rng.normal(0.5, 0.3), 0.0, 1.0))

            for edge, properties in edge_properties.items():
                line_load = (
                    properties["demand_source"] + properties["demand_target"]
                ) / max_demand
                thermal_stress = line_load * heat_intensity
                failure_prob = min(0.01 + 0.15 * thermal_stress, 1.0)
                if rng.random() < failure_prob:
                    failure_counts[edge] += 1

        return {
            edge: count / self.n_simulations
            for edge, count in failure_counts.items()
        }

    def _simulate_cold_snap(
        self,
        edge_properties: dict,
        rng: np.random.Generator,
    ) -> dict:
        """
        Ice accumulation on aerial lines increases mechanical stress and
        can cause cable rupture under combined weight and wind load.
        Longer lines accumulate more ice and are more vulnerable.
        Cold snaps affect France's central plateau and mountainous areas.
        """
        failure_counts = {edge: 0 for edge in edge_properties}

        for _ in range(self.n_simulations):
            ice_severity = float(np.clip(rng.exponential(0.3), 0.0, 1.0))

            for edge, properties in edge_properties.items():
                ice_load_factor = properties["normalized_length"] * ice_severity
                failure_prob = min(0.02 + 0.20 * ice_load_factor, 1.0)
                if rng.random() < failure_prob:
                    failure_counts[edge] += 1

        return {
            edge: count / self.n_simulations
            for edge, count in failure_counts.items()
        }

    def _simulate_lightning(
        self,
        edge_properties: dict,
        rng: np.random.Generator,
    ) -> dict:
        """
        Lightning causes instantaneous tripping on aerial lines.
        Probability scales with line length — longer lines present a
        larger target surface. France's south-west has the highest
        keraunic level (thunderstorm frequency) in metropolitan France.
        """
        failure_counts = {edge: 0 for edge in edge_properties}

        for _ in range(self.n_simulations):
            storm_activity = float(rng.uniform(0.0, 1.0))

            for edge, properties in edge_properties.items():
                failure_prob = min(
                    0.01 + 0.08 * properties["normalized_length"] * storm_activity,
                    1.0,
                )
                if rng.random() < failure_prob:
                    failure_counts[edge] += 1

        return {
            edge: count / self.n_simulations
            for edge, count in failure_counts.items()
        }

    def _compute_aging_fragility(
        self,
        edge_properties: dict,
    ) -> dict:
        """
        Cable aging is not a random event but a deterministic baseline
        fragility that increases failure probability regardless of external
        events. Longer cables have accumulated more mechanical stress over
        their lifetime. This models the French grid's aging infrastructure
        where a significant portion of lines are over 30 years old.
        No Monte Carlo is needed — this is a direct physical mapping.
        """
        return {
            edge: round(
                0.02 + 0.06 * properties["normalized_length"], 6
            )
            for edge, properties in edge_properties.items()
        }

    def _simulate_winter_peak(
        self,
        edge_properties: dict,
        graph: nx.Graph,
        rng: np.random.Generator,
    ) -> dict:
        """
        France's winter demand peak is unique in Europe due to the dominance
        of electric heating. On cold winter mornings, the entire country
        simultaneously activates heating, causing demand surges that can push
        lines beyond their rated capacity even without any weather event.
        Lines feeding high-demand areas are most exposed to this phenomenon.
        """
        max_demand = max(
            (properties["demand_source"] + properties["demand_target"])
            for properties in edge_properties.values()
        ) or 1.0

        failure_counts = {edge: 0 for edge in edge_properties}

        for _ in range(self.n_simulations):
            peak_severity = float(np.clip(rng.normal(0.4, 0.2), 0.0, 1.0))

            for edge, properties in edge_properties.items():
                load_ratio = (
                    properties["demand_source"] + properties["demand_target"]
                ) / max_demand
                overload_prob = min(
                    0.01 + 0.12 * load_ratio * peak_severity, 1.0
                )
                if rng.random() < overload_prob:
                    failure_counts[edge] += 1

        return {
            edge: count / self.n_simulations
            for edge, count in failure_counts.items()
        }

    def _combine_probabilities(
        self,
        prob_failure_by_event: dict[str, dict],
        weights: dict[str, float],
    ) -> dict:
        """
        Weighted average of per-event failure probabilities.

        Each event type contributes proportionally to its weight.
        The final prob_failure per edge reflects the full spectrum of
        risk exposures that a French distribution line faces over its lifetime.
        Probabilities are clipped to [0.0, 1.0] after combination.
        """
        total_weight = sum(weights.values())
        normalized_weights = {
            event: weight / total_weight
            for event, weight in weights.items()
        }

        all_edges = set()
        for event_probs in prob_failure_by_event.values():
            all_edges.update(event_probs.keys())

        combined = {}
        for edge in all_edges:
            weighted_sum = sum(
                normalized_weights.get(event, 0.0) * event_probs.get(edge, 0.0)
                for event, event_probs in prob_failure_by_event.items()
            )
            combined[edge] = float(np.clip(weighted_sum, 0.0, 1.0))

        return combined