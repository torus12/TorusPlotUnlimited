"""Research recipes: guided starting points with clearly labelled synthetic data.

A recipe never runs statistics by itself. It loads a synthetic sample, then the user asks
the recommender (which checks the data and the design), confirms the method and makes the
figure. ``design`` notes say what a replicate is, because pseudoreplication is the most
common way such analyses go wrong.
"""

from __future__ import annotations

from typing import Any

RECIPES: list[dict[str, Any]] = [
    {
        "id": "np-size", "title": "Nanoparticle diameter", "area": "Characterisation", "sample": "nanoparticle_size",
        "plot_type": "bar", "summary": "Compare hydrodynamic diameter across synthesis methods.",
        "design": "One value per independent batch. Several DLS runs of one batch are technical replicates: "
                  "average them first, do not enter them as separate points.",
        "steps": ["Load the synthetic data", "Ask for a recommendation", "Run the confirmed analysis",
                  "Make a bar + points figure with the comparisons"],
    },
    {
        "id": "zeta", "title": "Zeta potential", "area": "Characterisation", "sample": "zeta_potential",
        "plot_type": "bar", "summary": "Surface charge of different coatings (values can be negative).",
        "design": "Each value is the mean of 3 runs on one batch; batches are the replicates.",
        "steps": ["Load", "Recommend (spreads differ: expect Welch ANOVA)", "Run", "Bar + points"],
    },
    {
        "id": "pdi", "title": "DLS polydispersity (PDI)", "area": "Characterisation", "sample": "pdi",
        "plot_type": "box", "summary": "PDI is bounded between 0 and 1 and often skewed.",
        "design": "One PDI per independent batch. Let the recommender check normality before choosing a test.",
        "steps": ["Load", "Recommend", "Run", "Box plot with points"],
    },
    {
        "id": "release", "title": "Cumulative drug release", "area": "Formulation", "sample": "drug_release",
        "plot_type": "xy", "summary": "Release over time, fitted with a one-phase association model.",
        "design": "Each replicate column is an independent release experiment. Points from one experiment over "
                  "time are not independent of each other: compare fitted parameters, not every time point.",
        "steps": ["Load", "Nonlinear regression: one-phase association", "XY plot with the fitted curves"],
        "analysis": {"key": "nonlinear_regression", "params": {"model": "one_phase_association"}},
    },
    {
        "id": "calibration", "title": "Calibration curve", "area": "Assays", "sample": "calibration",
        "plot_type": "xy", "summary": "Absorbance versus concentration; linear regression with R squared.",
        "design": "Technical replicates of each standard. Report the fit and check residuals for curvature.",
        "steps": ["Load", "Linear regression", "XY plot with the fitted line"],
        "analysis": {"key": "linear_regression", "params": {}},
    },
    {
        "id": "isotherm", "title": "Adsorption isotherm (Langmuir)", "area": "Materials", "sample": "isotherm",
        "plot_type": "xy", "summary": "q = q_max * Ce / (K_d + Ce), fitted as one-site specific binding.",
        "design": "Bmax of the fit is q_max; K_L (Langmuir constant) = 1 / Kd. Freundlich has no built-in "
                  "model yet; enter it as a user equation if needed.",
        "steps": ["Load", "Nonlinear regression: one-site specific binding", "XY plot with the curve"],
        "analysis": {"key": "nonlinear_regression", "params": {"model": "one_site_binding_specific"}},
    },
    {
        "id": "viability", "title": "Cell viability / IC50", "area": "Biology", "sample": "dose_response",
        "plot_type": "dose_response", "summary": "Dose-response curves and IC50 for two formulations.",
        "design": "Replicate wells on one plate are technical replicates; independent experiments are the "
                  "biological replicates.",
        "steps": ["Load", "Nonlinear regression (4PL)", "Dose-response figure with the fits"],
        "analysis": {"key": "nonlinear_regression", "params": {}},
    },
    {
        "id": "uptake", "title": "Cellular uptake over time", "area": "Biology", "sample": "cell_uptake",
        "plot_type": "grouped_bar", "summary": "Fluorescence uptake for three formulations at three time points.",
        "design": "Four biological replicates per cell; different wells at each time point.",
        "steps": ["Load", "Recommend (two-way ANOVA)", "Run", "Grouped bars"],
    },
    {
        "id": "superplot", "title": "Per-cell uptake (SuperPlot)", "area": "Biology", "sample": "cell_uptake_cells",
        "plot_type": "superplot", "summary": "Many cells from a few experiments: analyse experiment means.",
        "design": "Cells are not independent replicates. The nested analysis uses the experiments as the unit.",
        "steps": ["Load", "Recommend (nested analysis)", "Run", "SuperPlot"],
    },
    {
        "id": "tumour", "title": "Tumour growth", "area": "In vivo", "sample": "tumor_growth",
        "plot_type": "grouped_bar", "summary": "The same animals measured every 4 days.",
        "design": "Repeated measures: each sub-column is one animal. Tick 'Same subjects measured in every row' "
                  "so the recommender chooses the mixed-design ANOVA.",
        "steps": ["Load", "Recommend with repeated measures", "Run", "Grouped figure"],
        "paired": True,
    },
    {
        "id": "biodistribution", "title": "Biodistribution", "area": "In vivo", "sample": "biodistribution",
        "plot_type": "grouped_bar", "summary": "%ID/g by organ for two formulations.",
        "design": "Each animal contributes one value per organ; organs of one animal are related. The two-way "
                  "ANOVA treats them as independent, which is a simplification to state in the methods.",
        "steps": ["Load", "Recommend", "Run", "Grouped bars"],
    },
    {
        "id": "survival", "title": "Survival", "area": "In vivo", "sample": "survival",
        "plot_type": "survival", "summary": "Kaplan-Meier curves with the log-rank test.",
        "design": "One row per animal; censored animals (Event = 0) still count until they leave the study.",
        "steps": ["Load", "Recommend (Kaplan-Meier + log-rank)", "Run", "Survival curve"],
    },
    {
        "id": "paired", "title": "Before / after", "area": "In vivo", "sample": "paired",
        "plot_type": "paired", "summary": "The same animals before and after treatment.",
        "design": "Each row is one animal: use a paired test, never an unpaired one.",
        "steps": ["Load", "Recommend (paired)", "Run", "Before-after plot"],
        "paired": True,
    },
    {
        "id": "response", "title": "Responders (contingency)", "area": "Clinical", "sample": "contingency",
        "plot_type": "stacked_bar", "summary": "Counts of responders by treatment; Fisher's exact test.",
        "design": "Each subject is counted once.",
        "steps": ["Load", "Recommend", "Run", "Stacked bars"],
    },
]
