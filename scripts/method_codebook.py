"""The forecast-method codebook (numbers-v2) and the two label sets.

Each label set (data/method_labels/<annotator>/) holds method_labels.csv, one row
per forecast run and metric, and index.csv, the run index used for labelling
(literature_labels.csv and the label files are not read by the figures; see
labelling/README.md).
"""
import config

CODEBOOK_VERSION = "numbers-v2"
METRICS = ["cases", "deaths"]
CENTRAL = ["mechanistic_model", "statistical_model", "count_extrapolation", "ratio_extrapolation",
           "judgement", "external_model", "mixed", "none", "unclear"]
CENTRAL_COMPONENTS = [value for value in CENTRAL if value not in ("mixed", "none", "unclear")]
PARAMETER_SELECTION = ["judgemental", "literature_value", "data_derived", "mixed", "none", "unclear"]
PARAMETER_SOURCES = ["judgemental", "literature_value", "data_derived"]
UNCERTAINTY = ["distributional", "simulation", "scenario", "judgemental", "error_calibrated",
               "none_stated", "none", "unclear"]
COMPUTATION = ["code", "hand_in_text", "mixed", "stated_without_derivation", "none", "unclear"]
FLAGS = ["reporting_adjustment", "cfr_based_deaths", "context_adjustment", "previous_forecast_scoring",
         "external_model_reference", "none", "unclear"]
SPATIAL = ["spatial_model", "spatial_adjustment", "spatial_prediction", "spatial_context", "none", "unclear"]
CONFIDENCE = ["high", "medium", "low"]

LABELS = {annotator: config.INPUTS / "method_labels" / annotator for annotator in ("Claude", "Codex")}
