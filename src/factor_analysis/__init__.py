"""Factor Analysis package implementing the Orthogonal Factor Model.

Provides Maximum Likelihood estimation via the Expectation-Maximization (EM)
algorithm, Principal Component factor extraction, orthogonal Varimax rotation,
Thomson and Bartlett factor scoring, and statistical goodness-of-fit diagnostics.
"""

from factor_analysis.data import (
    SyntheticFactorDataset,
    default_academic_parameters,
    generate_factor_data,
    load_dataset_csv,
    save_dataset_csv,
)
from factor_analysis.diagnostics import (
    BartlettSphericityResult,
    KMOResult,
    LikelihoodRatioTestResult,
    bartlett_sphericity_test,
    kaiser_meyer_olkin,
    likelihood_ratio_test,
    tucker_congruence,
)
from factor_analysis.estimators import (
    FactorAnalysisEM,
    PrincipalComponentFA,
    gaussian_log_likelihood,
)
from factor_analysis.rotation import RotationResult, varimax_rotation
from factor_analysis.scoring import bartlett_wls_scores, thomson_regression_scores

__all__ = [
    "BartlettSphericityResult",
    "FactorAnalysisEM",
    "KMOResult",
    "LikelihoodRatioTestResult",
    "PrincipalComponentFA",
    "RotationResult",
    "SyntheticFactorDataset",
    "bartlett_sphericity_test",
    "bartlett_wls_scores",
    "default_academic_parameters",
    "gaussian_log_likelihood",
    "generate_factor_data",
    "kaiser_meyer_olkin",
    "likelihood_ratio_test",
    "load_dataset_csv",
    "save_dataset_csv",
    "thomson_regression_scores",
    "tucker_congruence",
    "varimax_rotation",
]
