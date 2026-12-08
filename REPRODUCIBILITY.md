
# Reproducibility Verification

## Overview

To verify the reproducibility of the final solution, the original implementation was executed again in a fresh Google Colab environment without changing the model architecture, preprocessing methods, hyperparameters, or ensemble optimization procedure.

The purpose of this experiment was to check whether the same implementation could generate identical age predictions across separate executions.

## Experimental Settings

| Parameter | Configuration |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA Tesla T4 |
| Random seed | 2026 |
| Training images | 424 |
| Testing images | 96 |
| Cross-validation | Stratified 5-Fold |
| Feature extractors | DINOv2, CLIP, SigLIP |
| Regression models | SVR and Ridge |
| Ensemble optimization | SLSQP |

## Reproduction Procedure

1. Opened a fresh Google Colab notebook.
2. Enabled the Tesla T4 GPU.
3. Uploaded both competition dataset archives.
4. Executed the original implementation without modifying the model settings.
5. Generated a new submission CSV file.
6. Compared the regenerated submission with the original submission.

## Comparison Results

| Verification | Result |
|---|---|
| Original submission records | 96 |
| Regenerated submission records | 96 |
| Matching image filenames | 96/96 |
| Matching age predictions | 96/96 |
| Different predictions | 0 |
| Maximum absolute difference | 0.0000 |
| Prediction agreement | 100% |
| Complete file comparison | Identical |

The comparison confirmed that both submission files contained exactly the same predictions. Their complete file contents were also identical.

## Reproducibility Considerations

The fixed random seed, consistent preprocessing, pretrained model identifiers, cross-validation settings, hyperparameter configurations, and ensemble optimization procedure support reproducibility.

However, future changes to package versions or pretrained model revisions may affect the results. The recorded execution environment should be used whenever possible.

## Conclusion

The repeated execution successfully reproduced all 96 age predictions without modifying the original implementation.

The final notebook and dependency information are available in this repository:

- [Final implementation](Age_Estimation_Final.ipynb)
- [Required dependencies](requirements.txt)
