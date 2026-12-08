
# Generative Prompt Age Estimation

## Student Details

- **Name:** Hasini Billa
- **Z Number:** Z23889233
- **Course:** CAP 6415 – Computer Vision
- **Participation:** Individual

## Project Overview

The goal of this competition is to predict the age of individuals from generated images. The problem is formulated as a regression task, where the input is an image and the expected output is a numerical age prediction.

Since the training dataset contains only 424 images, training a large deep learning model from scratch could lead to overfitting. To address this limitation, the final approach uses pretrained vision models for feature extraction and machine learning regression models for age prediction.

The main idea is to combine visual information from different pretrained models instead of depending on a single architecture. The final predictions are obtained through an optimized ensemble of the best-performing regression models.

## Dataset

The dataset provided for the competition consists of the following:

| Dataset | Number of Images |
|---|---:|
| Training images | 424 |
| Testing images | 96 |
| Total images | 520 |

The training CSV contains image filenames and their corresponding age labels. The test CSV contains image filenames for which predictions need to be generated.

The original competition dataset and the additional test images released later are loaded directly from their ZIP archives.

Before starting feature extraction, the implementation checks whether all required images are available and ensures that there is no overlap between training and testing filenames.


## Solution Architecture

The overall workflow of the final implementation is shown below.

```
                    Input Images
                         |
              Multi-View Preprocessing
                         |
          +--------------+--------------+
          |              |              |
       DINOv2           CLIP          SigLIP
          |              |              |
          +--------------+--------------+
                         |
           Feature Normalization and Fusion
                         |
              SVR and Ridge Regression
                         |
            Stratified 5-Fold Validation
                         |
                Best Model Selection
                         |
             Ensemble Weight Optimization
                         |
                Final Age Predictions
                         |
                   Submission CSV
```

The workflow begins with image preprocessing, followed by feature extraction using three pretrained vision models. Individual and combined feature representations are evaluated using SVR and Ridge Regression. The best-performing models are selected through cross-validation and combined using optimized ensemble weights to generate the final age predictions.


## Image Preprocessing

Age estimation can be influenced by image orientation, background information, and the position of the subject within an image.

To reduce dependence on a single image representation, three different views are generated for every image.

| Image View | Weight |
|---|---:|
| Original image | 0.45 |
| Horizontally flipped image | 0.25 |
| Center-cropped image | 0.30 |

The original image receives the highest weight because it preserves the complete image information. Horizontal flipping provides an alternative orientation, while center cropping places greater emphasis on the central region of the image.

Features are extracted separately from each view, normalized, and combined using the corresponding weights.

## Feature Extraction

Three pretrained vision models are used in the final solution.

### DINOv2

Pretrained model: `facebook/dinov2-base`

DINOv2 is used to capture visual characteristics such as image structure, textures, and semantic information.

The extracted representation combines the classification token with the mean of the remaining image tokens. This allows the representation to include both global and local visual information.

### CLIP

Pretrained model: `openai/clip-vit-base-patch32`

CLIP provides visual embeddings learned through image-text pretraining. It is included to introduce semantic information that may not be fully represented by DINOv2 features.

### SigLIP

Pretrained model: `google/siglip-base-patch16-224`

SigLIP provides another source of visual embeddings learned through image-language pretraining.

Combining SigLIP with DINOv2 and CLIP makes it possible to evaluate whether complementary visual representations improve age prediction.

All three models are used as pretrained feature extractors without fine-tuning their parameters.

This keeps the computational requirements manageable and reduces the risk of overfitting on the limited training dataset.

## Feature Fusion

Rather than assuming that combining all pretrained models would automatically produce the best results, five different feature representations are evaluated.

| Feature Representation | Composition |
|---|---|
| DINO | DINOv2 features |
| CLIP | CLIP features |
| SigLIP | SigLIP features |
| DINO_SigLIP | DINOv2 + SigLIP |
| Combined | DINOv2 + CLIP + SigLIP |

For the DINO_SigLIP representation, both models receive equal contributions.

For the combined representation, the following relative contributions are used:

- DINOv2: 40%
- CLIP: 20%
- SigLIP: 40%

The normalized embeddings are scaled using the square roots of their respective weights before concatenation. The resulting feature vectors are normalized again.

Evaluating individual and combined representations helps determine which visual features are most useful for the regression task.

## Regression Models and Hyperparameter Selection

Two regression algorithms are evaluated using the extracted features.

### Support Vector Regression

Support Vector Regression with an RBF kernel is used to capture nonlinear relationships between visual features and age.

The following hyperparameter combinations are evaluated:

| Parameter | Values |
|---|---|
| C | 30, 100, 300, 1000 |
| Gamma | 0.3, 1.0, 2.0, 4.0 |
| Epsilon | 0.1, 0.5, 1.0 |

### Ridge Regression

Ridge Regression is included to evaluate whether a regularized linear model can provide competitive predictions.

The alpha values evaluated are:

`0.01, 0.1, 1.0, 10.0`

Including both regression algorithms allows the solution to compare linear and nonlinear relationships rather than relying on a single regression method.

### Experimental Search Space

| Experiment | Count |
|---|---:|
| SVR configurations | 48 |
| Ridge configurations | 4 |
| Configurations per feature representation | 52 |
| Feature representations | 5 |
| Total configurations evaluated | 260 |
| Cross-validation folds | 5 |
| Total model fits during validation | 1300 |

The best-performing configurations are selected based on their validation RMSE.

## Cross-Validation

Because the available training dataset is relatively small, using a single training and validation split could make the results highly dependent on the selected samples.

To address this, stratified five-fold cross-validation is used.

The age labels are divided into quantile-based groups before creating the folds. This helps maintain a more consistent distribution of age groups across the validation partitions.

A fixed random seed of 2026 is used throughout the implementation.

Each regression configuration is trained and evaluated across all five folds. Predictions from the validation folds are combined to obtain out-of-fold predictions for the entire training dataset.

The predictions are also restricted to the minimum and maximum ages observed in the corresponding training fold.

## Evaluation Metric

The competition uses Root Mean Squared Error (RMSE) to evaluate prediction accuracy.

$$
RMSE = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2}
$$

RMSE measures the difference between the actual and predicted ages, with larger prediction errors receiving a greater penalty.

A lower RMSE indicates better prediction performance.

## Final Ensemble

After evaluating all regression configurations, the best model from each feature representation is identified.

The four highest-performing feature-specific models are selected as candidates for the final ensemble.

Instead of assigning equal weights to every model, the ensemble weights are optimized using Sequential Least Squares Programming (SLSQP).

The optimization is based on the out-of-fold predictions and follows three constraints:

- Each weight must be non-negative.
- Each weight must be between zero and one.
- The sum of all weights must equal one.

A regularization penalty is included to discourage excessive concentration of weights.

The optimized ensemble is compared against the best individual model. If the ensemble produces a higher validation RMSE, the implementation automatically falls back to the best individual model.

Finally, the selected regression models are retrained using all 424 training images, and predictions are generated for the 96 test images.

## Final Results

| Evaluation | RMSE |
|---|---:|
| Local cross-validation | 4.8500 |
| Kaggle public leaderboard | 4.96 |

The detailed experimental results, individual model performance, selected hyperparameters, and final ensemble weights are available in the notebook.

The local validation results are used for model selection, while the Kaggle leaderboard provides an external evaluation on the public test subset.

## Reproducibility

Reproducing the final submission was an important part of this project.

The original implementation was executed again in a fresh Google Colab notebook using the same datasets, model identifiers, preprocessing methods, hyperparameters, and random seed.

The regenerated submission was compared with the original submission.

| Comparison | Result |
|---|---|
| Total predictions | 96 |
| Image filenames | Identical |
| Image order | Identical |
| Predicted ages | Identical |
| Different predictions | 0 |
| Maximum prediction difference | 0.0000 |

The recorded comparison indicates that the same submission predictions were reproduced without changing the original implementation.

The random seed is fixed at 2026. However, future changes to Python packages or pretrained model revisions may affect reproducibility because the implementation does not lock every dependency version.

## How to Run the Solution

The notebook was executed using Google Colab with an NVIDIA Tesla T4 GPU.

### Step 1: Download the Notebook

Download the following notebook from this repository:

`Age_Estimation_Final.ipynb`

Open the notebook in Google Colab.

### Step 2: Enable GPU

Navigate to:

Runtime → Change runtime type → T4 GPU

### Step 3: Upload the Dataset

Download the competition datasets and upload both ZIP archives to the Colab `/content` directory.

Required files:

- `cap6415-competition-generative-prompt-age-estimation.zip`
- `GenerativePromptAgeEstimation-testset.zip`

The dataset files are not included in this repository.

### Step 4: Execute the Notebook

The notebook includes the required package installation command.

```bash
pip install transformers accelerate scikit-learn sentencepiece
```

Run the notebook to perform feature extraction, cross-validation, hyperparameter selection, ensemble optimization, and final prediction generation.

### Step 5: Obtain the Submission

After successful execution, the notebook generates a file named:

`submission.csv`

The submission contains two columns:

| Column | Description |
|---|---|
| Image | Test image filename |
| Age | Predicted age |

The final submission contains exactly 96 predictions.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- NumPy
- Pandas
- SciPy
- Pillow
- Google Colab

## Repository Structure

```text
Generative-Prompt-Age-Estimation/
├── Age_Estimation_Final.ipynb
└── README.md
```

## Limitations and Future Improvements

The main limitation of this competition is the relatively small number of labeled training images.

Although pretrained models provide useful visual representations, they are not specifically trained for this age estimation dataset.

Another limitation is that the same out-of-fold predictions are used for hyperparameter selection and ensemble optimization. Nested cross-validation could provide a more independent estimate of model performance.

Potential future improvements include evaluating age-specific pretrained models, incorporating facial region information, and experimenting with controlled fine-tuning.

## Conclusion

This project demonstrates how pretrained vision models can be combined with traditional machine learning algorithms to solve an age estimation problem with limited training data.

The final solution integrates multi-view feature extraction, complementary visual representations, systematic hyperparameter evaluation, and optimized ensemble learning.

The implementation also includes dataset validation and submission verification to support consistent execution and reproducibility.

## References

- [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193)
- [CLIP: Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- [SigLIP: Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)

## Author

Hasini Billa

CAP 6415 – Computer Vision
