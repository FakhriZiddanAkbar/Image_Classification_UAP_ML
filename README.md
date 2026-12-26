# Natural Landscape Image Classification Using CNN and MobileNetV2

**NatureVision AI** · Machine Learning Final Practicum Exam (Ujian Akhir Praktikum, UAP) · Universitas Muhammadiyah Malang

[GitHub repository](https://github.com/FakhriZiddanAkbar/Image_Classification_UAP_ML) · [Dataset](#dataset) · [Test results](#test-results) · [Run locally](#run-locally)

**Streamlit live demo** — [MASUKKAN LINK STREAMLIT DI SINI]

NatureVision AI classifies a photograph as **forest**, **glacier**, **mountain**, or **sea**. The project compares a convolutional neural network (CNN) trained from scratch with a fine-tuned MobileNetV2 model. A Streamlit app lets users try both models on the same photo and inspect the scores for all four classes.

**MobileNetV2 classified 1,906 of 2,062 test images correctly**, achieving **92.43% accuracy** and **92.66% macro F1**. It is the default model in the app.

## Background and objectives

A glacier photograph can include a rocky mountain ridge, and a mountain photograph can include snow or ice. These shared features make it difficult to assign a single label to a scene. The experiment asks how well features learned from ImageNet transfer to this four-class problem.

The project has three objectives.

1. Train a Custom CNN as a baseline and adapt MobileNetV2 to the same landscape classes.
2. Compare both models on a common test set and identify which classes they confuse most often.
3. Make the trained models available through a web interface that shows both the prediction and its confidence.

## Dataset

The [Intel Image Classification dataset on Hugging Face](https://huggingface.co/datasets/sfarrukhm/intel-image-classification) contains six scene categories. NatureVision AI excludes `buildings` and `street`, leaving **11,523 labeled images** across four natural landscape classes.

| Output index | Class | Typical visual features | Test images |
| ---: | --- | --- | ---: |
| 0 | `forest` | Tree trunks, dense foliage, and woodland paths | 474 |
| 1 | `glacier` | Large ice masses, snowfields, and ice formations | 553 |
| 2 | `mountain` | Peaks, ridgelines, and rocky slopes | 525 |
| 3 | `sea` | Open water, waves, coastlines, and the horizon | 510 |
| | **Total** | | **2,062** |

### Data splitting

The experiment checked the dataset folders, image counts, file formats, and file integrity before splitting the data.

- **Training and validation** — The four selected classes in `seg_train` contained 9,461 images. A stratified split allocated 80% to training and 20% to validation, preserving the class proportions.
- **Testing** — The 2,062 images from the same four classes in `seg_test` remained separate from training and validation. Both models used this test set for final evaluation.

### Preprocessing and augmentation

Each image is converted to RGB and resized to **150 × 150 pixels**. During inference, [app.py](app.py) sends a single `float32` batch of shape `(1, 150, 150, 3)` to the selected model. Each saved model handles its own normalization.

| Model | Pixel transformation | Input range after normalization |
| --- | --- | --- |
| Custom CNN | `x / 255` | [0, 1] |
| MobileNetV2 | `x / 127.5 - 1` | [−1, 1] |

Both models apply random horizontal flips, rotations, zoom, and contrast adjustments during training. These transformations expose the models to different viewpoints, framing, and lighting. Augmentation is inactive during validation, testing, and prediction.

## Model architectures

### Custom CNN

The baseline learns its features from scratch. Four convolutional blocks use **32, 64, 128, and 256 filters**, respectively. Each block applies a 3 × 3 convolution, batch normalization, ReLU activation, and 2 × 2 max pooling.

Global average pooling reduces each feature map to a single value. The classifier then applies 40% dropout, a 128-unit dense layer with ReLU, 30% dropout, and a four-unit softmax output.

### MobileNetV2

**Transfer learning** starts with an ImageNet-pretrained MobileNetV2 backbone. Its inverted residual blocks use depthwise convolutions to extract spatial features. A new classifier applies global average pooling, 35% dropout, and a four-unit softmax layer to predict the landscape class.

**Fine-tuning** adapts the higher-level features to landscape images. The experiment targeted the final 30 backbone layers, keeping the earlier layers and batch normalization layers frozen.

Both models use the Adam optimizer and sparse categorical cross-entropy loss.

## Test results

The table uses the counts in the two [confusion matrices](#confusion-matrices). Accuracy is the fraction of correct predictions. Each macro metric gives equal weight to the four classes, regardless of how many test images each class contains.

| Model | Correct predictions | Accuracy | Macro precision | Macro recall | Macro F1-score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Custom CNN | 1,708 / 2,062 | 82.83% | 83.53% | 83.53% | 82.82% |
| **MobileNetV2** | **1,906 / 2,062** | **92.43%** | **92.62%** | **92.71%** | **92.66%** |

> **Metric verification** — The Streamlit comparison page lists 83.05% macro F1 for the Custom CNN. Its confusion matrix gives **82.82%** when averaging the four class F1-scores (95.71%, 75.46%, 76.22%, and 83.89%) before rounding. The other seven metrics agree with the app to two decimal places.

![Original test-set bar chart comparing accuracy, macro precision, macro recall, and macro F1 for both models](assets/model_comparison.webp)

### Confusion matrices

Rows represent actual classes and columns represent predictions. The diagonal counts correct predictions. Select a matrix to view it at full size.

| Custom CNN | MobileNetV2 |
| :---: | :---: |
| [![Custom CNN confusion matrix with 1,708 correct predictions](assets/confusion_matrix_custom_cnn.webp)](assets/confusion_matrix_custom_cnn.webp) | [![MobileNetV2 confusion matrix with 1,906 correct predictions](assets/confusion_matrix_mobilenetv2.webp)](assets/confusion_matrix_mobilenetv2.webp) |

### Error analysis and conclusion

- **Fewer false sea predictions.** The Custom CNN labeled 77 glaciers and 86 mountains as sea. MobileNetV2 reduced those counts to 20 and 6, respectively.
- **Glaciers and mountains remain the hardest pair.** MobileNetV2 classified 50 glaciers as mountains and 56 mountains as glaciers. Together, these account for 106 of its 156 errors. Snow, ice, and rocky slopes can appear in both classes.
- **Forest had the highest recall for both models.** The Custom CNN recognized 469 of 474 forest images, and MobileNetV2 recognized 472.

**MobileNetV2 is the best model for this test set.** It made 198 more correct predictions, improved accuracy by 9.60 percentage points, and achieved the highest macro F1. Its higher recall in every class supports its selection as the default classifier.

### Sample predictions

The examples below show the actual label, MobileNetV2 prediction, and confidence for 12 correctly classified images.

![Twelve correctly classified landscape photos with actual labels and MobileNetV2 confidence scores](assets/prediction_samples.webp)

## Streamlit application

The interface uses Indonesian navigation labels.

| Page | Features |
| --- | --- |
| **Beranda** (Home) | Explore the four classes, dataset size, and headline results. |
| **Klasifikasi** (Classification) | Select a model, upload a JPG, JPEG, PNG, or WebP image, or take a camera photo. View the predicted class, confidence, and a probability chart for all four classes. |
| **Perbandingan Model** (Model comparison) | Compare test metrics in a table and an interactive bar chart. |
| **Evaluasi** (Evaluation) | Inspect both confusion matrices and sample predictions. |
| **Metodologi** (Methodology) | Review the data split, preprocessing, augmentation, and training procedure. |

The app warns when the top score falls below **60%**. It always selects one of the four classes, even for an unrelated photo. A high score does not guarantee a correct prediction.

## Project structure

```text
NatureVision_Streamlit/
├── .streamlit/
│   └── config.toml
├── assets/
│   ├── confusion_matrix_custom_cnn.webp
│   ├── confusion_matrix_mobilenetv2.webp
│   ├── model_comparison.webp
│   └── prediction_samples.webp
├── models/
│   ├── README.md
│   ├── best_natural_landscape_model.keras
│   ├── custom_cnn_best.keras
│   └── mobilenetv2_best.keras
├── .gitignore
├── app.py
├── README.md
├── requirements.txt
└── run_windows.bat
```

The repository includes the inference app, trained models, and evaluation figures. The raw dataset and training scripts are outside this repository. The default checkpoint and `mobilenetv2_best.keras` contain the same model configuration and weights, so the three menu entries represent two distinct classifiers.

## Run locally

Use Git and 64-bit Python 3.13. The trained models are included in the repository, so you can run predictions without downloading the dataset or training a model.

### 1. Clone the repository

```bash
git clone https://github.com/FakhriZiddanAkbar/Image_Classification_UAP_ML.git NatureVision_Streamlit
cd NatureVision_Streamlit
```

If you already have the project open in VS Code, start at step 2 in the project root.

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies and start Streamlit

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) and select **Klasifikasi**. Choose a model and upload a landscape photo or use the camera. The [Streamlit configuration](.streamlit/config.toml) sets a 20 MB upload limit.

On Windows, you can also run `.\run_windows.bat` from the activated environment after installing the dependencies. To stop the server, press **Ctrl+C** in the terminal.
