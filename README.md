# Wine Quality Prediction Using Machine Learning

## 1. Introduction

Data analytics and machine learning have become important tools for understanding complex datasets and discovering patterns that may not be immediately visible through ordinary observation. One interesting application of these techniques is the analysis of wine quality, where different chemical properties can influence the characteristics and overall quality of a wine sample.

This project, **Wine Quality Prediction Using Machine Learning**, is undertaken as part of the Oasis Infobyte Data Analytics Internship under Level 2, Task 2. The project focuses on analysing the physicochemical properties of red wine and developing a machine learning model capable of classifying wine samples according to their quality.

The analysis is carried out using Python, with particular attention to data preprocessing, exploratory data analysis, graphical representation, classification and model evaluation. Instead of treating the dataset simply as numerical information, the project attempts to understand how different chemical characteristics interact with one another and how these characteristics contribute to the classification of wine quality.

The Random Forest Classifier is selected as the primary machine learning algorithm. Through this approach, the project explores how a collection of chemical measurements can be used to distinguish good-quality wine from average or low-quality wine.

## 2. Project Objective

The central objective of this project is to develop a data-driven approach for predicting wine quality using its physicochemical characteristics. The analysis aims to understand whether properties such as alcohol content, volatile acidity, sulphates, density, citric acid and other chemical measurements can provide useful information about the quality category of a wine sample.

Another important objective is to gain practical experience in applying supervised machine learning techniques to a real-world dataset. The project follows the complete analytical process, beginning with the collection and examination of data and progressing towards model development, prediction and performance evaluation.

Through this project, the intention is to understand how raw observations can be converted into meaningful information and how machine learning algorithms can support classification-based decision-making.

## 3. Dataset Description and Source

The dataset used in this project is the Red Wine Quality Dataset, obtained from the UCI Machine Learning Repository. It contains 1,599 observations of red wine samples, with 11 physicochemical input variables and one original quality score.

Each record represents an individual wine sample, while the variables describe its chemical composition. Fixed acidity represents the concentration of non-volatile acids, whereas volatile acidity measures volatile acids that can influence the taste and sensory characteristics of wine. Citric acid, residual sugar and chlorides provide additional information about the chemical composition.

The dataset also includes free and total sulphur dioxide, density, pH, sulphates and alcohol content. Together, these variables provide a useful foundation for studying the relationship between chemical composition and wine quality.

The original quality variable contains numerical scores. For this project, these scores are transformed into two categories to create a binary classification problem.

**Dataset Source:** UCI Machine Learning Repository – Wine Quality Dataset

https://archive.ics.uci.edu/dataset/186/wine+quality

## 4. Importing Python Libraries and Setting Up the Environment

The first stage of implementation involves importing the Python libraries required for data analysis and machine learning. Each library performs a different function within the project.

Pandas is used to load, organise and manipulate the dataset, while NumPy supports numerical calculations. Matplotlib and Seaborn are used to create graphical representations and explore relationships between variables.

Scikit-learn provides the machine learning tools required for dividing the dataset, training the Random Forest Classifier and measuring the model's performance.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
```

Importing these libraries at the beginning makes the entire analytical process easier to manage. It also ensures that the same set of tools can be used consistently throughout the project.

## 5. Loading and Initial Inspection of the Dataset

Once the required libraries are imported, the next step is to load the red wine dataset into the Python environment. The CSV file is read using Pandas, with a semicolon separator because that is the delimiter used in the original UCI dataset.

```python
df = pd.read_csv("winequality-red.csv", sep=";")

print("First Five Records:")
print(df.head())

print("Dataset Shape:")
print(df.shape)

print("Column Names:")
print(df.columns)

print("Dataset Information:")
df.info()

print("Statistical Summary:")
print(df.describe())
```

The `head()` function displays the first five observations, providing an initial understanding of how the information is organised. The `shape` function identifies the number of rows and columns, while `columns` displays the names of the available variables.

The `info()` function provides information about data types and non-null observations. The `describe()` function generates descriptive statistics, including the mean, standard deviation, minimum, maximum and quartile values.

These operations are important because they help establish the overall structure of the dataset before any further analytical work is undertaken.

## 6. Data Cleaning and Preparation

Data cleaning is an essential part of this project because the reliability of the final analysis depends on the quality of the information being processed. Before developing the prediction model, the dataset is examined for missing observations and duplicate records.

The following code checks the presence of missing values and identifies repeated observations.

```python
print("Missing Values:")
print(df.isnull().sum())

print("Duplicate Records:")
print(df.duplicated().sum())

df = df.drop_duplicates()

df = df.fillna(
    df.median(numeric_only=True)
)

print("Dataset After Cleaning:")
print(df.shape)
```

The `isnull().sum()` function checks whether any observations are missing from individual columns. The `duplicated()` function identifies repeated records, while `drop_duplicates()` removes those repetitions.

If missing numerical observations are present, median imputation is applied. The median is used because it represents the central value of a variable and is generally less affected by extreme observations than the mean.

The original UCI dataset is commonly reported as having no missing values. Therefore, the missing-value treatment in this code acts as an additional safeguard rather than an assumption that missing observations necessarily exist.

This stage prepares the dataset for further exploration and ensures that unnecessary duplicate observations do not remain in the analytical sample.

## 7. Exploratory Data Analysis (EDA)

Exploratory Data Analysis is one of the most important stages of this project. It helps move beyond the initial numerical inspection and provides a visual understanding of how the different variables behave.

Instead of immediately applying a machine learning algorithm, the project first explores the distribution of wine quality, alcohol content and other chemical properties. Graphical analysis makes it easier to identify patterns, compare observations and understand possible relationships between the variables.

### 7.1 Distribution of Wine Quality

The first visualisation examines how frequently each quality score appears in the dataset.

```python
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="quality")

plt.title("Distribution of Wine Quality")
plt.xlabel("Quality Score")
plt.ylabel("Number of Wine Samples")

plt.show()
```
<img width="695" height="470" alt="image" src="https://github.com/user-attachments/assets/db2b83fa-2701-449e-ba7a-a1d2a48a4112" />

The count plot provides a clear picture of the distribution of wine quality scores. It helps identify which quality categories are most common and whether the dataset contains a balanced representation of different quality levels.

This graph is particularly useful because the original quality score will later be converted into two classification categories. Understanding the original distribution helps explain why the resulting target classes may not contain equal numbers of observations.

### 7.2 Distribution of Alcohol Content

Alcohol content is another important characteristic of wine. This visualisation examines how alcohol values are distributed across the available samples.

```python
plt.figure(figsize=(8, 5))

sns.histplot(df["alcohol"], kde=True)

plt.title("Distribution of Alcohol Content")
plt.xlabel("Alcohol")
plt.ylabel("Frequency")

plt.show()
```
<img width="695" height="470" alt="image" src="https://github.com/user-attachments/assets/ba7a3c59-081d-4326-ba40-68091f4ea7b0" />

The histogram displays the frequency of different alcohol levels. The additional density curve provides a smoother representation of the distribution.

This analysis helps identify the concentration of observations around particular alcohol levels and whether the distribution is symmetric or concentrated within a particular range.

### 7.3 Alcohol Content Across Wine Quality Categories

The next graph explores how alcohol content varies across the original wine quality scores.

```python
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="quality",
    y="alcohol"
)

plt.title("Alcohol Content by Wine Quality")
plt.xlabel("Quality Score")
plt.ylabel("Alcohol Content")

plt.show()
```
<img width="687" height="470" alt="image" src="https://github.com/user-attachments/assets/a370dea4-17a0-4cde-b58b-313a597bc46b" />

The box plot compares the distribution of alcohol content across different quality scores. It displays the median, quartiles and potential extreme observations for each category.

This visualisation helps examine whether higher-quality wine samples tend to have different alcohol distributions from lower-quality samples. It also provides an opportunity to understand the variation within each quality category rather than focusing only on average values.

### 7.4 Correlation Analysis Through Heatmap

A correlation heatmap is generated to examine the relationships among the numerical variables in the dataset.

```python
plt.figure(figsize=(12, 8))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Wine Quality Correlation Heatmap")

plt.show()
```
<img width="1024" height="798" alt="image" src="https://github.com/user-attachments/assets/40899de2-6d65-496e-9026-b0e576384e6f" />

The heatmap represents correlation coefficients through different colours. Values closer to positive one indicate a stronger positive linear relationship, while values closer to negative one indicate a stronger negative linear relationship. Values near zero indicate a weaker linear association.

This graph is useful for understanding how chemical properties move in relation to one another. It also helps identify variables that may have meaningful associations with the original wine quality score.

However, correlation does not establish causation, and a strong correlation alone does not prove that one chemical property directly determines wine quality.

### 7.5 Volatile Acidity Across Wine Quality Categories

Volatile acidity is examined separately because it is an important chemical characteristic that may be associated with the sensory properties of wine.

```python
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="quality",
    y="volatile acidity"
)

plt.title("Volatile Acidity by Wine Quality")
plt.xlabel("Quality Score")
plt.ylabel("Volatile Acidity")

plt.show()
```
<img width="691" height="470" alt="image" src="https://github.com/user-attachments/assets/b45de1dc-c9ca-4cc7-be35-98b2f1134b9e" />

The box plot helps compare volatile acidity across different quality scores. It makes it possible to observe differences in median values, variation and potential outliers.

This analysis adds another dimension to the project by examining a chemical property that may be useful for distinguishing between different quality categories.

## 8. Creating the Target Variable for Classification

The original dataset contains numerical quality scores. However, the objective of this project is to develop a binary classification model rather than predict the exact original score.

For this purpose, a new variable named `quality_label` is created. Wine samples with a quality score of 7 or above are classified as Good Quality and assigned the value 1. Samples with a score below 7 are classified as Average or Low Quality and assigned the value 0.

```python
df["quality_label"] = (
    df["quality"] >= 7
).astype(int)

print("Wine Quality Categories:")
print(df["quality_label"].value_counts())
```

This transformation converts the original numerical quality score into a classification target that can be used by the Random Forest algorithm.

The resulting category counts are also examined to understand how many observations belong to each class. This is important because an imbalance between the two categories can influence how the model performs.

## 9. Feature Selection and Preparation

After creating the target variable, the independent variables and dependent variable are separated.

The chemical properties are treated as independent variables because they provide the information used by the model to classify wine quality. The newly created `quality_label` becomes the dependent variable because it represents the category the model is expected to predict.

The original `quality` column is removed from the input features to prevent information leakage. Keeping it would allow the model to access the original score from which the target category was directly created, resulting in an invalid evaluation.

```python
X = df.drop(
    ["quality", "quality_label"],
    axis=1
)

y = df["quality_label"]
```

This separation ensures that the model learns from the physicochemical measurements rather than directly using the original quality score.

## 10. Splitting the Dataset into Training and Testing Sets

Before developing the prediction model, the dataset is divided into two separate portions. The training dataset is used to teach the model the relationships between chemical properties and wine quality categories, while the testing dataset is reserved for evaluating its performance on observations that were not used during training.

An 80:20 division is applied, meaning that approximately 80 percent of the observations are used for training and the remaining 20 percent are used for testing.

The `stratify=y` parameter is included to preserve the proportion of both target categories across the training and testing sets.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
```

The `random_state=42` parameter ensures that the split can be reproduced when the code is executed again. This makes the analysis more consistent and easier to verify.

## 11. Developing the Random Forest Classification Model

The Random Forest Classifier is used as the primary machine learning algorithm in this project. Random Forest is an ensemble learning technique that combines the predictions of multiple decision trees.

Instead of depending on a single decision tree, the algorithm builds several trees using different samples and subsets of features. Their predictions are combined to produce the final classification.

This approach can capture complex relationships between the input variables and the target category. It is particularly useful for datasets where different characteristics may interact in ways that are not easily represented by a simple linear relationship.

The following code creates and trains the classification model.

```python
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

print("Random Forest Model Trained Successfully!")
```

The `n_estimators=200` parameter specifies that the model will use 200 decision trees. The `random_state=42` parameter supports reproducibility, while `class_weight="balanced"` adjusts the class weights according to their frequency in the training data.

The `fit()` function trains the model using the independent variables and their corresponding quality categories.

## 12. Predicting Wine Quality Categories

Once the model has been trained, it is used to predict the quality categories of the observations in the testing dataset.

The model examines the chemical characteristics of each test observation and predicts whether it belongs to the Good Quality or Average/Low Quality category.

```python
y_pred = model.predict(X_test)

results = pd.DataFrame({
    "Actual Quality": y_test.values,
    "Predicted Quality": y_pred
})

print(results.head(10))
```

The resulting table compares the actual classification with the category predicted by the model. This provides a direct way to examine whether the predictions match the observed target values.

The output is also useful for understanding the practical application of the model, as it demonstrates how chemical measurements can be converted into predicted quality categories.

## 13. Model Performance Evaluation

Developing a machine learning model is only one part of the analytical process. It is equally important to evaluate how accurately the model performs on unseen observations.

In this project, accuracy is calculated to measure the overall proportion of correct predictions. The classification report provides additional information through precision, recall and F1-score.

```python
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:")
print(round(accuracy * 100, 2), "%")

print("Classification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)
```

Accuracy provides an overall indication of the model's predictive performance. Precision measures how many observations predicted as belonging to a particular category were correctly classified. Recall measures how many actual observations from that category were successfully identified.

The F1-score combines precision and recall into a single measure, which is particularly useful when the distribution of the target classes is uneven.

The classification report therefore provides a more detailed understanding of model performance than accuracy alone.

## 14. Confusion Matrix Analysis

A confusion matrix is generated to compare the actual quality categories with the categories predicted by the model.

```python
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Average/Low",
        "Good"
    ]
)

disp.plot(cmap="Blues")

plt.title(
    "Wine Quality Prediction - Confusion Matrix"
)

plt.show()
```
<img width="587" height="455" alt="image" src="https://github.com/user-attachments/assets/4203ff0c-109c-42ca-a906-53d9a6109367" />

The confusion matrix separates predictions into four possible outcomes: correctly identified average/low-quality samples, correctly identified good-quality samples, average/low-quality samples incorrectly predicted as good, and good-quality samples incorrectly predicted as average/low.

This visualisation helps identify the types of classification errors made by the model. It is especially important in this project because the dataset may contain more observations in one quality category than the other.

Examining the confusion matrix alongside the classification report provides a more complete understanding of the model's strengths and limitations.

## 15. Feature Importance Analysis

One of the useful advantages of the Random Forest algorithm is its ability to provide feature importance scores. These scores help identify which input variables contributed most to the model's classification decisions.

The feature importance values are extracted from the trained model and arranged in descending order.

```python
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(importance)
```

A bar chart is then created to display the relative importance of the chemical properties.

```python
plt.figure(figsize=(9, 6))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title(
    "Feature Importance in Wine Quality Prediction"
)

plt.xlabel("Importance Score")
plt.ylabel("Wine Characteristics")

plt.show()
```
<img width="954" height="547" alt="image" src="https://github.com/user-attachments/assets/165cc66f-175c-43bb-a23a-8d16da55cbca" />

This graph makes it easier to identify which variables the model relied on most when making predictions. It can help direct attention towards characteristics that may be particularly useful for understanding differences between the two wine quality categories.

Feature importance should be interpreted carefully. It describes how the trained model used the available variables; it does not establish that a particular chemical property independently causes higher or lower wine quality.

## 16. Exporting the Prediction Results

After completing the prediction and evaluation stages, the actual and predicted classifications are saved in a separate CSV file.

This allows the results to be retained for future reference and makes it easier to examine the model's predictions outside the Jupyter Notebook.

```python
results.to_csv(
    "Wine_Quality_Predictions.csv",
    index=False
)

print("Predictions Saved Successfully!")
```

The exported file contains the actual quality category and the corresponding predicted category for each test observation.

This output is useful for documenting the results of the project and maintaining a record of the model's classification performance.

## 17. Understanding the Overall Results

The final results of the project are based on the model's performance on the testing dataset. The accuracy score provides an overall measure of correct classifications, while precision, recall and F1-score explain how effectively the model identifies each quality category.

The confusion matrix provides additional information about correct and incorrect predictions, and feature importance analysis helps identify which chemical measurements were most influential in the model's decisions.

The actual numerical results should be interpreted after executing the notebook. No fixed accuracy value is assumed in this documentation because model performance depends on the dataset after preprocessing and the execution of the classification model.

Together, these results demonstrate how machine learning can be applied to transform physicochemical measurements into useful predictions about wine quality.

## 18. Technologies and Tools Used

The project is developed using Python within a Jupyter Notebook environment. Pandas and NumPy support data manipulation and numerical calculations, while Matplotlib and Seaborn are used to create visualisations and explore the dataset.

Scikit-learn provides the tools for training the Random Forest Classifier, splitting the data and evaluating the predictions. The UCI Machine Learning Repository serves as the source of the red wine dataset.

## 19. Project Limitations

Although the model provides a structured approach to classifying wine quality, certain limitations should be considered. The dataset focuses on physicochemical measurements and does not include subjective factors such as individual taste preferences, consumer opinions, brand reputation or production methods.

The conversion of the original quality score into two categories also simplifies the information available in the dataset. Differences between individual quality scores are not represented once the observations are grouped into Good and Average/Low categories.

Furthermore, the model's predictions depend on the observations available in the dataset and should not automatically be treated as a universal measure of wine quality.

## 20. Conclusion

The Wine Quality Prediction project provides practical experience in applying data analytics and supervised machine learning to a real-world classification problem. Beginning with dataset inspection and cleaning, the analysis progresses through exploratory data analysis, graphical interpretation, target variable creation, model training and performance evaluation.

The use of the Random Forest Classifier demonstrates how multiple chemical characteristics can be considered together to predict wine quality categories. The visualisations and evaluation metrics make it possible to understand not only the model's predictions but also the patterns and relationships present in the dataset.

More importantly, the project has provided an opportunity to connect Python programming with statistical thinking and practical analytical problem-solving. It has strengthened my understanding of how raw data can be processed, explored and transformed into meaningful insights through machine learning.

## 21. Internship Information

**Organisation:** Oasis Infobyte

**Internship Domain:** Data Analytics

**Project Level:** Level 2

**Task:** Task 2 – Wine Quality Prediction

**Machine Learning Algorithm:** Random Forest Classifier

**Programming Language:** Python

**Dataset:** UCI Red Wine Quality Dataset

pretation.
