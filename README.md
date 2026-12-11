

# Rohit Patel Kaggle Project Loan-Approval
This repository involves an attempt on using machine learning methods to predict the loan status of the applicant by using the loan approval dataset from the kaggle challenge.

https://www.kaggle.com/competitions/playground-series-s4e10

## Overview

The goal for this task according to Kaggle is to determine if the applicant will be approved or not for the loan. The best approach for this dataset is by going for a classification attempt. This involves using a few models like the Logistic Regression and HistGradientBoosting.
Logistic Regression would make sense since it can predict the categorical outcome for binaries like 0 and 1. However the HistGradientBoosting can provide a better outcome by grouping continuous feature values. This model was able to predict the top probability for the target.

## Data

The type of data that was used was having multiple applicants with different types of background like age, income, employment years, and the type of loan that they need based off their intentions. There are 58,645 rows and 13 columns.
There were 7 numerical features and 3 categorical features. There is 1 target feature and 1 identifier feature. The identifier feature shows the ordered numbers instead of their names.
The target feature uses binary methods that only shows 0 and 1. The 1 means that the applicant is approved. The 0 means that the applicant was rejected. There were no missing values and duplicates. I split the data by using training first to see which model performs best.
The probability for the loan status is 85.76% for class 0 and 14.24% for class 1. This shows an imbalance. 

<img width="1920" height="293" alt="proper screen" src="https://github.com/user-attachments/assets/dc2f6404-84aa-4a16-93ee-d261cce84e8d" />

## Preprocessing and cleaning the Data

Even though there were no missing values and duplicates, there are still some problems within the dataset. The type of problems that I encountered were outliers. Some were ok but some showed inaccurate outcomes. The id feature had to be dropped since its meaningless.
The numerical features that had problems with outliers was person age and person employment length. The max value for both is 123. This highly affects the average. I removed the three rows that involved these outliers.
Another type of data cleaning that I had to do was adjust the inaccurate employment lengths based off age. It wouldn't make any sense if a 23-year-old had 17 years of employment. This would be their starting age at 6.
There were 28 rows that had this problem. I addressed this issue by making sure that their starting age is at 14. This made changes to the employment lengths. Another clean was extending the columns from 13 to 27.
The addition columns have the different types of loan intentions like medical, education, home improvement, and etc. The starting age of employment is also one of them along with the loan grades.
I also compared the original dataset and cleaned dataset by using the histogram plots. I used age, income, and employment length.

<img width="1920" height="1200" alt="Screenshot (54)" src="https://github.com/user-attachments/assets/7fad8c26-2ad1-4973-92c5-3cd33877fbcb" />


## Data Visualization

I used the 7 numerical features to compare the two classes. The age, income, and employment length showed the most skewedness out of the others. I also showed a percentage comparison involving the categorical features. For loan grade, we can see that class 1 outperforms class 0 for loan grade of D.
For loan intention, I showed a bar chart that would compare each of the intentions with their percentages based on each class. For person on default chart, we can see that N has the highest percentage for class 0 and 1 over Y. The person home ownership has features like mortgage, rent, own, and other. Class 0 has a high percentage in mortgage and other while class 1 has the highest percentage in rent. Class 0 seems to outperform class 1 in some of the categories. In the boxplot above, we can see the outliers for each numerical feature. The histograms for numerical features are shown below with comparisons between class 0 and class 1. You can see the skewedness on person age and person income.

<img width="1920" height="1200" alt="Screenshot (55)" src="https://github.com/user-attachments/assets/4033776b-7795-4a96-9d2c-3a8d39fbf040" />
<img width="1920" height="1200" alt="Screenshot (56)" src="https://github.com/user-attachments/assets/d2aa5310-c3aa-46e9-bc9e-7fc997eb7050" />

<img width="989" height="590" alt="loan intention by class percentage" src="https://github.com/user-attachments/assets/aa40d77a-ca53-4347-8543-bf55ae599742" />
<img width="989" height="590" alt="loan grade by class percentage" src="https://github.com/user-attachments/assets/393f084a-921f-42e7-94a6-a6cc6c3a0bdd" />
<img width="989" height="590" alt="home ownership" src="https://github.com/user-attachments/assets/40b0fcc4-faca-42a9-979f-8de74e599a01" />
<img width="989" height="590" alt="person default on file" src="https://github.com/user-attachments/assets/456c66b6-f24f-450a-b2ea-7964e3630b1a" />



## Machine Learning

I set up a training model to look for the train shape and validation. I used the HistGradientBoosting model to compare the default version and balanced version. The default had the highest ROC-AUC with 0.9539. It is higher than the balanced model with 0.9530.
It is also higher than the Logistic Regression model with 0.9030. The support for each class shows class 0 outperforming class 1. Class 0 has 10059 supports while class 1 has 1670 supports. They are addressed in all shown models.
I also used a confusion matrix to show the logistic regression with comparisons between the predicted and actual defaults along with no defaults for each of them. I then performed a test score for the baseline. This was based on the performance of validation.
For the final model testing, I used the HistGradientBoosting model for submission(39098, 2) and predicted range(0.0006 to 0.9963).

https://github.com/PrinceWarriorThrone/Rohit-Patel-Loan-Approval/blob/main/Confusion%20Matrix%20for%20Logistic%20Regression.png?raw=true

<img width="658" height="547" alt="Confusion Matrix for Logistic Regression" src="https://github.com/user-attachments/assets/a2fc780a-0012-4112-bac3-e57bfbba8992" />


## Conclusion

So according to this data, I observed the dataset by seeing if there were any missing values or duplicates along with cleaning it and developing the type of machine that is needed. The visualization showed me problems that can be resolved like observing the outliers and see which ones need to be removed. The only trouble was the person age feature and person employment length with outliers at 120. The dataset showed an imbalanced for the target variable. I saw the imbalanced on bar charts comparing class 0 and class 1. In the models that I used, only the HistGradientBoosting performed the best.
Both models showed class 0 outperforming class 1 in scores like ROC-AUC, precision, and recall. The project had some ups and downs. Overall, this project seems to be a potential on developing and coming up with new solutions.

## How to reproduce results?

If there is a dataset you want based off of approving loans, I would recommend Kaggle, since I got my dataset from them. Once you have the dataset, you would need to download their train.csv file and test.csv file. It is required to have both files in your Jupyter notebook so it can generate the dataset and get you started on working. This would get you ready to start coding. The main packages that you need for your python is pandas, NumPy, matplotlib, seaborn, SciPy, and scikit-learn. You can use either Jupyter notebook or google collab. The steps to run your codes is by generating the dataset, checking for missing values and duplicates, looking at data visualizations and their tables to see any outliers or problems, cleaning the data, and preparing the machine for machine learning. Installing the packages is the key to making your codes. To load a dataset, you need pandas to generate it. You can then print missing values, duplicates, and be able to see which features or columns are categorical or numerical along with target and identifier. Matplotlib and seaborn would let you type codes involving data visualization. For seaborn, you can create boxplots for numerical features to see any possible outliers. You would need matplotlib to generate the charts. You would mostly focus on features like age and employment years since they can sneak an age like 120. You can use NumPy to generate an array, solve matrix multiplications, and calculate the mean and standard deviation. SciPy wasn't used in my dataset. However, scikit-learn was used to develop machine learning. This would help you train and test the type of models to run involving the target feature. Using models like Logistic Regression can help you find the scores like accuracy, precision, and ROC-AUC. You can determine to see if this model is strong enough based off the scores. Overall, these steps can help you reproduce the results depending on the dataset.


## Code

This will show the codes I did with each steps.

https://github.com/PrinceWarriorThrone/Rohit-Patel-Kaggle-Project/blob/main/RP_Kaggle_Project.ipynb

## Software Setup

pandas

numpy

matplotlib.pyplot

seaborn

scipy.stats - chi2_contingency

model_selection - train_test_split

linear_model - LogisticRegression

ensemble - HistGradientBoostingClassifier

pipeline - make_pipeline

metrics - (accuracy_score, precision_score, recall_score,f1_score, confusion_matrix, roc_auc_score, classification_report)

model_selection - StratifiedKFold, cross_validate

## References

https://www.kaggle.com/competitions/playground-series-s4e10

https://www.ibm.com/think/topics/logistic-regression

https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html







