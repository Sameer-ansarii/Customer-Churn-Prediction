# 📉 Customer Churn Prediction

### 👥 What is Customer Churn?

Customer churn happens when a customer decides to stop using a company’s product or service. This can lead to lost revenue and business growth challenges. That’s why it’s important to **predict which customers might leave**, so companies can try to keep them.

---

## 🧠 Project Overview

The goal of this project is to **build a machine learning model** that predicts whether a customer is likely to stop using our service (churn). By analyzing customer data such as age, location, monthly usage, and billing, the model can help businesses:

* Spot customers who are at risk of leaving.
* Take early action to retain them.
* Improve customer satisfaction and loyalty.
* Reduce churn and increase long-term revenue.

---

## 📊 Data Description

We used a dataset with customer information. Here's what each column means:

| Column Name                      | Description                                                     |
| -------------------------------- | --------------------------------------------------------------- |
| **CustomerID**                   | A unique ID for each customer                                   |
| **Name**                         | Customer’s name                                                 |
| **Age**                          | Customer’s age                                                  |
| **Gender**                       | Male or Female                                                  |
| **Location**                     | City where the customer is located (e.g., Houston, Miami, etc.) |
| **Subscription\_Length\_Months** | How long the customer has been subscribed (in months)           |
| **Monthly\_Bill**                | How much the customer pays per month                            |
| **Total\_Usage\_GB**             | Total internet/data usage in GB                                 |
| **Churn**                        | Whether the customer has left (1 = Yes, 0 = No)                 |

---

## 🛠️ Tools & Technologies Used

We used Python and several libraries and tools to analyze data and build models. Here's a simplified breakdown:

### 📌 Programming & Tools

* **Python**: Main language used for coding.
* **Jupyter Notebook**: Interactive environment for writing and running code.

### 📚 Data Handling

* **Pandas**: For reading and analyzing data tables.
* **NumPy**: For working with numbers and arrays.

### 📈 Visualization

* **Matplotlib** & **Seaborn**: To create graphs and charts that help us understand the data.

### 🤖 Machine Learning Libraries

* **Scikit-learn**: For building and testing machine learning models.
* **TensorFlow & Keras**: For deep learning models like neural networks.

### 🧪 Machine Learning Algorithms Used

We tried out many different models to see which one works best, including:

* **Logistic Regression**
* **Decision Tree**
* **K-Nearest Neighbors (KNN)**
* **Support Vector Machine (SVM)**
* **Naive Bayes**
* **Random Forest**
* **AdaBoost, Gradient Boosting, XGBoost**
* **Neural Networks**

### ⚙️ Other Important Techniques

* **StandardScaler**: Ensures all data features are on a similar scale.
* **PCA (Principal Component Analysis)**: Reduces the number of features to make the model simpler and faster.
* **GridSearchCV**: Helps us find the best settings for our models.
* **Cross-Validation**: Tests how well our model works on unseen data.
* **Early Stopping & ModelCheckpoint**: Used in deep learning to avoid overfitting and save the best model.
* **Evaluation Metrics**: We used metrics like Accuracy, Precision, Recall, F1-score, ROC Curve, and AUC to check model performance.

---

## ✅ Final Outcome

We successfully built a machine learning model that can **predict whether a customer is likely to churn** based on their data.

### Benefits:

* Identify customers who are likely to leave.
* Personalize customer service and offers.
* Take early action to retain valuable customers.
* Improve overall customer satisfaction and loyalty.

---

## 💡 Summary

By using data science and machine learning, this project helps businesses understand **which customers are at risk of leaving**. With this insight, companies can take steps to **retain more customers**, which leads to better growth and success over time.
