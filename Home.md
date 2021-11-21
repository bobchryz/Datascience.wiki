BDA AND MLAI PROJECT
ANALYZING BIG DATA
&
PREDICTING THE FUTURE PRICE OF USED CARS.

SUBMITTED BY:
CHRISTOPHER BASUMATARY 
 
Table of Contents
ABSTRACT	3
HISTORY / LITERATURE REVIEW	3
INTRODUCTION	4
BUSINESS RESEARCH OBJECTIVES	5
METHODOLOGY	5
Data Extraction	5
Data Transformation	6
Data Analysis	8
USED CAR PRICE PREDICTION	11
Regression Models	11
Model Selection and Justification	11
ARCHITECTURE	12
Logical and Technical Design	12
Deployment Environment	15
EVALUATION CRITERIA	16
R-Squared Error Calculation:	16
RESULT	17
FINDINGS, LIMITATIONS AND FUTURE WORKS	17
REFERENCES	18


ABSTRACT

In this project, we analyse the key parameters that determine the price of a used car. Also, we investigate the application of machine learning techniques to predict the prices of used cars in the future. Machine Learning models are used to predict the future prices of used cars on the basis of certain parameters. Pricing analytics play an important role for the companies that put these vehicles on sale and for the individuals out to buy the vehicle. These predictions are based on historical data collected from Kaggle. The predictions are evaluated and compared in order to find the best time to buy or sell a used car. 


HISTORY / LITERATURE REVIEW

●	Enes Gokce; January 10, 2020 - Predicting Used Car Prices with Machine Learning Techniques
●	Jose Manuel Garcis Portillo; October 14, 2020; End-to-end Data science Project: Predicting used car prices using Regression
●	Akhil Anand; December 28, 2020; End-to-end Project on Used Car Price Prediction
●	Kshitij Kumbar, Pranav Gadre, and Varun Nayak; 2019 - CS 229; Project Report: Predicting Used Car Prices
●	Lloyd Marina; June 1, 2016 - Buying and Selling Cars with Big Data
 
INTRODUCTION
The need for comfortable traveling gave rise to the usage of cars but due to the high prices of new cars, people have started to look for used ones. This has given rise to the used car market, which on its own has become a booming industry. This can also be ascertained by the emergence of numerous online portals for reselling used cars. The need for both the customer and the seller to be well-informed about the trends and patterns that determine the value of a used car in the market is increasing. 
Determining the price of a used car is a challenging task, due to the many factors that drive a used vehicle’s price on the market. The focal point of the project is to develop a machine learning model that can accurately predict the price of used cars based on various factors, in order to make an informed purchase decision. The factors that will be considered for making predictions will be “car_model”, “buying_price”, “make_year”, “vehicle_age”, “seller_type”, “mileage”, “engine_type”, “transmission_type”, “max power” and “seats”. The price of a used car depends on many factors. But, all customers do not consider all these factors due to their non-availability or customers’ time constraints. So, we aim to find the key factors that buyers can use to make the optimum purchase decision.

 
Contd. 20,000+ rows
 

BUSINESS RESEARCH OBJECTIVES

Objective 1: To clean the Data to perform Big Data Analysis and make it ready to run a regression.
Objective 2: Using Machine Learning model to perform predictive analysis to predict the future value of the vehicle.
METHODOLOGY

Data Extraction
Data were selected from kaggle.com which is basically a dataset from cardekho.com. It is structured data with labeled columns as features. Data had the presence of noise and outliers. 
The original dataset consisted of 20027 rows including headers and 14 columns. Information on the following were available- Vehicle_Name, buying_price, make_year, vehicle_age, seller_type, km_driven, owner_type, fuel_type, transmmission_type, mileage, engine, max_powe_bhp, seats.

 
Data Transformation
Original dataset: https://docs.google.com/spreadsheets/d/1iT1bluZuEcKhy-4mLfpHbTv9fwCp9gH9oYqlaa_2-Ho/edit?usp=sharing

 
Fig: Screenshot of transformed Dataset
A complete cleansing and transformation was performed using Pyspark in order to get the optimal dataset. Three least effective features namely engine, max_powe_bhp and seats were removed using drop function df.dropna(). It is because these features had the maximum null data which was affecting the overall analysis. Total over 10,000 rows with null data in columns were removed. 
An outlier data was found very distant from the other values so a filter function was used to remove vehicle_age above “<100”. Filter was also used to remove negative values as it is not practically possible to have age or sell value in negative. 
Some of the schemas of the dataset were being read as string instead of integers for which the transformation was required in order to make the grouping effective for analysis. Since buying_price and selling_price had decimals, we had to transform it to a data with no decimals by using multiplication with 10000. For example 1.3 L was transformed into 1,30,000. This cleaned data can now be used for Machine Learning purposes. 
  
Fig: Comparison of  schemas before and after dropping  the null values
 

Some of the useful libraries that was used during the cleansing were: 
●	pip install pyspark #used to build the pyspark environment. It is a combination of Python and Spark. 
●	from pyspark.sql import SQLContext #used to understand the sql queries. 
●	import seaborn as sns #used for graphical representation.
●	import matplotlib.pyplot as plt #used for graphical representation.
●	import pandas as pd #used for analysing the data
●	from pyspark.sql import SparkSession #used to launch temporary spark session
●	spark = SparkSession.builder.getOrCreate() #this creates the spark session. 
●	GroupBy was used to see the overall counts and average selling price of a particular vehicle. 
●	import plotly.express as px
 
Data Analysis
Observation: 
●	It is observed that most of the cars were being sold by Dealers. 
●	Individual sellers were in 60:40 ratio when compared to Dealers
●	Least were being sold by Trustmark Dealership. 
Observation:  
●	Petrol cars were the most sold 
●	Most sold brands Maruti & Hyundai.

 

●	A plotted graph for 3D representation of Selling Price, Vehicle Age and Kms Driven
 

●	Comparing year-wise total sales made by different sellers; only in 2019, individual sellers were able to sell more than dealers. Overall sales after the 2017 peak started to decline. 
 
Chart pulled using Rapidminer Studio.

 
●	Overall selling price decreases as vehicle age increases. There is a slight increase in selling price at a later stage.

 
●	CNG vehicle: Average selling price is lesser than the average buying price. Therefore, it is not advisable to resell a CNG vehicle. 
●	Diesel: Average selling price is much lesser than the average buying price. Reselling a diesel vehicle will result in high losses.
●	Electric vehicle: Both selling price and buying price are almost the same. Reselling an electric vehicle will not gain much profit.
●	Petrol vehicle: Reselling value is almost thrice the buying price. It is highly recommended that petrol vehicles must be resold.

USED CAR PRICE PREDICTION
The project is to train supervised machine learning models to predict the price of used cars. We use Historical Data to predict a future outcome. The dataset available from Cardekho is in labelled form. Hence, we use Supervised Machine Learning Models for creating a prediction model. By performing different Machine Learning models, the aim is to get a better result or less error with max accuracy. The purpose was to predict the price of the used cars having 11 predictors and 9544 data entries.
Initially, data cleaning is performed to remove the null values and outliers from the dataset, then Machine Learning models are implemented to predict the price of the cars.
 

Regression Models
The available options were Linear Regression, Ridge Regression, Lasso Regression, K-Neighbors Regressor, Random Forest Regressor, Bagging Regressor, Adaboost regressor and XGBoost.

Model Selection and Justification
Linear Regression: The main goal is prediction. So, linear regression is fit for use as a predictive model. Linear regression can fit a predictive model for an observed set of data values of the response and explanatory variables. After the development of the model, additional values of the explanatory variables are collected without the response value and the fitted model is used to make a prediction for the response.
Linear regression provides a linear approach to modeling the relationship between a scalar response (or dependent variable) and one or more explanatory variables (or independent variables). The relationships are modeled using linear predictor functions whose unknown model parameters are estimated from the data. The models are called linear models.

Lasso regression: Lasso regression obtains the subset of predictors and the prediction error for the quantitative response variable is minimized. This is done by the imposition of a constraint on model parameters that cause the regression variables to shrink towards zero.
Lasso regression is also a type of linear regression and it uses shrinkage. In shrinkage the data values are shrunk towards a central point, the mean.

Ridge Regression : Ridge regression helps to analyse the multiple regression data that has multicollinearity. Multicollinearity causes the variances to be large and far from true value while the least square estimates are unbiased.
ARCHITECTURE

Logical and Technical Design
The dataset is first cleaned to remove null values and outliers. The cleaned dataset is used for supervised learning techniques to create a predictive model. 

 

First the pandas data frame is used for the project. We need to further import the Matplotlib library. We also import train_test_split, linear regression, lasso and ridge regression along with metrics from ScikitLearn.
Now we import the Cardekho dataset onto the Pandas Data frame.
We further inspect the dataset and data points for null/missing values. The Big Data Analytics part of the project has already cleaned the data.
The pair plot and heatmap shows a number of outliers. These have to be removed from affecting the prediction accuracy.
 

 
The outliers are removed.
 

The categorical data has to be encoded now. The data under categories fuel type, owner type, seller type and transmission type are encoded into values.

 

The data will now be split into two sets - training data and test data. These datasets are used to train the model and then test it for prediction results.

 

Now the training data will be fit into the various machine learning models.
 

The prediction made by the model is tested and then evaluated using R squared Error. The actual price vs predicted price will be plotted.
Now the testing data model will be done in the same way – fit into the machine learning models, tested and evaluated after which the actual price vs predicted price will be plotted.

Deployment Environment
Google Colaboratory is the environment that is used. It is a free Jupyter Notebook Environment which runs in the cloud and stores notebooks in Google Drive. It is an open-source environment hosted by Google well suited for machine learning and data analysis. It can be accessed freely through the browser and is useful in Machine Learning projects.
EVALUATION CRITERIA
R-Squared Error Calculation: 
It is used for determining the accuracy of the prediction models. It is a representation of the variance of the response variable captured by the regression model. It is used in the evaluation of performance of regression models. It measures how close the data are fitted in the regression line.
 
 
 
RESULT

An accuracy of 0.65 or 65% was achieved. Our prediction model can predict the price of a used car with 65% accuracy. We were able to find the accuracy of our prediction model using the following evaluation measures. We used R squared mean, mean absolute error and mean squared error. From this we were able to calculate the accuracy of the model.


FINDINGS,LIMITATIONS AND FUTURE WORKS
Used car price prediction is possible using historical data. We are able to achieve accuracy to an extent while predicting the prices. But accuracy beyond a point was not achievable. This was due to limitations in data. Large number of values are missing or null. So we have to remove these during the cleaning process. Some of the columns had to be removed due to a large number of null values. This reduced the number of available parameters. Data availability is the main limitation faced during the project.

Secondly, the outliers also pose a problem to prediction and accuracy. Outliers in the dataset have to be removed. This further reduces the dataset. So, problems in the dataset are a main limitation.

Future works can be done to improve accuracy of the prediction. More complete datasets can be used to obtain better predictions. So the future works can look into better datasets and enhance the accuracy of the prediction.


 

REFERENCES

	GITHUB Link: https://github.com/bobchryz/Datascience 
	Dataset: Kaggle
	StackOverflow

