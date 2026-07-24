#%%
import pandas as pd
import numpy as np
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
import sklearn.datasets
from sklearn.datasets import(load_breast_cancer)
from sklearn.tree import DecisionTreeClassifier
df = load_breast_cancer(as_frame=True).frame
print(df)
print(type(df))
#%%
print(f"shape of dataframe is {df.shape}")
print(f"\n ----------info of dataframe is-------------- \n{df.info()}")
print(f"\n description of dataframe is \n{df.describe()}")
#%%
#data classification into test and train
x = df.drop('target',axis=1)
y = df['target']
print(f"x data is \n{x}\n")
print(f"y data is \n{y}\n")
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test= train_test_split(x,y,test_size=0.2,random_state=42)
dt_model = DecisionTreeClassifier(random_state=42)
#%%
#training them now
dt_model.fit(x_train, y_train)
print("Model successfully trained, Commander!")
y_pred = dt_model.predict(x_test)
y_pred
#%%
#check accuracy
from sklearn.metrics import accuracy_score
score = accuracy_score(y_test,y_pred)#yeh tha humara test accuracy
print(f"Model Accuracy is: {score * 100}%")
#%%
# Step 1: Visual mapping weapons import karna
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# Step 2: Canvas (Figure) ka size bada karna taaki tree saaf dikhe
plt.figure(figsize=(20, 10))

# Step 3: Parde ke peeche chhupe tree ko plot karna
plot_tree(dt_model, 
          feature_names=x.columns,       # Har box mein feature ka asli naam likhne ke liye
          class_names=['Malignant', 'Benign'], # Final answer 0 aur 1 ki jagah English mein likhne ke liye
          filled=True,                   # Boxes ko color karne ke liye (purity ke hisaab se)
          rounded=True,                  # Boxes ko thoda sundar (rounded) banane ke liye
          fontsize=10)

# Step 4: Output display karna
plt.title("The Brain of Our Decision Tree", fontsize=15)
plt.show()
#%%
# #ab humko training accuracy 
# generate predictions specifically for the training data 
y_trainwalaprediction = dt_model.predict(x_train)
#ab training answer key ko training predictions se compare karo
training_accuracyscore = accuracy_score(y_train,y_trainwalaprediction)
print(f"Training Accuracy is: {training_accuracyscore * 100}%")
#%%
#test and train accuracy me 5 percnt ka gap hai means tree ne data ratt liya hai ab 
#ab tree ko prune krna hoga
#step[1]:
dt_model_pruned = DecisionTreeClassifier(random_state=42, max_depth=3)
#step[2]:
dt_model_pruned.fit(x_train,y_train)
#step[3]:
#new training accuracy
y_train_pred = dt_model_pruned.predict(x_train)
train_accuracynew = accuracy_score(y_train,y_train_pred)
#new test accuracy 
y_test_pred = dt_model_pruned.predict(x_test)
test_accuracynew = accuracy_score(y_test, y_test_pred)
# Step 5: Report the Results
print(f"New Training Accuracy (Practice Paper): {train_accuracynew * 100}%")
print(f"New Test Accuracy (Final Exam): {test_accuracynew * 100}%")

# %%
#now use of confusion matrix to get the overall report ki jo 5 percent errors rahe the woh kaise type ke the and unke details
#step 1 import
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
#step 2 Generate the matrix
cm = confusion_matrix(y_test,y_test_pred)
#step3 plot it on screen
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Malignant (0)', 'Benign (1)'], 
            yticklabels=['Malignant (0)', 'Benign (1)'])
plt.xlabel('Predicted by AI Cadet')
plt.ylabel('Actual Truth(Answer key)')
plt.show()

# %%
#now we gotta make it hypersensitive and eliminate all false negatives
#we will deploy class weights
# Step 1: Recruit the Hyper-Sensitive Cadet (Added class_weight='balanced')
dt_model_weighted = DecisionTreeClassifier(random_state=42, max_depth=3, class_weight='balanced')

# Step 2: Train the model on the ground
dt_model_weighted.fit(x_train, y_train)

# Step 3: Test on the battlefield (Final Exam)
y_test_pred_weighted = dt_model_weighted.predict(x_test)

# Step 4: Generate the new X-Ray (Confusion Matrix)
cm_weighted = confusion_matrix(y_test, y_test_pred_weighted)

# Plotting the matrix (Using 'Reds' color map to show High Alert status)
plt.figure(figsize=(6, 4))
sns.heatmap(cm_weighted, annot=True, fmt='d', cmap='Reds', 
            xticklabels=['Malignant (0)', 'Benign (1)'], 
            yticklabels=['Malignant (0)', 'Benign (1)'])
plt.xlabel('Predicted by Hyper-Sensitive AI')
plt.ylabel('Actual Truth (Answer Key)')
plt.title('The New Confusion Matrix (Class Weights Active)')
plt.show()



# %%
