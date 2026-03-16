import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import accuracy_score, confusion_matrix  


df=pd.read_csv('Machine Learning/Titanic Survival/Titanic Data Set/train.csv')
df['Sex']=df['Sex'].replace({'male':0,'female':1})
sns.heatmap(df.corr(numeric_only=True))
# df=df.fillna(df.mean(numeric_only=True))
# sns.heatmap(df.isnull(), yticklabels=False, cmap='BuGn_r', cbar=False)
# sns.countplot(x='Survived',hue='Pclass',data=df)
plt.show()

split=StratifiedShuffleSplit(n_splits=1,test_size=0.2)


df=pd.get_dummies(df, columns=['Embarked','SibSp','Parch'])
df[['SibSp_0','SibSp_1','SibSp_2','SibSp_3']]=df[['SibSp_0','SibSp_1','SibSp_2','SibSp_3']].astype(int)
df[['Parch_0','Parch_1','Parch_2','Parch_4']]=df[['Parch_0','Parch_1','Parch_2','Parch_4']].astype(int)
df[['Embarked_C','Embarked_Q','Embarked_S']]=df[['Embarked_C','Embarked_Q','Embarked_S']].astype(int)
y=df['Survived']
x=df[['Fare','Pclass','Sex','Embarked_C','Embarked_Q','Embarked_S','Parch_0','Parch_1','Parch_2','Parch_4','SibSp_0','SibSp_1','SibSp_2','SibSp_3']]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.5,random_state=42)
model=LogisticRegression(max_iter=1000)
model.fit(x_train,y_train)

y_pred=model.predict(x_test)
y_prob=model.predict_proba(x_test)
print(y_prob)


acc=accuracy_score(y_test,y_pred)
print(acc)
cm  = confusion_matrix(y_test, y_pred)
print(cm)

final_df=pd.Series(y_pred)
final_df.to_csv("Machine Learning/Titanic Survival/TitanicTitanic Data Set/another attempt qubmission.csv",index=False)
print(y_pred)

# import pandas as pd
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score

# df=pd.read_csv('https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv')
# df=df.fillna(df.mean(numeric_only=True))
# df=df.dropna()
# df['Sex']=df['Sex'].replace({'male':0,'female':1})
# df=pd.get_dummies(df, columns=['Embarked','SibSp','Parch'])
# df[['SibSp_0','SibSp_1','SibSp_2','SibSp_3']]=df[['SibSp_0','SibSp_1','SibSp_2','SibSp_3']].astype(int)
# df[['Parch_0','Parch_1','Parch_2','Parch_4']]=df[['Parch_0','Parch_1','Parch_2','Parch_4']].astype(int)
# df[['Embarked_C','Embarked_Q','Embarked_S']]=df[['Embarked_C','Embarked_Q','Embarked_S']].astype(int)
# y=df['Survived']
# x=df[['Pclass','Sex','Embarked_C','Embarked_Q','Embarked_S','Parch_0','Parch_1','Parch_2','Parch_4','SibSp_0','SibSp_1','SibSp_2','SibSp_3']]


# x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.4,random_state=1)
# model=RandomForestClassifier(n_estimators=100, random_state=42)
# model.fit(x_train,y_train)
# y_pred=model.predict(x_test)
# y_prob=model.predict_proba(x_test)

# accuracy=accuracy_score(y_test,y_pred)
# print(accuracy)