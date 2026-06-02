import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

from sklearn.ensemble import (
    RandomForestClassifier,
    StackingClassifier
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

# ===================================

st.set_page_config(
    page_title="Stacking Classification",
    page_icon="🔥",
    layout="wide"
)

st.markdown("""
<style>

.stApp{
background:
linear-gradient(
135deg,
#081420,
#132238
);
}

h1,h2{
color:#00F5FF;
}

.stButton>button{
width:100%;
background:#00F5FF;
color:black;
}

</style>
""", unsafe_allow_html=True)

# ===================================

st.title("🔥 Stacking Classification")

# DATA

data = load_breast_cancer()

X = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

y = data.target

# PREVIEW

with st.expander(
"Dataset Preview"
):

    st.dataframe(
        X.head()
    )

# ===================================
# PARAMETERS
# ===================================

st.sidebar.header(
"Base Learner Settings"
)

rf = st.sidebar.slider(
"Random Forest Trees",
50,
300,
100
)

depth = st.sidebar.slider(
"Decision Tree Depth",
1,
10,
4
)

knn = st.sidebar.slider(
"KNN Neighbors",
1,
15,
5
)

enable_svm = st.sidebar.checkbox(
"Use SVM",
True
)

# ===================================
# BASE LEARNERS
# ===================================

base = [

(
"Random Forest",

RandomForestClassifier(
n_estimators=rf,
random_state=42
)

),

(
"Decision Tree",

DecisionTreeClassifier(
max_depth=depth,
random_state=42
)

),

(
"KNN",

KNeighborsClassifier(
n_neighbors=knn
)

)

]

if enable_svm:

    base.append(

(
"SVM",

SVC(
probability=True
)

)

)

meta = LogisticRegression()

# ===================================
# SHOW MODELS
# ===================================

st.subheader(
"Models Used"
)

st.info("""

Base Learners:
• Random Forest
• Decision Tree
• KNN
""" +

("\n• SVM" if enable_svm else "")

+

"""

Meta Learner:
• Logistic Regression

""")

# ===================================
# SPLIT
# ===================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=.2,
    random_state=42
)

# ===================================
# STACK
# ===================================

model = StackingClassifier(

estimators=base,

final_estimator=meta

)

# ===================================
# TRAIN
# ===================================

if st.button(
"Train Model"
):

    with st.spinner(
    "Training..."
    ):

        model.fit(
            X_train,
            y_train
        )

    pred = model.predict(
        X_test
    )

    acc = accuracy_score(
        y_test,
        pred
    )

    st.metric(
        "Accuracy",
        round(
            acc,
            4
        )
    )

    fig, ax = plt.subplots()

    sns.heatmap(

        confusion_matrix(
            y_test,
            pred
        ),

        annot=True,

        fmt="d",

        cmap="Blues"

    )

    st.pyplot(
        fig
    )

# ===================================
# PREDICT
# ===================================

st.subheader(
"Predict"
)

vals = []

col1, col2 = st.columns(2)

for i, col in enumerate(X.columns):

    with col1 if i % 2 == 0 else col2:

        vals.append(

            st.slider(

                col,

                float(
                    X[col].min()
                ),

                float(
                    X[col].max()
                ),

                float(
                    X[col].mean()
                )

            )

        )

sample = pd.DataFrame(
    [vals],
    columns=X.columns
)

if st.button(
"Predict Result"
):

    model.fit(
        X_train,
        y_train
    )

    result = model.predict(
        sample
    )[0]

    prob = model.predict_proba(
        sample
    )[0]

    st.subheader(
        "Prediction Result"
    )

    st.write(
"""
Prediction Pipeline:

Base Learners
↓
Random Forest
↓
Decision Tree
↓
KNN
"""
+

("\n↓\nSVM" if enable_svm else "")

+

"""
↓
Meta Learner
↓
Logistic Regression
"""
)

    st.success(

        "🟢 Benign"

        if result

        else

        "🔴 Malignant"

    )

    st.write(
        f"Confidence: {max(prob)*100:.2f}%"
    )

# ===================================
# SAVE
# ===================================

os.makedirs(
"models",
exist_ok=True
)

joblib.dump(
model,
"models/stacking_classifier.pkl"
)

st.success(
"Model Saved"
)