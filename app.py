import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

from xgboost import XGBRegressor
import joblib

# =====================================================
# LOAD DATASET
# =====================================================

food_df = pd.read_csv("zom_con.csv")

print("\nFirst 5 Rows:\n")
print(food_df.head())

# =====================================================
# CHECK MISSING VALUES
# =====================================================

missing_values = food_df.isnull().sum().sort_values(ascending=False)

# Features with >500 missing values
m_values = missing_values[missing_values > 500]

# =====================================================
# PLOT MISSING VALUES
# =====================================================

plt.figure(figsize=(10, 8))

sns.barplot(
    x=m_values,
    y=m_values.index,
    hue=m_values.index,
    palette='viridis',
    legend=False
)

plt.title("Missing Values By Feature")
plt.xlabel("Count of Missing Values")
plt.ylabel("Features")

# Save plot
plt.savefig("missing_values_plot.png")
plt.show()


print("\nMissing values plot saved successfully!")

# =====================================================
# DROP UNNECESSARY COLUMNS
# =====================================================

columns_to_drop = [
    'name',
    'votes',
    'Avg ratings',
    'Total ratings',
    'Restaurant_ID',
    'Delivery_Boy_ID',
    'Delivery_Boy_Rating',
    'Restaurant_Rating',
    'Festival',
    'Weekend',
    'Customer_Rating',
    'ID',
    'Order_ID',
    'Customer_ID',
    'Address',
    'Unnamed: 17'
]

food_df = food_df.drop(
    columns=[col for col in columns_to_drop if col in food_df.columns]
)

# =====================================================
# CHECK DATASET AFTER DROPPING
# =====================================================

print("\nDataset Shape After Dropping:")
print(food_df.shape)

print("\nRemaining Columns:\n")
print(food_df.columns.tolist())

# =====================================================
# HANDLE MISSING VALUES
# =====================================================

# Numerical columns
numeric_columns = food_df.select_dtypes(
    include=['int64', 'float64']
).columns

for col in numeric_columns:
    food_df[col] = food_df[col].fillna(
        food_df[col].median()
    )

# Categorical columns
categorical_columns = food_df.select_dtypes(
    include=['object']
).columns

for col in categorical_columns:
    food_df[col] = food_df[col].fillna(
        food_df[col].mode()[0]
    )

# =====================================================
# ENCODE CATEGORICAL COLUMNS
# =====================================================

label_encoder = LabelEncoder()

for col in categorical_columns:
    food_df[col] = label_encoder.fit_transform(
        food_df[col]
    )

# =====================================================
# DISPLAY FINAL DATASET
# =====================================================

print("\nFinal Dataset:\n")
print(food_df.head())

# Correlation Matrix
corr_matrix = food_df.corr(numeric_only=True)

# Correlation with delivery time
corr_with_delivery = corr_matrix['Delivery_Time_Minutes'].sort_values(
    ascending=False
)

# Display top correlated features
print("\nCorrelated Features With Delivery Time:\n")
print(corr_with_delivery.head(20))

# Select features with correlation > 0.25
c_features = corr_with_delivery[
    corr_with_delivery > 0.25
].index

# Keep only correlated features
food_df = food_df[c_features]

# Display final dataframe
print("\nDataset After Correlation Filtering:\n")
print(food_df.head())

# =====================================================
# DEFINE FEATURES & TARGET
# =====================================================

target_column = 'Delivery_Time_Minutes'

X = food_df.drop(columns=[target_column])

y = food_df[target_column]

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
X
y
# =====================================================
# TRAIN MODEL
# =====================================================

model = XGBRegressor(
    objective='reg:squarederror',
    learning_rate=0.01,
    max_depth=6,
    n_estimators=1000,
    subsample=0.65,
    random_state=42
)

model.fit(X_train, y_train)
# =====================================================
# PREDICTIONS
# =====================================================

y_pred = model.predict(X_test)

# =====================================================
# MODEL EVALUATION
# =====================================================

mae = mean_absolute_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("\nModel Performance:\n")

print("Mean Absolute Error:", mae)

print("R2 Score:", r2)

# =====================================================
# SAVE MODEL
# =====================================================

joblib.dump(model, "food_delivery_model.pkl")

print("\nModel Saved Successfully!")