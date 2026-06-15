import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Load Dataset
df = pd.read_csv("placementdata.csv")

# Handle Missing Values
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].mean())

# Encode Categorical Columns
for col in df.columns:
    if df[col].dtype == "object":
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

# Features and Target
X = df.drop("PlacementStatus", axis=1)
y = df["PlacementStatus"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("\n Enter Student Details")

CGPA = float(input("Enter CGPA: "))
Internships = int(input("Number of Internships: "))
Projects = int(input("Number of Projects: "))
Workshops_Certifications = int(input("Workshops/Certifications Count: "))
AptitudeTestScore = float(input("Aptitude Test Score: "))
SoftSkillsRating = float(input("Soft Skills Rating (1-10): "))
ExtracurricularActivities = int(input("Extracurricular Activities Count: "))
PlacementTraining = int(input("Placement Training (Yes=1, No=0): "))
SSC_Marks = float(input("10th Percentage: "))
HSC_Marks = float(input("12th Percentage: "))

# New Student Data
new_student = pd.DataFrame([[
    CGPA,
    Internships,
    Projects,
    Workshops_Certifications,
    AptitudeTestScore,
    SoftSkillsRating,
    ExtracurricularActivities,
    PlacementTraining,
    SSC_Marks,
    HSC_Marks
]], columns=X.columns)

# Prediction
prediction = model.predict(new_student)

print("\n Prediction Result")
if prediction[0] == 1:
    print("Student Placed")
else:
    print("Student Not Placed")