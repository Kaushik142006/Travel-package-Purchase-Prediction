import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestRegressor
import streamlit as st

st.title("Travel Product Purchase Prediction")
file = st.file_uploader("Upload the file:", type=['csv', 'xlsx'])
if file:
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
    elif file.name.endswith(".xlsx"):
        df = pd.read_excel(file)
    else:
        st.write("Upload valid file format")
        st.stop()
    df.columns = df.columns.str.strip().str.lower()
    df = df.drop('customerid', axis=1)
    df["age"] = df["age"].fillna(df["age"].mean())
    df["age"] = list(map(int, df["age"]))
    df["typeofcontact"] = df["typeofcontact"].ffill()
    df["durationofpitch"] = df["durationofpitch"].fillna(df["durationofpitch"].mean())
    df["durationofpitch"] = list(map(int, df["durationofpitch"]))
    df["numberoffollowups"] = df["numberoffollowups"].fillna(df["numberoffollowups"].mean())
    df["numberoffollowups"] = list(map(int, df["numberoffollowups"]))
    df["preferredpropertystar"] = df["preferredpropertystar"].fillna(df["preferredpropertystar"].mean())
    df["preferredpropertystar"] = list(map(int, df["preferredpropertystar"]))
    df["numberoftrips"] = df["numberoftrips"].fillna(df["numberoftrips"].mean())
    df["numberoftrips"] = list(map(int, df["numberoftrips"]))
    df["numberofchildrenvisiting"] = df["numberofchildrenvisiting"].fillna(df["numberofchildrenvisiting"].mean())
    df["numberofchildrenvisiting"] = list(map(int, df["numberofchildrenvisiting"]))
    df["monthlyincome"] = df["monthlyincome"].fillna(df["monthlyincome"].mean())
    df_fea = df[[
        "age", "typeofcontact", "citytier", "durationofpitch",
        "occupation", "gender", "numberofpersonvisiting",
        "numberoffollowups", "productpitched",
        "preferredpropertystar", "maritalstatus", "numberoftrips",
        "passport", "pitchsatisfactionscore", "owncar",
        "numberofchildrenvisiting", "designation", "monthlyincome"
    ]]
    df_tar = df["prodtaken"]
    num_att = [
        "age", "citytier", "durationofpitch",
        "numberofpersonvisiting", "numberoffollowups",
        "preferredpropertystar", "numberoftrips",
        "passport", "pitchsatisfactionscore",
        "owncar", "numberofchildrenvisiting",
        "monthlyincome"
    ]
    char_att = [
        "typeofcontact", "occupation", "gender",
        "productpitched", "maritalstatus", "designation"
    ]
    def form_pip(num_att, char_att):
        num_pip = Pipeline([
            ("scale", StandardScaler()),
            ("impute", SimpleImputer(strategy="median")),
        ])
        char_pip = Pipeline([
            ("oneh", OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
        ])
        comp = ColumnTransformer([
            ("num", num_pip, num_att),
            ("char", char_pip, char_att)
        ])
        return comp
    fea_train, fea_test, tar_train, tar_test = train_test_split(
        df_fea, df_tar, test_size=0.2, random_state=42
    )
    p = form_pip(num_att, char_att)
    fea_train_pip = p.fit_transform(fea_train)
    oversample = SMOTE(random_state=42)
    fea_train_res, tar_train_res = oversample.fit_resample(fea_train_pip, tar_train)
    model = RandomForestRegressor()
    model = model.fit(fea_train_res, tar_train_res)
    age = st.number_input("Enter Age:")
    typeofcontact = st.text_input("Enter Type of Contact:")
    citytier = st.number_input("Enter City Tier:")
    durationofpitch = st.number_input("Enter Duration of Pitch:")
    occupation = st.text_input("Enter Occupation:")
    gender = st.text_input("Enter Gender:")
    numberofpersonvisiting = st.number_input("Enter Number of Persons Visiting:")
    numberoffollowups = st.number_input("Enter Number of Followups:")
    productpitched = st.text_input("Enter Product Pitched:")
    preferredpropertystar = st.number_input("Enter Preferred Property Star:")
    maritalstatus = st.text_input("Enter Marital Status:")
    numberoftrips = st.number_input("Enter Number of Trips:")
    passport = st.number_input("Passport (0/1):")
    pitchsatisfactionscore = st.number_input("Pitch Satisfaction Score:")
    owncar = st.number_input("Own Car (0/1):")
    numberofchildrenvisiting = st.number_input("Children Visiting:")
    designation = st.text_input("Enter Designation:")
    monthlyincome = st.number_input("Enter Monthly Income:")

    inputs = [
        age, typeofcontact, citytier, durationofpitch, occupation, gender,
        numberofpersonvisiting, numberoffollowups, productpitched,
        preferredpropertystar, maritalstatus, numberoftrips,
        passport, pitchsatisfactionscore, owncar,
        numberofchildrenvisiting, designation, monthlyincome
    ]

    if st.button("Predict"):
        try:
            u_input = {
                "age": [inputs[0]],
                "typeofcontact": [inputs[1]],
                "citytier": [inputs[2]],
                "durationofpitch": [inputs[3]],
                "occupation": [inputs[4]],
                "gender": [inputs[5]],
                "numberofpersonvisiting": [inputs[6]],
                "numberoffollowups": [inputs[7]],
                "productpitched": [inputs[8]],
                "preferredpropertystar": [inputs[9]],
                "maritalstatus": [inputs[10]],
                "numberoftrips": [inputs[11]],
                "passport": [inputs[12]],
                "pitchsatisfactionscore": [inputs[13]],
                "owncar": [inputs[14]],
                "numberofchildrenvisiting": [inputs[15]],
                "designation": [inputs[16]],
                "monthlyincome": [inputs[17]]
            }
            input_df = pd.DataFrame(u_input)
            inp_p = p.transform(input_df)
            r = model.predict(inp_p)
            st.write(f"Prediction of chances:{ r[0]*100}")
        except:
            st.write("Please enter valid values.")


