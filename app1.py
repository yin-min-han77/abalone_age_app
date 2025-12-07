import streamlit as st
import pandas as pd
import pickle

# --- 1. Page Configuration ---
st.set_page_config(page_title="Abalone Age Predictor")

# --- 2. Title and Description ---
st.title("🦪 Abalone Age Prediction App")
st.write("Enter the abalone measurements below to predict its age.")

# --- 3. Sidebar: Student Info ---
with st.sidebar:
    st.header("Student Information")
    st.write("Name: **Yin Min Han**")
    st.write("ID: **PIUS20230069**")
    st.write("---")
    st.write("Model: Linear Regression")

# --- 4. Load the Model and Encoder ---
# We use @st.cache_resource so the app doesn't reload the file every time you click a button
@st.cache_resource
def load_data():
    try:
        with open('abalone_model.pkl', 'rb') as file:
            model, encoder = pickle.load(file)
        return model, encoder
    except FileNotFoundError:
        return None, None

model, encoder = load_data()

# Check if model loaded correctly
if model is None:
    st.error("Error: 'abalone_model.pkl' not found. Please run your training script first.")
else:
    # --- 5. User Inputs ---
    # We organize inputs into two columns to look nicer
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Dimensions")
        sex = st.selectbox("Sex", options=['M', 'F', 'I'], format_func=lambda x: "Male" if x == 'M' else ("Female" if x == 'F' else "Infant"))
        length = st.number_input("Length (mm)", value=0.455)
        diameter = st.number_input("Diameter (mm)", value=0.365)
        height = st.number_input("Height (mm)", value=0.095)

    with col2:
        st.subheader("Weights")
        whole_weight = st.number_input("Whole Weight (g)", value=0.514)
        shucked_weight = st.number_input("Shucked Weight (g)", value=0.224)
        viscera_weight = st.number_input("Viscera Weight (g)", value=0.101)
        shell_weight = st.number_input("Shell Weight (g)", value=0.150)

    # --- 6. Prediction Button ---
    if st.button("Predict Age"):
        
        # Step A: Create a DataFrame from the inputs
        # The column names MUST match your training data exactly
        input_data = pd.DataFrame({
            'Sex': [sex],
            'Length': [length],
            'Diameter': [diameter],
            'Height': [height],
            'Whole_weight': [whole_weight],
            'Shucked_weight': [shucked_weight],
            'Viscera_weight': [viscera_weight],
            'Shell_weight': [shell_weight]
        })

        # Step B: Encode 'Sex' using the saved encoder
        # This converts 'M' to numbers (e.g., 2.0)
        input_data[['Sex']] = encoder.transform(input_data[['Sex']])

        # Step C: Predict
        prediction = model.predict(input_data)
        rings = prediction[0]

        # Step D: Display Result
        st.success(f"Predicted Rings: {rings:.2f}")
        st.info(f"Estimated Age: {rings + 1.5:.1f} years")