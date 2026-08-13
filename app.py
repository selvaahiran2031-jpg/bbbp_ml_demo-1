# app.py ... SAVE THIS EXACT CODE AS app.py
# do not run this in colab

import streamlit as st
import joblib
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np

# Define the functions for fingerprint generation (copied from earlier in the notebook)
def smiles_to_mol(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol
    except:
        return None

def generate_morgan_fingerprint(mol, radius=2, nbits=2048):
    if mol is not None:
        fingerprint = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
        return np.array(fingerprint)
    return np.array([0] * nbits)

# Load the trained model
model = joblib.load('random_forest_model.joblib')

st.title('BBBP Prediction App')
st.write('Enter a SMILES string to predict if a molecule crosses the Blood-Brain Barrier (BBB).')

smiles_input = st.text_input('SMILES String', 'COc1cc(OC)c(cc1)C(O)=O')

if smiles_input:
    mol = smiles_to_mol(smiles_input)
    if mol is not None:
        fingerprint = generate_morgan_fingerprint(mol).reshape(1, -1)
        prediction = model.predict(fingerprint)
        prediction_proba = model.predict_proba(fingerprint)[0]

        st.subheader('Prediction Results:')
        if prediction[0] == 1:
            st.success(f'The molecule is predicted to **cross the BBB** (Probability: {prediction_proba[1]:.2f})')
        else:
            st.error(f'The molecule is predicted **NOT to cross the BBB** (Probability: {prediction_proba[0]:.2f})')

        st.write(f'SMILES: {smiles_input}')
        # Optionally display molecule image (requires RDKit to be installed and working in Streamlit env)
        # from rdkit.Chem.Draw import MolToImage
        # img = MolToImage(mol)
        # st.image(img, caption='Molecule Structure')
    else:
        st.warning('Invalid SMILES string. Please enter a valid chemical structure.')

# Instructions for running the app
st.markdown("""
**To run this Streamlit app:**
1. Save the code above as a Python file (e.g., `app.py`).
2. Make sure `random_forest_model.joblib` is in the same directory.
3. Open your terminal or command prompt, navigate to the directory where you saved `app.py`,
   and run: `streamlit run app.py`
""")