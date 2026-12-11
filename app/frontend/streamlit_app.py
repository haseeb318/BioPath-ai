import os
from urllib.error import URLError
from urllib.request import urlopen

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("BIOPATH_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="BioPath", page_icon="🧬", layout="centered")
st.title("BioPath")
st.write("Your AI-powered adaptive biology learning assistant.")
st.divider()

try:
    with urlopen(f"{API_URL}/health", timeout=3) as response:
        if response.status == 200:
            st.success("Backend connected")
        else:
            st.warning(f"Backend responded with HTTP {response.status}")
except (URLError, TimeoutError) as error:
    st.warning(f"Backend unavailable at {API_URL}. Start the FastAPI server to connect.")
    st.caption(str(error))
