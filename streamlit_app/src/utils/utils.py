import os
import json
import numpy as np
import pandas as pd
from dateutil import parser
from pprint import pprint as original_pprint
import google.generativeai as genai
import streamlit as st


def cosine_similarity(v1, array_of_vectors):
    v1 = np.array(v1)
    similarities = []
    if len(np.shape(array_of_vectors)) == 1:
        array_of_vectors = [array_of_vectors]
    for v2 in array_of_vectors:
        v2 = np.array(v2)
        dot_product = np.dot(v1, v2)
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        similarity = dot_product / (norm_v1 * norm_v2)
        similarities.append(similarity)
    return np.array(similarities)


def euclidean_distance(v1, array_of_vectors):
    v1 = np.array(v1)
    distances = []
    if len(np.shape(array_of_vectors)) == 1:
        array_of_vectors = [array_of_vectors]
    for v2 in array_of_vectors:
        v2 = np.array(v2)
        if v1.shape != v2.shape:
            raise ValueError(f"Shapes don't match: v1 shape: {v1.shape}, v2 shape: {v2.shape}")
        dist = np.sqrt(np.sum((v1 - v2) ** 2))
        distances.append(dist)
    return distances


def format_date(date_string):
    date_object = parser.parse(date_string)
    return date_object.strftime("%Y-%m-%d")


def pprint(*args, **kwargs):
    kwargs.setdefault("sort_dicts", False)
    original_pprint(*args, **kwargs)


def _get_gemini_key():
    if "GEMINI_API_KEY" in st.secrets:
        return st.secrets["GEMINI_API_KEY"]
    elif "GEMINI_API_KEY" in os.environ:
        return os.environ["GEMINI_API_KEY"]
    else:
        raise ValueError("Gemini API key not found. Please set it in Streamlit secrets or as an environment variable.")


def generate_with_single_input(prompt: str,
                               role: str = "user",
                               temperature: float = 0.2,
                               max_tokens: int = 500,
                               model: str = "gemini-2.0-flash-001",
                               **kwargs):
    try:
        api_key = _get_gemini_key()
        genai.configure(api_key=api_key)
        model_obj = genai.GenerativeModel(model)
        response = model_obj.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
                **kwargs
            )
        )
        return {"role": "assistant", "content": response.text}
    except Exception as e:
        raise Exception(f"Gemini API call failed: {e}")


def read_dataframe(path):
    df = pd.read_csv(path)
    if "published_at" in df.columns:
        df["published_at"] = df["published_at"].apply(format_date)
    if "updated_at" in df.columns:
        df["updated_at"] = df["updated_at"].apply(format_date)
    return df.to_dict(orient="records")
