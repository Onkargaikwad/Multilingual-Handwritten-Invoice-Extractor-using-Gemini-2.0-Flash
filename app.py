import os
import io
import re
import fitz  # PyMuPDF
from PIL import Image
import streamlit as st
from dotenv import load_dotenv
from langdetect import detect
import google.generativeai as genai
 
# -----------------------------
# Load API key and configure Gemini
# -----------------------------
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
 
if not API_KEY:
    st.error("Google API key not found. Please set GOOGLE_API_KEY in your .env file.")
    st.stop()
 
genai.configure(api_key=API_KEY)
 
# -----------------------------
# Streamlit UI Setup
# -----------------------------
st.set_page_config(page_title="🧾 Invoice Extractor (Multilingual)", layout="wide")
st.title("🧾 Multilingual Handwritten Invoice Extractor using Gemini 2.0 Flash")
 
uploaded_file = st.file_uploader("📤 Upload a Handwritten Invoice (PDF)", type=["pdf"])
 
# -----------------------------
# Convert PDF page to image
# -----------------------------
def pdf_page_to_image(pdf_bytes, page_number):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = doc.load_page(page_number - 1)
    pix = page.get_pixmap(dpi=200)
    img_bytes = pix.tobytes("png")
    return Image.open(io.BytesIO(img_bytes))
 
# -----------------------------
# Extract invoice fields using Gemini Flash Vision
# -----------------------------
def extract_invoice_fields_with_gemini(image: Image.Image):
    prompt = (
        "You are an expert in invoice data extraction. The invoice image may contain content in any language. "
        "Your job is to extract the following fields from the image:\n\n"
        "- Purchaser/Service Recipient: Name / Address / GST No.\n"
        "- Seller/Service Provider: Name / Address / GST No.\n"
        "- Invoice Number and Date\n"
        "- Invoice Amount (Pre-GST and Post-GST)\n"
        "- GST Bifurcation (SGST / CGST / IGST)\n"
        "- Description of Goods/Services \n"
        "- Quantity, Rate, Amount\n"
        "- If you find which is inside the table then extract and crate a table with the following columns:\n"
        "- Signature of Supplier\n"
        "- HSN and SAC Codes\n\n"
        "If any field is in a language other than English, retain the original text and provide an English translation "
        "immediately next to it in brackets. For example: 'नाम: राम कुमार (Name: Ram Kumar)'.\n\n"
        "After extracting all fields, provide an estimated confidence score (0–100%) indicating how accurately the information was extracted from the image.\n\n"
        "Return the result in a clean, structured, and human-readable format using bullet points or section titles."
    )
 
    model = genai.GenerativeModel("models/gemini-2.0-flash")
    response = model.generate_content([prompt, image])
    return response.text
 
# -----------------------------
# Translate text to English using Gemini Flash (optional)
# -----------------------------
def translate_to_english_with_gemini(text):
    prompt = f"Translate the following text to English:\n\n{text}"
    model = genai.GenerativeModel("models/gemini-2.0-flash")
    response = model.generate_content(prompt)
    return response.text
 
# -----------------------------
# Main App Logic
# -----------------------------
if uploaded_file:
    try:
        pdf_bytes = uploaded_file.read()
        pdf_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        total_pages = len(pdf_doc)
 
        page_number = st.number_input("📄 Select Page Number", min_value=1, max_value=total_pages, value=1)
 
        # Convert selected page to image and display it
        st.info("🖼️ Converting PDF page to image...")
        image = pdf_page_to_image(pdf_bytes, page_number)
        st.image(image, caption=f"Page {page_number}", use_container_width=True)
 
        # Button to extract fields
        if st.button("🔍 Extract Invoice Fields"):
            st.info("⏳ Sending image to Gemini 2.0 Flash for extraction...")
            extracted_text = extract_invoice_fields_with_gemini(image)
 
            st.subheader("📋 Extracted Invoice Fields (with Translation):")
            st.markdown(extracted_text)
 
            # Try to extract confidence/accuracy score from Gemini response
            accuracy_match = re.search(r"(confidence|accuracy)[^0-9]{0,10}(\d{1,3})\s*%", extracted_text, re.IGNORECASE)
            if accuracy_match:
                score = accuracy_match.group(2)
                st.success(f"🧠 Estimated Extraction Accuracy: {score}%")
            else:
                st.warning("⚠️ Gemini did not explicitly return a confidence score.")
 
            # Optional: Detect main language of extracted content
            try:
                lang = detect(extracted_text)
                if lang != 'en':
                    st.warning(f"🌐 Detected Language: {lang.upper()} (Mixed with English via Gemini Translation)")
                else:
                    st.info("✅ Extracted content is fully in English or already translated.")
 
            except Exception as e:
                st.error(f"Language detection failed: {e}")
 
    except Exception as e:
        st.error(f"An error occurred while processing the invoice: {e}")