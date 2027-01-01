# first step 

# converting pdf into digital text(list of dic)
from pdf2image import convert_from_path  #convert row pdf bytes into pillow image
from pypdf import PdfReader  #To open pdf and read selected digital text 
import pytesseract  #pass the images to tesseract OCR engine and return recognizsd text

from pathlib import Path


#min_char -> minimam digital characters to treat a page as already digital(defaul 50)
#dpi -> (dots per page) used when rendaring a scanned page into and image
def get_text_from_pdf(pdf_path: str, min_char: int = 50, dpi: int = 150) -> list[dict]:
    reader = PdfReader(pdf_path) #open pdf structure

    pages_data = []

    for page_no, page in enumerate(reader.pages):

        page_num = page_no + 1
        real_text = (page.extract_text() or "").strip()

        if len(real_text) >= min_char:
            pages_data.append({
                "page_num": page_num,
                "type": "digital",
                "text": real_text
            })
        else:
            img = convert_from_path(pdf_path, dpi=dpi, first_page=page_num, last_page=page_num) #first & last page -> render only this page(page_no) not the entire pdf(img- lsit of pages)
            ocr_text = pytesseract.image_to_string(img[0], lang="eng").strip() if img else ""
            pages_data.append({
                "page_num":page_num,
                "type":"ocr",
                "text":ocr_text
            })

    return pages_data



if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent  # root/
    pdf_path = BASE_DIR / "docs" / "notes.pdf"

    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF at: {pdf_path}")
    
    extracted = get_text_from_pdf(pdf_path)
    full_document_text = "\n\n".join(p["text"] for p in extracted if p["text"])
    print("total pages ready for chunking(llm)", len(extracted))
    print(full_document_text)
    






# Pass pdf_path (or str(pdf_path)) directly to your PDF / OCR function
# pages = get_text_from_pdf(str(pdf_path))
