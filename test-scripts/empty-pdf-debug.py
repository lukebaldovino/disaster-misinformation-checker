import pymupdf

doc = pymupdf.open("data/raw/.pdf")
for page in doc:
    text = page.get_text()
    print(text[:1000])